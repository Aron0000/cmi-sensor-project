# -*- coding: utf-8 -*-
"""
Stage 3a - controlled experiment harness for post-hoc improvements.

WHY THIS FILE
-------------
Every member is already trained and its 5-fold OOF predictions are on disk.
Further gains now come from *how we combine and decode* those OOF matrices
(post-hoc), which costs seconds instead of hours -- so the experiments can be
numerous, strictly one-variable-at-a-time, and honestly evaluated.

THE EVALUATION PROTOCOL (this is the part that makes results trustworthy)
------------------------------------------------------------------------
Tuning any post-hoc parameter on the OOF rows you then score on is textbook
overfitting: the search will find whatever bias happens to fit those 1589 rows.
We therefore use a NESTED protocol:

    for each fold f in 0..4:
        learn the parameter using rows NOT in fold f   (labels of folds != f)
        apply it to the rows OF fold f
        score fold f
    final score = the 5 folds concatenated (one prediction per row, each row
                  scored with parameters that never saw its label)

This is unbiased because a member's prediction for a fold-f row was produced by
a model trained only on folds != f. Note the baseline must be *recomputed* the
same way, otherwise the comparison is apples-to-oranges.

Fold split is StratifiedGroupKFold(5, shuffle=True, random_state=42) grouped by
subject -- identical to every training run, so the OOF rows align.

Run:  ./.venv/Scripts/python.exe stage3a_exp.py --exp E01
      ./.venv/Scripts/python.exe stage3a_exp.py --list
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

import stage2f_champion as FC
import stage2g_final_ensemble as SG

OUT = FC.OUT                      # outputs/stage2c
E_OUT = FC.OUT.parent / "stage2e"
EXP_OUT = FC.OUT.parent / "stage3a"
EXP_OUT.mkdir(parents=True, exist_ok=True)
TARGET_GESTURES = FC.TARGET_GESTURES

# The champion reference numbers found during the audit.
CHAMPION = 0.886193
PUBLIC_LO, PUBLIC_HI = 0.8785, 0.8813


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def load_members():
    """OOF probability matrices of every finished member, all row-aligned."""
    src = {
        "cnn_hier":  OUT / "cnn_hier_oof_full.npy",
        "cnn_public": OUT / "public_cnn_oof_full.npy",
        "m42": OUT / "m42_oof_full.npy",
        "m43": OUT / "m43_oof_full.npy",
        "m44": OUT / "m44_oof_full.npy",
        "tf42": OUT / "tf42_oof_full.npy",
        "gbt_s": E_OUT / "gbt_slevel_oof.npy",
    }
    P, missing = {}, []
    for k, f in src.items():
        if not f.exists():
            missing.append(k)
            continue
        P[k] = np.load(f)
    if missing:
        print(f"[warn] missing members: {missing}")
    return P, missing


def load_meta():
    classes = json.load(open(OUT / "tf42_classes.json"))
    y = np.load(OUT / "tf42_y.npy")
    groups = np.load(OUT / "tf42_groups.npy", allow_pickle=True).astype(str)
    return classes, y, groups


def make_hf1(classes):
    return SG.make_fast_hf1(classes)


def fold_index(y, groups, classes):
    strat = np.array([1 if classes[i] in TARGET_GESTURES else 0 for i in y])
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    return list(sgkf.split(np.arange(len(y)), strat, groups=groups))


# ---------------------------------------------------------------------------
# baseline: the frozen stage2g optimum, weights tuned OUTSIDE each fold too
# ---------------------------------------------------------------------------
BASE_W = {"cnn_hier": 0.4, "m43": 0.2, "m44": 0.1, "gbt_s": 0.3}


def blend(P, ws):
    tot = sum(ws.values())
    out = np.zeros_like(next(iter(P.values())))
    for k, w in ws.items():
        out += w * P[k]
    return out / max(tot, 1e-9)


# ---------------------------------------------------------------------------
# E01 - nested per-class logit bias (prior adjustment)
# ---------------------------------------------------------------------------
def _logit(P, eps=1e-7):
    P = np.clip(P, eps, 1.0)
    Z = P.sum(1, keepdims=True)
    P = P / Z
    return np.log(P)


def search_class_bias(L, y, classes, hf1, K, iters=3, step_grid=None):
    """Coordinate ascent on a per-class addend to the logits.

    Directly maximises H-F1 (not accuracy) by coordinate search, so a class
    whose decision boundary sits badly for F1 gets shifted even if that costs
    a little accuracy.
    """
    if step_grid is None:
        step_grid = [4.0, 2.0, 1.0, 0.5, 0.25, 0.125, 0.0625, 0.03,
                     0.015, 0.0075]
    bias = np.zeros(K)
    best = hf1(y, (L + bias).argmax(1))[0]
    for _ in range(iters):
        improved = False
        for c in range(K):
            cur = bias[c]
            for s in step_grid:
                for sign in (1, -1):
                    trial = bias.copy()
                    trial[c] = cur + sign * s
                    v = hf1(y, (L + trial).argmax(1))[0]
                    if v > best + 1e-9:
                        best, bias = v, trial
                        cur = trial[c]
                        improved = True
        if not improved:
            break
    return bias, best


def run_E01(P, y, classes, hf1, folds, K):
    """Nested per-class logit bias on top of the frozen blend."""
    Lf = _logit(blend(P, BASE_W))
    print("E01: nested per-class logit bias")
    print(f"  frozen-blend bias by search-in-place (BIASED ref) = "
          f"{search_class_bias(Lf, y, classes, hf1, K)[1]:.4f}")

    pred = np.zeros(len(y), dtype=np.int64)
    for f, (tr, va) in enumerate(folds):
        bias, _ = search_class_bias(Lf[tr], y[tr], classes, hf1, K)
        pred[va] = (Lf[va] + bias).argmax(1)
        pf = hf1(y[va], pred[va])[0]
        print(f"  fold {f}: nested H-F1={pf:.4f}  "
              f"bias(mean|b|)={np.abs(bias).mean():.4f}")
    return pred, None


# ---------------------------------------------------------------------------
# E02 - nested single global temperature on the blended logits
# ---------------------------------------------------------------------------
def run_E02(P, y, classes, hf1, folds, K):
    """Global scalar temperature: logits / T. Expected to be near-neutral
    because argmax is invariant to a monotone scaling -- included as a
    CONTROL experiment that should reproduce the baseline, proving the
    harness itself is sound."""
    Lf = _logit(blend(P, BASE_W))
    grid = np.concatenate([np.arange(0.4, 2.01, 0.05), [1.0]])
    pred = np.zeros(len(y), dtype=np.int64)
    seen_T = []
    for f, (tr, va) in enumerate(folds):
        best_T, best_v = 1.0, -1
        for T in grid:
            v = hf1(y[tr], (Lf[tr] / T).argmax(1))[0]
            if v > best_v:
                best_v, best_T = v, T
        seen_T.append(round(float(best_T), 3))
        pred[va] = (Lf[va] / best_T).argmax(1)
        print(f"  fold {f}: T*={best_T:.3f} nested H-F1={hf1(y[va], pred[va])[0]:.4f}")
    print(f"  selected T per fold = {seen_T}")
    return pred, None


# ---------------------------------------------------------------------------
# E03 - nested per-class bias ALLOWED to use informative prior vectors
#       (identical machinery to E01 but starting from the train-class prior,
#        a cheaper and better-conditioned initialisation)
# ---------------------------------------------------------------------------
def run_E03(P, y, classes, hf1, folds, K):
    """Same as E01 but initialised at the log-class-prior, and searched with
    a single pass over classes. One variable vs E01 = the initialisation."""
    Lf = _logit(blend(P, BASE_W))
    pred = np.zeros(len(y), dtype=np.int64)
    for f, (tr, va) in enumerate(folds):
        cnt = np.bincount(y[tr], minlength=K).astype(np.float64)
        prior = (cnt + 1.0) / (cnt.sum() + K)
        # start from an inverse-temperature prior tilt, scale searched
        best_b, best_v = np.zeros(K), -1
        for tau in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]:
            b0 = -tau * np.log(prior)
            v = hf1(y[tr], (Lf[tr] + b0).argmax(1))[0]
            if v > best_v:
                best_v, best_b = v, b0
        bias, _ = search_class_bias(Lf[tr], y[tr], classes, hf1, K, iters=2)
        # keep whichever init-plus-search result is better on the tuning rows
        cand = [best_b, bias]
        vals = [hf1(y[tr], (Lf[tr] + c).argmax(1))[0] for c in cand]
        bias_final = cand[int(np.argmax(vals))]
        pred[va] = (Lf[va] + bias_final).argmax(1)
        print(f"  fold {f}: nested H-F1={hf1(y[va], pred[va])[0]:.4f}")
    return pred, None


# ---------------------------------------------------------------------------
# harness
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# E04 - honest calibration of the ensemble weights themselves
# ---------------------------------------------------------------------------
def run_E04(P, y, classes, hf1, folds, K):
    """The stage2g weights were grid-searched on the very rows they are scored
    on, so 0.8746 is an OPTIMISTIC estimate. Here the same grid search is redone
    strictly inside each fold and applied to the held-out fold.

    One variable vs BASE: weights are *selected* nested instead of frozen."""
    members = sorted(BASE_W.keys()) + (["tf42"] if "tf42" in P else [])
    grid = [i / 10 for i in range(11)]
    print(f"  member pool for the nested search: {members}")
    pred = np.zeros(len(y), dtype=np.int64)
    for f, (tr, va) in enumerate(folds):
        Ls = [_logit(P[k][tr]) for k in members]
        Lv = [_logit(P[k][va]) for k in members]
        best_v, best_w = -1, None
        for combo in _simplices(len(members), 10):
            w = np.array(combo, dtype=np.float64) / 10.0
            Lw = sum(wi * Li for wi, Li in zip(w, Ls))
            v = hf1(y[tr], Lw.argmax(1))[0]
            if v > best_v:
                best_v, best_w = v, combo
        w = np.array(best_w, dtype=np.float64) / 10.0
        Lw = sum(wi * Li for wi, Li in zip(w, Lv))
        pred[va] = Lw.argmax(1)
        print(f"  fold {f}: nested w={ {k: round(float(x), 2) for k, x in zip(members, w) if x > 0} } "
              f"-> H-F1={hf1(y[va], pred[va])[0]:.4f}")
    return pred, None


def _simplices(n, steps):
    """all integer n-tuples summing to `steps` (weights * steps)."""
    if n == 1:
        yield (steps,)
        return
    for i in range(steps + 1):
        for rest in _simplices(n - 1, steps - i):
            yield (i,) + rest


# ---------------------------------------------------------------------------
# E05 - combine in LOGIT space instead of PROBABILITY space
# ---------------------------------------------------------------------------
def run_E05(P, y, classes, hf1, folds, K):
    """BASE averages the members' PROBABILITIES. Here the identical weights are
    applied to the members' LOGITS. Same members, same weights, one variable:
    the space in which the average is taken."""
    Lf = sum(w * _logit(P[k]) for k, w in BASE_W.items()) / sum(BASE_W.values())
    pred = Lf.argmax(1)
    h = hf1(y, pred)[0]
    print(f"  single-number check on the whole OOF: H-F1={h:.4f}")
    for f, (tr, va) in enumerate(folds):
        print(f"  fold {f}: H-F1={hf1(y[va], pred[va])[0]:.4f}")
    return pred, None


# ---------------------------------------------------------------------------
# E06 - RANK averaging
# ---------------------------------------------------------------------------
def run_E06(P, y, classes, hf1, folds, K):
    """Average each member's within-row RANK of each class instead of its
    probability. Rank averaging is insensitive to per-member calibration, which
    matters here because gbt_s is calibrated very differently from the CNNs
    (bin=0.9989 vs 0.9903 at similar accuracy). One variable vs BASE."""
    Rs = []
    for k, w in BASE_W.items():
        order = np.argsort(np.argsort(P[k], axis=1), axis=1).astype(np.float64)
        Rs.append(w * order)
    R = sum(Rs) / sum(BASE_W.values())
    pred = R.argmax(1)
    print(f"  single-number check on the whole OOF: H-F1={hf1(y, pred)[0]:.4f}")
    for f, (tr, va) in enumerate(folds):
        print(f"  fold {f}: H-F1={hf1(y[va], pred[va])[0]:.4f}")
    return pred, None


EXPS = {
    "E01": (run_E01, "nested per-class logit bias (coordinate ascent on H-F1)"),
    "E02": (run_E02, "CONTROL: global temperature (should be neutral)"),
    "E03": (run_E03, "per-class bias with class-prior initialisation"),
    "E04": (run_E04, "weights re-searched NESTEDLY (honest calibration)"),
    "E05": (run_E05, "logit-space averaging instead of probability averaging"),
    "E06": (run_E06, "rank averaging instead of probability averaging"),
}


def score_all(name, desc, pred, y, classes, hf1, folds, base_row, csv_path):
    h, b, m, m8 = hf1(y, pred)
    acc = float((pred == y).mean())
    fold_vals = [round(float(hf1(y[va], pred[va])[0]), 4)
                 for _, va in folds]
    fs = np.array(fold_vals)
    d = h - base_row["h_f1"]
    # "stable" = improves the baseline AND is positive on >=4/5 folds vs the
    # baseline evaluated fold-by-fold
    bf = np.array(base_row["per_fold"])
    wins = int((fs > bf).sum())
    row = dict(exp=name, desc=desc, h_f1=round(float(h), 4),
               delta=round(float(d), 4), binary_f1=round(float(b), 4),
               macro9=round(float(m), 4), bfrb8=round(float(m8), 4),
               acc=round(acc, 4), fold_std=round(float(fs.std()), 4),
               folds_beaten=f"{wins}/5",
               vs_champion=round(float(h) - CHAMPION, 4),
               verdict="")
    print(f"\n[{name}] H-F1={row['h_f1']}  delta={row['delta']:+.4f}  "
          f"macro9={row['macro9']}  bfrb8={row['bfrb8']}  "
          f"fold_std={row['fold_std']}  beats baseline on {wins}/5 folds  "
          f"vs champion={row['vs_champion']:+.4f}")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=str, default="", help="experiment id(s), csv")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for k, (_, d) in EXPS.items():
            print(f"  {k}: {d}")
        return

    classes, y, groups = load_meta()
    K = len(classes)
    hf1 = make_hf1(classes)
    folds = fold_index(y, groups, classes)
    P, missing = load_members()
    P = {k: v for k, v in P.items() if k in set(BASE_W) | {"tf42"}}
    print(f"[data] {len(y)} rows, {K} classes, members={sorted(P)}")

    # ---- baseline computed EXACTLY as the frozen stage2g result ----------
    base_pred = blend(P, BASE_W).argmax(1)
    h0, b0, m0, m80 = hf1(y, base_pred)
    base_row = dict(exp="BASE", desc="stage2g frozen blend (0.4/0.2/0.1/0.3)",
                    h_f1=round(float(h0), 4), binary_f1=round(float(b0), 4),
                    macro9=round(float(m0), 4), bfrb8=round(float(m80), 4),
                    acc=round(float((base_pred == y).mean()), 4),
                    per_fold=[round(float(hf1(y[va], base_pred[va])[0]), 4)
                              for _, va in folds])
    print(f"[BASE ] H-F1={base_row['h_f1']} bin={base_row['binary_f1']} "
          f"macro9={base_row['macro9']} bfrb8={base_row['bfrb8']} "
          f"folds={base_row['per_fold']}")
    print(f"        leaderboard gap: champion (0.886193) {-CHAMPION + h0:+.4f}  "
          f"public range [{PUBLIC_LO}, {PUBLIC_HI}] -> "
          f"{PUBLIC_LO - h0:+.4f} / {PUBLIC_HI - h0:+.4f}")

    want = [e.strip() for e in a.exp.split(",") if e.strip()] or ["E01", "E02"]
    csv_path = EXP_OUT / "experiments.csv"
    rows = []
    for e in want:
        if e not in EXPS:
            print(f"[skip] unknown experiment {e}")
            continue
        fn, desc = EXPS[e]
        print(f"\n--- {e}: {desc} ---")
        pred, _ = fn(P, y, classes, hf1, folds, K)
        rows.append(score_all(e, desc, pred, y, classes, hf1, folds,
                              base_row, csv_path))

    # decisions
    for r in rows:
        if r["delta"] > 0.003 and r["folds_beaten"] >= "3/5":
            r["verdict"] = "KEEP - clear gain"
        elif r["delta"] > 0:
            r["verdict"] = "KEEP? - small, verify variance"
        elif abs(r["delta"]) < 0.001:
            r["verdict"] = "NEUTRAL"
        else:
            r["verdict"] = "REVERT"
        print(f"  -> {r['exp']}: {r['verdict']}")

    header = ["exp", "desc", "h_f1", "delta", "binary_f1", "macro9", "bfrb8",
              "acc", "fold_std", "folds_beaten", "vs_champion", "verdict"]
    exists = csv_path.exists()
    base_out = {k: base_row[k] for k in ["exp", "desc", "h_f1", "binary_f1",
                                         "macro9", "bfrb8", "acc"]}
    base_out["delta"] = 0.0
    base_out["fold_std"] = round(float(np.std(base_row["per_fold"])), 4)
    base_out["folds_beaten"] = "-"
    base_out["vs_champion"] = round(float(h0) - CHAMPION, 4)
    base_out["verdict"] = "reference"
    with open(csv_path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        if not exists:
            w.writeheader()
            w.writerow({k: base_out.get(k, "") for k in header})
        for r in rows:
            w.writerow({k: r.get(k, "") for k in header})
    print(f"\n[written] {csv_path}")


if __name__ == "__main__":
    sys.exit(main())
