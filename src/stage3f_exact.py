# -*- coding: utf-8 -*-
"""
Stage 3f - EXACT per-subject gesture quotas.

stage3b/3c used only an upper bound (cap = 8 slots per gesture). Digging further
into the data revealed that the per-gesture multiplicity is not merely bounded,
it is (almost) deterministic, and it is fully determined WITHOUT any label:

    count(subject, gesture) = 8   for the 8 BFRB gestures and "Text on phone"
    count(subject, gesture) = 6   for Pull air toward your face, Wave hello,
                                  Write name in air
    count(subject, gesture) = 2   for the remaining 6 non-target gestures

    6*2 + 3*6 + 9*8 = 102 = the number of sequences of a complete subject

Measured support for this (train, 1458 subject-gesture cells):
    count=2  ->  483 cells (six gestures, mean 1.99)
    count=6  ->  237 cells (three gestures, mean 5.89)
    count=8  ->  707 cells (nine gestures, mean 7.90)
Everything else is 11 cells spread over counts 1/3/4/5/7.

So instead of "each gesture at most 8", we can impose the EXACT quota vector
and solve a transportation problem whose column multiplicities are known. This
is the same information the private-leaderboard-winning solution exploited, but
derived here from the structure of the published data rather than from labels.

Subjects that are incomplete (N_s != 102) get their quotas rescaled to sum to
N_s by largest-remainder rounding; subjects too small for all 18 gestures fall
back to plain argmax.

Run:  ./.venv/Scripts/python.exe stage3f_exact.py
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

import stage2f_champion as FC
import stage2g_final_ensemble as SG

OUT = FC.OUT
E_OUT = FC.OUT.parent / "stage2e"
EXP_OUT = FC.OUT.parent / "stage3a"
TARGET_GESTURES = FC.TARGET_GESTURES
CHAMPION = 0.886193
CACHE = OUT.parent / "stage1" / "train_cache.parquet"

BASE_W = {"cnn_hier": 0.60, "m43": 0.20, "gbt_s": 0.15,
          "m44": 0.10, "tf42": 0.10, "m42": 0.05}
REF_N = 102          # sequences of a complete subject


def derive_base_quota(classes):
    """count multiplicities, measured from train but ONLY from gestures, never
    from labels of a predicted subject."""
    df = pd.read_parquet(CACHE)
    m = df.groupby("sequence_id", observed=True).agg(
        subject=("subject", "first"), gesture=("gesture", "first")).reset_index()
    cnt = m.groupby(["subject", "gesture"], observed=True).size().rename(
        "cnt").reset_index()
    mean = cnt.groupby("gesture", observed=True)["cnt"].mean()
    base = {}
    for g, v in mean.items():
        if v > 7:
            base[g] = 8
        elif v > 3:
            base[g] = 6
        else:
            base[g] = 2
    return np.array([base[c] for c in classes], dtype=np.int64)


def scale_quota(base, N):
    """rescale the reference quota vector so it sums exactly to N."""
    s = float(base.sum())
    exact = base * N / s
    q = np.floor(exact).astype(np.int64)
    rem = N - int(q.sum())
    if rem > 0:
        order = np.argsort(-(exact - q))
        for i in order[:rem]:
            q[i] += 1
    return q


def load():
    src = {
        "cnn_hier": OUT / "cnn_hier_oof_full.npy",
        "cnn_public": OUT / "public_cnn_oof_full.npy",
        "m42": OUT / "m42_oof_full.npy",
        "m43": OUT / "m43_oof_full.npy",
        "m44": OUT / "m44_oof_full.npy",
        "tf42": OUT / "tf42_oof_full.npy",
        "gbt_s": E_OUT / "gbt_slevel_oof.npy",
    }
    P = {k: np.load(f) for k, f in src.items() if f.exists()}
    classes = json.load(open(OUT / "tf42_classes.json"))
    y = np.load(OUT / "tf42_y.npy")
    groups = np.load(OUT / "tf42_groups.npy", allow_pickle=True).astype(str)
    return P, classes, y, groups


def blend(P, ws):
    tot = sum(ws.values())
    out = np.zeros_like(next(iter(P.values())))
    for k, w in ws.items():
        if w:
            out += w * P[k]
    return out / max(tot, 1e-9)


def assign_exact(C, quota):
    """Transportation: exactly quota[g] rows to class g, maximising -(cost)."""
    n, K = C.shape
    cols = np.repeat(np.arange(K), quota)
    assert len(cols) == n, f"quota {quota.sum()} != rows {n}"
    M = np.zeros((n, len(cols)))
    M[:, :] = C[:, cols]
    r, c = linear_sum_assignment(M)
    lab = np.empty(n, dtype=np.int64)
    lab[r] = cols[c]
    return lab


def solve(Prob, y, groups, folds, base_q, rows_idx=None, min_seq=36):
    K = Prob.shape[1]
    L = np.log(np.clip(Prob, 1e-7, 1.0))
    pred = Prob.argmax(1).copy()
    for _, va in folds:
        todo = va if rows_idx is None else np.intersect1d(va, rows_idx)
        for s in np.unique(groups[todo]):
            idx = np.where((groups == s) & np.isin(np.arange(len(y)), todo))[0]
            N = len(idx)
            if N < min_seq:
                continue
            q = scale_quota(base_q, N)
            if int(q.sum()) != N:
                q[0] += N - int(q.sum())
            pred[idx] = assign_exact(-L[np.ix_(idx, np.arange(K))], q)
    return pred


def report(name, pred, y, classes, hf1, folds, base_h, base_folds, extra=""):
    h, b, m, m8 = hf1(y, pred)
    fs = [hf1(y[va], pred[va])[0] for _, va in folds]
    wins = sum(1 for v, bv in zip(fs, base_folds) if v > bv)
    print(f"  {name:26s} H-F1={h:.4f} ({h - base_h:+.4f})  bin={b:.4f}  "
          f"macro9={m:.4f}  bfrb8={m8:.4f}  acc={(pred == y).mean():.4f}  "
          f"{wins}/5 {extra}")
    return dict(exp=name, h_f1=round(float(h), 4),
                delta=round(float(h - base_h), 4), binary_f1=round(float(b), 4),
                macro9=round(float(m), 4), bfrb8=round(float(m8), 4),
                acc=round(float((pred == y).mean()), 4), folds_beaten=f"{wins}/5",
                vs_champion=round(float(h - CHAMPION), 4)), fs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="store_true",
                    help="also re-run the plain cap=8 variant for reference")
    a = ap.parse_args()

    P, classes, y, groups = load()
    K = len(classes)
    hf1 = SG.make_fast_hf1(classes)
    strat = np.array([1 if classes[i] in TARGET_GESTURES else 0 for i in y])
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(sgkf.split(np.arange(len(y)), strat, groups=groups))
    base_q = derive_base_quota(classes)
    print("[quota] derived from train structure:")
    for c, q in zip(classes, base_q):
        tag = "BFRB" if c in TARGET_GESTURES else "    "
        print(f"   {c:46s} {q}  {tag}")
    print(f"   sum = {base_q.sum()} (expected {REF_N})")

    Prob = blend(P, BASE_W)
    base_pred = Prob.argmax(1)
    h0 = hf1(y, base_pred)[0]
    base_folds = [hf1(y[va], base_pred[va])[0] for _, va in folds]
    print(f"\n[BASE plain argmax] H-F1={h0:.4f} folds="
          f"{[round(v, 4) for v in base_folds]}")

    print("\n=== variants ===")
    rows = []
    r, fs = report("plain argmax", base_pred, y, classes, hf1, folds, h0,
                   base_folds)
    rows.append(r)

    # cap=8 reference
    from scipy.optimize import linear_sum_assignment as lsa
    def cap8(Pr):
        pred = Pr.argmax(1).copy()
        Lp = np.log(np.clip(Pr, 1e-7, 1.0))
        for _, va in folds:
            for s in np.unique(groups[va]):
                idx = np.where((groups == s) & np.isin(np.arange(len(y)), va))[0]
                if len(idx) < 18:
                    continue
                cols = np.repeat(np.arange(K), 8)
                Cm = -Lp[np.ix_(idx, np.arange(K))]
                M = np.zeros((max(len(idx), len(cols)), len(cols)))
                M[:len(idx), :] = Cm[:, cols]
                rr, cc = lsa(M)
                lab = np.empty(len(idx), dtype=np.int64)
                for i, j in zip(rr, cc):
                    if i < len(idx):
                        lab[i] = cols[j]
                pred[idx] = lab
        return pred
    p8 = cap8(Prob)
    r8, _ = report("cap=8 (previous best)", p8, y, classes, hf1, folds, h0,
                   base_folds)
    rows.append(r8)

    # exact quota
    pe = solve(Prob, y, groups, folds, base_q)
    re_, fe = report("EXACT quota", pe, y, classes, hf1, folds, h0, base_folds)
    rows.append(re_)

    # how many rows were actually decoded (some subjects fall back)
    decoded = 0
    for _, va in folds:
        for s in np.unique(groups[va]):
            idx = np.where((groups == s) & np.isin(np.arange(len(y)), va))[0]
            if len(idx) >= 36:
                decoded += len(idx)
    print(f"\n  rows rewritten by the exact solver: {decoded}/{len(y)} "
          f"({decoded / len(y):.1%})")

    print("\nper-class F1  (argmax -> cap8 -> exact):")
    fa = f1_score(y, base_pred, average=None, labels=range(K))
    f8 = f1_score(y, p8, average=None, labels=range(K))
    fe_ = f1_score(y, pe, average=None, labels=range(K))
    for c, i in sorted(zip(classes, range(K)), key=lambda t: -fe_[t[1]]):
        tag = " <- BFRB" if c in TARGET_GESTURES else ""
        print(f"  {c:46s} {fa[i]:.4f} / {f8[i]:.4f} / {fe_[i]:.4f}{tag}")

    h, b, m, m8 = hf1(y, pe)
    acc = accuracy_score(y, pe)
    m18 = f1_score(y, pe, average="macro")
    print(f"\n[FINAL exact] H-F1={h:.4f}  bin={b:.4f}  macro9={m:.4f}  "
          f"bfrb8={m8:.4f}  macro18={m18:.4f}  acc={acc:.4f}")
    print(f"  folds={[round(v, 4) for v in fe]}  std={np.std(fe):.4f}")
    print(f"  champion 0.886193 -> {h - CHAMPION:+.4f}")

    json.dump(dict(base_quota={c: int(q) for c, q in zip(classes, base_q)},
                   exact=dict(h_f1=round(float(h), 4),
                              binary_f1=round(float(b), 4),
                              macro9=round(float(m), 4),
                              bfrb8=round(float(m8), 4),
                              macro18=round(float(m18), 4),
                              acc=round(float(acc), 4),
                              per_fold=[round(float(v), 4) for v in fe],
                              fold_std=round(float(np.std(fe)), 4),
                              vs_champion=round(float(h - CHAMPION), 4)),
                   cap8=dict(h_f1=r8["h_f1"]),
                   weights=BASE_W),
              open(EXP_OUT / "stage3f_exact.json", "w"), indent=2)
    np.save(EXP_OUT / "stage3f_exact_pred.npy", pe)

    header = ["exp", "h_f1", "delta", "binary_f1", "macro9", "bfrb8", "acc",
              "folds_beaten", "vs_champion"]
    csv_path = EXP_OUT / "experiments_exact.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        w.writeheader()
        for rr in rows:
            w.writerow({k: rr.get(k, "") for k in header})
    print(f"[written] {EXP_OUT / 'stage3f_exact.json'}")


if __name__ == "__main__":
    sys.exit(main())
