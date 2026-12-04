# -*- coding: utf-8 -*-
"""
Stage 6h - the weight-frozen confirmation.

Why this script exists
----------------------
Quota-OT is the author's own prior version of this work (archived as
paper/main_v2_backup.tex).  A reviewer can therefore object that the
+0.03 gain of OriOT over Quota-OT is partly an artefact of re-tuning the
ensemble blend weights on the same cross-validation split that is used
for scoring.

To remove that objection we freeze EVERYTHING that v2 used -- the same
six members, the same blend weights (0.55/0.20/0.15/0.10/0.10/0.05),
the same folds -- and change only the decoder.  The only parameter left
is lambda, and it is selected nestedly.  Any H-F1 difference is then
attributable to the decoder and to nothing else.

Run:  ./.venv/Scripts/python.exe stage6h_freeze.py
"""
import argparse
import hashlib
import json
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

import stage6b_decoder as SB

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "artifacts/stage6h"
S2C = ROOT / "outputs/stage2c"
S2E = ROOT / "outputs/stage2e"
S6 = ROOT / "outputs/stage6"
TARGET = SB.TARGET
MEMBERS = ["cnn_hier", "m43", "m44", "m42", "tf42", "gbt_s"]
SRC = {k: S2C / f"{k}_oof_full.npy" for k in MEMBERS}
SRC["gbt_s"] = S2E / "gbt_slevel_oof.npy"
LAMS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]


def _aligned_orientation(ometa, proba, pred, ids):
    source_ids = [str(s) for s in ometa["seq_ids"]]
    if len(set(source_ids)) != len(source_ids) or set(source_ids) != set(ids):
        raise ValueError("orientation_meta seq_ids must be unique and match chan_clean ids")
    pos = {s: i for i, s in enumerate(source_ids)}
    rows = [pos[str(i)] for i in ids]
    return proba[rows], pred[rows]


def _validate(classes, y, groups, P, Po, ids, seq_meta, ori_pred):
    if len(classes) != 18 or len(set(classes)) != 18:
        raise ValueError(f"expected 18 unique classes, got {len(classes)}")
    if y.ndim != 1 or groups.shape != y.shape or len(ids) != len(y):
        raise ValueError("labels/groups/ids are not aligned")
    if len(set(map(str, ids))) != len(ids):
        raise ValueError("chan_clean ids are not unique")
    if set(seq_meta["sequence_id"].astype(str)) != set(map(str, ids)):
        raise ValueError("sequence_meta ids do not match posterior ids")
    seq_meta = seq_meta.copy()
    seq_meta["sequence_id"] = seq_meta["sequence_id"].astype(str)
    seq_meta = seq_meta.set_index("sequence_id").loc[list(map(str, ids))].reset_index()
    expected_y = np.array([classes.index(g) for g in seq_meta["gesture"]])
    if not np.array_equal(y, expected_y) or not np.array_equal(groups, seq_meta["subject"].astype(str)):
        raise ValueError("posterior labels/groups disagree with sequence metadata")
    for name, p in P.items():
        if p.shape != (len(y), len(classes)):
            raise ValueError(f"{name} posterior shape {p.shape} != {(len(y), len(classes))}")
        if not np.isfinite(p).all() or (p < 0).any():
            raise ValueError(f"{name} posterior contains invalid values")
        if not np.allclose(p.sum(1), 1.0, atol=2e-4):
            raise ValueError(f"{name} posterior rows do not sum to one")
    if Po.shape != (len(y), 4) or ori_pred.shape != (len(y),):
        raise ValueError("orientation posterior/prediction shape mismatch")
    if not np.isfinite(Po).all() or not np.allclose(Po.sum(1), 1.0, atol=2e-4):
        raise ValueError("orientation posterior is invalid")
    return seq_meta


def load(bundle=None):
    if bundle is not None:
        bundle = Path(bundle)
        classes = json.load(open(bundle / "classes.json"))
        y = np.load(bundle / "labels.npy")
        groups = np.load(bundle / "groups.npy", allow_pickle=True).astype(str)
        P = {k: np.load(bundle / "posteriors" / f"{k}.npy") for k in MEMBERS}
        ids = list(np.load(bundle / "ids.npy", allow_pickle=True))
        ometa = json.load(open(bundle / "orientation_meta.json"))
        Po, ori_pred = _aligned_orientation(
            ometa, np.load(bundle / "orientation_proba.npy"),
            np.load(bundle / "orientation_pred.npy"), ids)
        seq_meta = pd.read_csv(bundle / "sequence_meta.csv")
    else:
        required = list(SRC.values()) + [
            S2C / "tf42_classes.json", S2C / "tf42_y.npy", S2C / "tf42_groups.npy",
            S2C / "chan_clean.npz", S6 / "orientation_meta.json",
            S6 / "orientation_oof_proba.npy", S6 / "orientation_oof_pred.npy",
            ROOT / "outputs/stage1/train_cache.parquet"]
        missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "missing stage6h inputs:\n  " + "\n  ".join(missing) +
                "\nRun: ./.venv/Scripts/python.exe -u src/reproduce_stage6h.py")
        classes = json.load(open(S2C / "tf42_classes.json"))
        y = np.load(S2C / "tf42_y.npy")
        groups = np.load(S2C / "tf42_groups.npy", allow_pickle=True).astype(str)
        P = {k: np.load(f) for k, f in SRC.items()}
        for k in MEMBERS:
            if k == "gbt_s":
                other = json.load(open(S2E / "classes.json"))["classes"]
            else:
                other = json.load(open(S2C / f"{k}_classes.json"))
                if not np.array_equal(np.load(S2C / f"{k}_y.npy"), y):
                    raise ValueError(f"{k} labels disagree with tf42")
                if not np.array_equal(np.load(S2C / f"{k}_groups.npy", allow_pickle=True).astype(str), groups):
                    raise ValueError(f"{k} groups disagree with tf42")
            if other != classes:
                raise ValueError(f"{k} class order disagrees with tf42")
        ometa = json.load(open(S6 / "orientation_meta.json"))
        with np.load(S2C / "chan_clean.npz", allow_pickle=True) as z:
            ids = [str(s) for s in z["ids"]]
        Po, ori_pred = _aligned_orientation(
            ometa, np.load(S6 / "orientation_oof_proba.npy"),
            np.load(S6 / "orientation_oof_pred.npy"), ids)
        df = pd.read_parquet(ROOT / "outputs/stage1/train_cache.parquet")
        df = df[~df["subject"].astype(str).isin(SB.BAD)]
        seq_meta = df.groupby("sequence_id", observed=True).agg(
            subject=("subject", "first"), gesture=("gesture", "first"),
            orientation=("orientation", "first")).reset_index()
    seq_meta = _validate(classes, y, groups, P, Po, ids, seq_meta, ori_pred)
    return classes, y, groups, P, Po, ometa, ids, seq_meta, ori_pred


def blend(P, ws):
    tot = sum(ws.values())
    out = np.zeros_like(next(iter(P.values())))
    for k, w in ws.items():
        if w:
            out += w * P[k]
    return out / max(tot, 1e-9)


def decode_subject_quotas(P, groups, folds, quota_for_subject):
    """Quota-OT with an explicit per-subject quota (robustness analyses)."""
    from scipy.optimize import linear_sum_assignment
    L = -np.log(np.clip(P, 1e-7, 1.0))
    pred = P.argmax(1).copy()
    for _, va in folds:
        for subject in np.unique(groups[va]):
            idx = np.intersect1d(np.where(groups == subject)[0], va)
            quota = np.asarray(quota_for_subject(subject, len(idx)), dtype=int)
            cols = np.repeat(np.arange(P.shape[1]), quota)
            if len(cols) != len(idx):
                pred[idx] = P[idx].argmax(1)
                continue
            rows, assigned = linear_sum_assignment(L[np.ix_(idx, cols)])
            pred[idx[rows]] = cols[assigned]
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path,
                    help="recompute from artifacts/stage6h without raw outputs or train.csv")
    ap.add_argument("--output-dir", type=Path,
                    help="result directory (default: outputs/stage6, or BUNDLE/results in bundle mode)")
    ap.add_argument("--no-export", action="store_true",
                    help="do not export the portable posterior bundle")
    args = ap.parse_args()
    out_dir = args.output_dir or (args.bundle / "results" if args.bundle else S6)
    out_dir.mkdir(parents=True, exist_ok=True)
    classes, y, groups, P, Po, ometa, ids, seq, ori_pred = load(args.bundle)
    hf1 = SB.make_hf1(classes)
    cell = seq.assign(subject=groups).groupby(
        ["subject", "gesture", "orientation"], observed=True).size()
    strat = np.array([1 if classes[i] in TARGET else 0 for i in y])
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42)
                 .split(np.arange(len(y)), strat, groups=groups))

    # ---- the ONLY posterior used: the frozen v2 (Quota-OT) blend -------
    Pb = blend(P, dict(SB.W))
    qvec = np.array([8 if c in TARGET + ["Text on phone"] else
                     (6 if c in ["Pull air toward your face", "Wave hello",
                                 "Write name in air"] else 2) for c in classes])
    p_arg = Pb.argmax(1)
    p_qot = SB.dec_gesture_quota(Pb, groups, folds, qvec)

    # ---- nested selection of lambda (the one remaining knob) -----------
    cand = {}
    for lam in LAMS:
        cand[lam] = SB.dec_joint(Pb, Po, groups, folds, cell,
                                 ometa["classes"], lam, classes=classes)
    picks, pred = [], np.zeros(len(y), dtype=np.int64)
    for tr, va in folds:
        best = (-1.0, None, None)
        for lam, p in cand.items():
            v = hf1(y[tr], p[tr])[0]
            if v > best[0]:
                best = (v, lam, p)
        picks.append(best[1])
        pred[va] = best[2][va]
    h_ori = hf1(y, pred)[0]
    h_qot = hf1(y, p_qot)[0]
    h_arg = hf1(y, p_arg)[0]
    print(f"nested lambda picks : {picks}")
    print(f"argmax (frozen)      {h_arg:.6f}")
    print(f"Quota-OT (frozen)    {h_qot:.6f}")
    print(f"OriOT (frozen,nested){h_ori:.6f}   delta {h_ori - h_qot:+.6f}")

    # ---- per-fold, paired tests ---------------------------------------
    pf_a, pf_q, pf_o = [], [], []
    for _, va in folds:
        pf_a.append(hf1(y[va], p_arg[va])[0])
        pf_q.append(hf1(y[va], p_qot[va])[0])
        pf_o.append(hf1(y[va], pred[va])[0])
    a, b = np.array(pf_q), np.array(pf_o)
    d = b - a
    t, pv = stats.ttest_rel(b, a)
    try:
        wst, wpv = stats.wilcoxon(b, a)
    except ValueError:
        wst, wpv = float("nan"), float("nan")
    print("\nper-fold:")
    for i, (x, z) in enumerate(zip(a, b)):
        print(f"  fold {i}  {x:.6f} -> {z:.6f}   {z - x:+.6f}")
    print(f"  mean {a.mean():.6f} (sd {a.std(ddof=1):.6f})  ->  "
          f"{b.mean():.6f} (sd {b.std(ddof=1):.6f})")
    print(f"  paired t={t:.4f} p={pv:.3e}   wilcoxon p={wpv}   "
          f"improved {int((d > 0).sum())}/5")

    # ---- paired subject-level bootstrap -------------------------------
    rng = np.random.default_rng(42)
    subs = np.unique(groups)
    sidx = {s: np.where(groups == s)[0] for s in subs}
    B = 4000
    ba = np.empty(B); bb = np.empty(B); bd = np.empty(B)
    for i in range(B):
        pick = rng.choice(subs, len(subs), replace=True)
        rows = np.concatenate([sidx[s] for s in pick])
        ba[i] = hf1(y[rows], p_qot[rows])[0]
        bb[i] = hf1(y[rows], pred[rows])[0]
        bd[i] = bb[i] - ba[i]
    print(f"\nbootstrap B={B}")
    print(f"  Quota-OT {ba.mean():.4f} CI [{np.percentile(ba,2.5):.4f},"
          f" {np.percentile(ba,97.5):.4f}]")
    print(f"  OriOT    {bb.mean():.4f} CI [{np.percentile(bb,2.5):.4f},"
          f" {np.percentile(bb,97.5):.4f}]")
    print(f"  delta    {bd.mean():+.4f} CI [{np.percentile(bd,2.5):+.4f},"
          f" {np.percentile(bd,97.5):+.4f}]  P(<=0)={float((bd<=0).mean()):.4f}")

    # ---- headroom / oracle / hard bucket ------------------------------
    oi = {c: i for i, c in enumerate(ometa["classes"])}
    tv = np.array([oi[o] for o in seq["orientation"].astype(str).values])
    Po_true = np.zeros((len(y), len(ometa["classes"])))
    Po_true[np.arange(len(y)), tv] = 1.0
    lam_fix = picks[0]
    h_oracle = hf1(y, SB.dec_joint(Pb, Po_true, groups, folds, cell,
                                   ometa["classes"], lam_fix,
                                   classes=classes))[0]
    h_bucket = hf1(y, SB.dec_bucket_cap(Pb, groups, folds, tv, cap=2))[0]
    h_bucket_pred = hf1(y, SB.dec_bucket_cap(
        Pb, groups, folds, ori_pred, cap=2))[0]
    h_lam0 = hf1(y, cand[LAMS[0]] * 0 + SB.dec_joint(
        Pb, Po, groups, folds, cell, ometa["classes"], 0.0, classes=classes))[0]
    print(f"\nlambda=0 (structure only) {h_lam0:.6f}")
    print(f"oracle posture           {h_oracle:.6f}")
    print(f"hard bucket, true ori    {h_bucket:.6f}")
    print(f"hard bucket, pred ori    {h_bucket_pred:.6f}")

    # ---- sensitivity ---------------------------------------------------
    sens = {}
    for err in [0.0, 0.02, 0.05, 0.10, 0.15, 0.20]:
        r2 = np.random.default_rng(7)
        oc = tv.copy()
        if err > 0:
            flip = r2.random(len(tv)) < err
            oc[flip] = (oc[flip] + r2.integers(1, len(ometa["classes"]),
                                               flip.sum())) % len(ometa["classes"])
        Po_e = np.zeros((len(y), len(ometa["classes"])))
        Po_e[np.arange(len(y)), oc] = 1.0
        sens[err] = round(float(hf1(y, SB.dec_joint(
            Pb, Po_e, groups, folds, cell, ometa["classes"], lam_fix,
            classes=classes))[0]), 6)
        print(f"  err={err:.2f}  {sens[err]:.6f}")

    # ---- fixed-lambda surface and blend-weight control ------------------
    lambda_surface = {str(lam): round(float(hf1(y, p)[0]), 6)
                      for lam, p in cand.items()}
    frozen_inplace = hf1(y, cand[lam_fix])[0]
    tuned_w = dict(SB.W)
    tuned_inplace = frozen_inplace
    for _ in range(3):
        improved = False
        for member in MEMBERS:
            cur = tuned_w[member]
            for step in (+0.05, -0.05):
                trial = dict(tuned_w)
                trial[member] = max(0.0, round(cur + step, 3))
                if sum(trial.values()) <= 0:
                    continue
                value = hf1(y, SB.dec_joint(
                    blend(P, trial), Po, groups, folds, cell,
                    ometa["classes"], lam_fix, classes=classes))[0]
                if value > tuned_inplace + 1e-9:
                    tuned_w, tuned_inplace = trial, value
                    improved = True
        if not improved:
            break
    print(f"lambda surface: {lambda_surface}")
    print(f"weight refit control: {frozen_inplace:.6f} -> {tuned_inplace:.6f}")

    loo = {"full": round(float(frozen_inplace), 6)}
    for member in MEMBERS:
        w2 = {k: v for k, v in SB.W.items() if k != member}
        p2 = SB.dec_joint(blend(P, w2), Po, groups, folds, cell,
                          ometa["classes"], lam_fix, classes=classes)
        loo[member] = round(float(hf1(y, p2)[0]), 6)

    q_swap_86 = qvec.copy()
    q_swap_86[qvec == 8], q_swap_86[qvec == 6] = 6, 8
    robust = {
        "exact": round(float(h_qot), 6),
        "oracle_subject_counts": round(float(hf1(y, decode_subject_quotas(
            Pb, groups, folds, lambda s, n: np.bincount(y[groups == s], minlength=len(classes))))[0]), 6),
        "uniform": round(float(hf1(y, SB.dec_gesture_quota(
            Pb, groups, folds, np.ones(len(classes))))[0]), 6),
        "swap_8_6": round(float(hf1(y, SB.dec_gesture_quota(
            Pb, groups, folds, q_swap_86))[0]), 6),
    }
    subs = np.unique(groups)
    corrupted, placebo = {}, []
    for rho in [0.10, 0.25, 0.50, 0.75, 1.00]:
        values = []
        for seed in range(20):
            rng = np.random.default_rng(1000 + seed)
            altered = {s: (rng.permutation(qvec) if rng.random() < rho else qvec) for s in subs}
            p = decode_subject_quotas(Pb, groups, folds,
                                      lambda s, n: SB.scale_quota(altered[s], n))
            values.append(hf1(y, p)[0])
        corrupted[str(rho)] = [round(float(np.mean(values)), 6), round(float(np.std(values, ddof=1)), 6)]
    for seed in range(20):
        rng = np.random.default_rng(2000 + seed)
        p = SB.dec_gesture_quota(Pb, groups, folds, rng.permutation(qvec))
        placebo.append(hf1(y, p)[0])
    robust["corrupted_quota"] = corrupted
    robust["placebo_permutation"] = [round(float(np.mean(placebo)), 6),
                                     round(float(np.std(placebo, ddof=1)), 6),
                                     round(float(np.min(placebo)), 6), round(float(np.max(placebo)), 6)]
    print(f"leave-one-member-out: {loo}")
    print(f"quota robustness: {robust}")

    # ---- per-class ------------------------------------------------------
    per_class = {}
    for i, c in enumerate(classes):
        per_class[c] = dict(
            argmax=round(float(f1_score((y == i).astype(int),
                                        (p_arg == i).astype(int), zero_division=0)), 4),
            quota_ot=round(float(f1_score((y == i).astype(int),
                                          (p_qot == i).astype(int), zero_division=0)), 4),
            oriot=round(float(f1_score((y == i).astype(int),
                                       (pred == i).astype(int), zero_division=0)), 4),
            n=int((y == i).sum()))
    print("\nper-class (argmax / Quota-OT / OriOT), delta over Quota-OT:")
    for c, v in sorted(per_class.items(),
                       key=lambda kv: -(kv[1]["oriot"] - kv[1]["quota_ot"])):
        print(f"  {c:44s} {v['argmax']:.4f} {v['quota_ot']:.4f} "
              f"{v['oriot']:.4f}  {v['oriot']-v['quota_ot']:+.4f}")

    def l1(p):
        tot = []
        for s in np.unique(groups):
            m = groups == s
            aa = np.bincount(y[m], minlength=len(classes))
            bb_ = np.bincount(p[m], minlength=len(classes))
            tot.append(np.abs(aa - bb_).sum())
        return float(np.mean(tot))
    cnt = dict(argmax=round(l1(p_arg), 4), quota_ot=round(l1(p_qot), 4),
               oriot=round(l1(pred), 4))
    print(f"\ncount L1 per subject: {cnt}")

    t0 = time.time()
    SB.dec_joint(Pb, Po, groups, folds, cell, ometa["classes"], lam_fix,
                 classes=classes)
    dt = time.time() - t0

    h, bn, m9, b8 = hf1(y, pred)
    out = dict(
        frozen_weights={k: float(v) for k, v in SB.W.items()},
        nested_lambda_picks=[float(x) for x in picks],
        headline=dict(
            argmax=dict(h_f1=round(float(h_arg), 6), acc=round(float(accuracy_score(y, p_arg)), 4),
                        **{k: round(float(v), 4) for k, v in
                        zip(["binary", "macro9", "bfrb8"], hf1(y, p_arg)[1:])}),
            quota_ot=dict(h_f1=round(float(h_qot), 6), acc=round(float(accuracy_score(y, p_qot)), 4),
                          **{k: round(float(v), 4) for k, v in
                          zip(["binary", "macro9", "bfrb8"], hf1(y, p_qot)[1:])}),
            oriot=dict(h_f1=round(float(h), 6), binary=round(float(bn), 4),
                       macro9=round(float(m9), 4), bfrb8=round(float(b8), 4),
                       acc=round(float(accuracy_score(y, pred)), 4))),
        delta=dict(h_f1=round(float(h - h_qot), 6)),
        per_fold=dict(argmax=[round(float(v), 6) for v in pf_a],
                      quota_ot=[round(float(v), 6) for v in a],
                      oriot=[round(float(v), 6) for v in b]),
        sd=dict(quota_ot=round(float(a.std(ddof=1)), 6),
                oriot=round(float(b.std(ddof=1)), 6)),
        paired_t=dict(t=round(float(t), 4), p=float(pv)),
        wilcoxon=dict(W=float(wst), p=float(wpv)),
        folds_improved=int((d > 0).sum()),
        bootstrap=dict(B=B,
                       quota_ot_ci=[round(float(np.percentile(ba, 2.5)), 4),
                                    round(float(np.percentile(ba, 97.5)), 4)],
                       oriot_ci=[round(float(np.percentile(bb, 2.5)), 4),
                                 round(float(np.percentile(bb, 97.5)), 4)],
                       delta_mean=round(float(bd.mean()), 4),
                       delta_ci=[round(float(np.percentile(bd, 2.5)), 4),
                                 round(float(np.percentile(bd, 97.5)), 4)],
                       p_delta_le_0=float((bd <= 0).mean())),
        info=dict(lambda0_structure_only=round(float(h_lam0), 6),
                  oracle_posture=round(float(h_oracle), 6),
                  hard_bucket_true=round(float(h_bucket), 6),
                  hard_bucket_pred=round(float(h_bucket_pred), 6)),
        sensitivity={str(k): v for k, v in sens.items()},
        lambda_surface=lambda_surface,
        weight_refit=dict(frozen_inplace=round(float(frozen_inplace), 6),
                          tuned_inplace=round(float(tuned_inplace), 6),
                          delta=round(float(tuned_inplace - frozen_inplace), 6),
                          tuned_weights={k: float(v) for k, v in tuned_w.items()}),
        leave_one_member_out=loo,
        quota_robustness=robust,
        per_class=per_class,
        count_L1=cnt,
        runtime=dict(decode_ms=round(dt * 1000, 1),
                     us_per_sequence=round(dt / len(y) * 1e6, 2)),
        provenance=dict(source="portable_bundle" if args.bundle else "training_outputs",
                        n_sequences=len(y), n_subjects=len(np.unique(groups)),
                        classes=classes, members=list(MEMBERS),
                        historical_reference=dict(argmax=0.8720, quota_ot=0.9079,
                                                  oriot=0.9416),
                        note="Historical reference is not an acceptance target. "
                             "This file records the metrics of the inputs actually loaded."))
    json.dump(out, open(out_dir / "stage6h_freeze.json", "w"), indent=2)
    np.save(out_dir / "stage6h_freeze_pred.npy", pred)
    np.save(out_dir / "stage6h_freeze_quotaot.npy", p_qot)
    if not args.bundle and not args.no_export:
        export_bundle(classes, y, groups, P, Po, ometa, ids, seq, ori_pred, out_dir)
    print(f"\n[HEADLINE] Quota-OT {h_qot:.6f} -> OriOT {h:.6f} "
          f"(delta {h - h_qot:+.6f}), weights frozen")
    print(f"[saved] {out_dir/'stage6h_freeze.json'}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def export_bundle(classes, y, groups, P, Po, ometa, ids, seq_meta, ori_pred, result_dir):
    """Small, Git-trackable inputs needed to reproduce every decoder result."""
    post = BUNDLE / "posteriors"
    post.mkdir(parents=True, exist_ok=True)
    (BUNDLE / "results").mkdir(parents=True, exist_ok=True)
    json.dump(classes, open(BUNDLE / "classes.json", "w"), indent=2)
    bundle_ometa = dict(ometa)
    bundle_ometa["seq_ids"] = list(map(str, ids))
    json.dump(bundle_ometa, open(BUNDLE / "orientation_meta.json", "w"), indent=2)
    seq_meta.to_csv(BUNDLE / "sequence_meta.csv", index=False)
    np.save(BUNDLE / "labels.npy", y)
    np.save(BUNDLE / "groups.npy", groups.astype(str))
    np.save(BUNDLE / "ids.npy", np.array([str(i) for i in ids]))
    np.save(BUNDLE / "orientation_proba.npy", Po)
    np.save(BUNDLE / "orientation_pred.npy", ori_pred)
    for name, p in P.items():
        np.save(post / f"{name}.npy", p)
    for name in ["stage6h_freeze.json", "stage6h_freeze_pred.npy", "stage6h_freeze_quotaot.npy"]:
        shutil.copy2(result_dir / name, BUNDLE / "results" / name)
    import torch
    manifest = dict(
        schema_version=1,
        python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
        cuda=torch.cuda.is_available(),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        n_sequences=len(y), n_subjects=len(np.unique(groups)), classes=classes,
        member_order=list(MEMBERS), orientation_order=list(ometa["classes"]),
        orientation_seq_ids=list(map(str, ids)),
        split="StratifiedGroupKFold(5, shuffle=True, random_state=42), groups=subject, strat=Target",
        decode="python src/stage6h_freeze.py --bundle artifacts/stage6h --output-dir artifacts/stage6h/results",
        training="python -u src/reproduce_stage6h.py",
        files={str(p.relative_to(BUNDLE)): sha256(p) for p in sorted(BUNDLE.rglob("*"))
               if p.is_file() and p.name not in {"run_manifest.json", "SHA256SUMS.txt"}})
    json.dump(manifest, open(BUNDLE / "run_manifest.json", "w"), indent=2)
    with open(BUNDLE / "SHA256SUMS.txt", "w") as f:
        for p in sorted(BUNDLE.rglob("*")):
            if p.is_file() and p.name not in {"SHA256SUMS.txt", "run_manifest.json"}:
                f.write(f"{sha256(p)}  {p.relative_to(BUNDLE).as_posix()}\n")
    print(f"[bundle] {BUNDLE} ({len(manifest['files'])} files, SHA256 recorded)")


if __name__ == "__main__":
    main()
