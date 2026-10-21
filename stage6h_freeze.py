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
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

import stage6b_decoder as SB

ROOT = Path("E:/cmi-detect")
S2C = ROOT / "outputs/stage2c"
S2E = ROOT / "outputs/stage2e"
S6 = ROOT / "outputs/stage6"
TARGET = SB.TARGET
MEMBERS = ["cnn_hier", "m43", "m44", "m42", "tf42", "gbt_s"]
SRC = {k: S2C / f"{k}_oof_full.npy" for k in MEMBERS}
SRC["gbt_s"] = S2E / "gbt_slevel_oof.npy"
LAMS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]


def load():
    classes = json.load(open(S2C / "tf42_classes.json"))
    y = np.load(S2C / "tf42_y.npy")
    groups = np.load(S2C / "tf42_groups.npy", allow_pickle=True).astype(str)
    P = {k: np.load(f) for k, f in SRC.items()}
    ometa = json.load(open(S6 / "orientation_meta.json"))
    Po_full = np.load(S6 / "orientation_oof_proba.npy")
    ids = list(np.load(S2C / "chan_clean.npz", allow_pickle=True)["ids"])
    pos = {s: i for i, s in enumerate(ometa["seq_ids"])}
    Po = Po_full[[pos[i] for i in ids]]
    return classes, y, groups, P, Po, ometa, ids


def blend(P, ws):
    tot = sum(ws.values())
    out = np.zeros_like(next(iter(P.values())))
    for k, w in ws.items():
        if w:
            out += w * P[k]
    return out / max(tot, 1e-9)


def main():
    classes, y, groups, P, Po, ometa, ids = load()
    hf1 = SB.make_hf1(classes)
    df = pd.read_parquet(ROOT / "outputs/stage1/train_cache.parquet")
    df = df[~df["subject"].astype(str).isin(SB.BAD)]
    seq = df.groupby("sequence_id", observed=True).agg(
        subject=("subject", "first"), gesture=("gesture", "first"),
        orientation=("orientation", "first")).reset_index()
    seq = seq.set_index("sequence_id").loc[ids].reset_index()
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
    pf_q, pf_o = [], []
    for _, va in folds:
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
        Pb, groups, folds, np.load(S6 / "orientation_oof_pred.npy"), cap=2))[0]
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
            argmax=dict(h_f1=round(float(h_arg), 6), **{k: round(float(v), 4) for k, v in
                        zip(["binary", "macro9", "bfrb8"],
                            hf1(y, p_arg)[1:])}),
            quota_ot=dict(h_f1=round(float(h_qot), 6), **{k: round(float(v), 4) for k, v in
                          zip(["binary", "macro9", "bfrb8"], hf1(y, p_qot)[1:])}),
            oriot=dict(h_f1=round(float(h), 6), binary=round(float(bn), 4),
                       macro9=round(float(m9), 4), bfrb8=round(float(b8), 4),
                       acc=round(float(accuracy_score(y, pred)), 4))),
        delta=dict(h_f1=round(float(h - h_qot), 6)),
        per_fold=dict(quota_ot=[round(float(v), 6) for v in a],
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
        per_class=per_class,
        count_L1=cnt,
        runtime=dict(decode_ms=round(dt * 1000, 1),
                     us_per_sequence=round(dt / len(y) * 1e6, 2)))
    json.dump(out, open(S6 / "stage6h_freeze.json", "w"), indent=2)
    np.save(S6 / "stage6h_freeze_pred.npy", pred)
    np.save(S6 / "stage6h_freeze_quotaot.npy", p_qot)
    print(f"\n[HEADLINE] Quota-OT {h_qot:.6f} -> OriOT {h:.6f} "
          f"(delta {h - h_qot:+.6f}), weights frozen")
    print(f"[saved] {S6/'stage6h_freeze.json'}")


if __name__ == "__main__":
    main()
