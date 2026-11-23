# -*- coding: utf-8 -*-
"""
Stage 6f - statistics for the FINAL configuration (stage 6e).

  * per-fold H-F1 of Quota-OT vs OriOT, paired t-test, Wilcoxon, sign test
  * PAIRED subject-level bootstrap of the difference (same resample for both)
  * sensitivity to orientation-prediction error (label-flip injection)
  * runtime

Run:  ./.venv/Scripts/python.exe stage6f_stats.py
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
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
LAM = 0.75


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
    return classes, y, groups, P, Po, ometa["classes"], ids


def blend(P, ws):
    tot = sum(ws.values())
    out = np.zeros_like(next(iter(P.values())))
    for k, w in ws.items():
        if w:
            out += w * P[k]
    return out / max(tot, 1e-9)


def hf1_on(hf1, y, p, idx):
    return hf1(y[idx], p[idx])[0]


def main():
    classes, y, groups, P, Po, ori_classes, ids = load()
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

    w_new = json.load(open(S6 / "stage6d_final.json"))["final_weights"]
    w_new = {k: float(v) for k, v in w_new.items()}
    Pb_new = blend(P, w_new)
    Pb_old = blend(P, dict(SB.W))

    qvec = np.array([8 if c in TARGET + ["Text on phone"] else
                     (6 if c in ["Pull air toward your face", "Wave hello",
                                 "Write name in air"] else 2) for c in classes])
    p_qot = SB.dec_gesture_quota(Pb_old, groups, folds, qvec)
    t0 = time.time()
    p_ori = SB.dec_joint(Pb_new, Po, groups, folds, cell, ori_classes, LAM,
                         classes=classes)
    t_dec = time.time() - t0
    p_ori_nested = np.load(S6 / "stage6e_nested_pred.npy")

    # ------------------ per fold ----------------------------------------
    pf = {"quota_ot": [], "oriot": [], "oriot_nested": []}
    for tr, va in folds:
        pf["quota_ot"].append(hf1_on(hf1, y, p_qot, va))
        pf["oriot"].append(hf1_on(hf1, y, p_ori, va))
        pf["oriot_nested"].append(hf1_on(hf1, y, p_ori_nested, va))
    a = np.array(pf["quota_ot"]); b = np.array(pf["oriot_nested"])
    print("=== per-fold H-F1 ===")
    for i, (x, z) in enumerate(zip(a, b)):
        print(f"  fold {i}  Quota-OT {x:.6f}   OriOT {z:.6f}   {z - x:+.6f}")
    print(f"  mean    Quota-OT {a.mean():.6f} (sd {a.std(ddof=1):.6f})   "
          f"OriOT {b.mean():.6f} (sd {b.std(ddof=1):.6f})")

    d = b - a
    t, pv = stats.ttest_rel(b, a)
    try:
        wst, wpv = stats.wilcoxon(b, a)
    except ValueError:
        wst, wpv = float("nan"), float("nan")
    print(f"\n=== paired tests (n=5 folds) ===")
    print(f"  mean delta      {d.mean():+.6f}")
    print(f"  paired t-test   t={t:.4f}  p={pv:.3e}")
    print(f"  Wilcoxon        W={wst}  p={wpv:.4f}")
    print(f"  folds improved  {int((d > 0).sum())}/5   "
          f"sign test p={2 ** -5:.4f} (floor)")

    # ------------------ PAIRED subject-level bootstrap -------------------
    rng = np.random.default_rng(42)
    subs = np.unique(groups)
    sidx = {s: np.where(groups == s)[0] for s in subs}
    B = 4000
    boot_a = np.empty(B); boot_b = np.empty(B); boot_d = np.empty(B)
    for i in range(B):
        pick = rng.choice(subs, len(subs), replace=True)
        rows = np.concatenate([sidx[s] for s in pick])
        boot_a[i] = hf1(y[rows], p_qot[rows])[0]
        boot_b[i] = hf1(y[rows], p_ori_nested[rows])[0]
        boot_d[i] = boot_b[i] - boot_a[i]
    lo_a, hi_a = np.percentile(boot_a, [2.5, 97.5])
    lo_b, hi_b = np.percentile(boot_b, [2.5, 97.5])
    lo_d, hi_d = np.percentile(boot_d, [2.5, 97.5])
    print(f"\n=== paired subject-level bootstrap (B={B}) ===")
    print(f"  Quota-OT   {boot_a.mean():.4f}  95% CI [{lo_a:.4f}, {hi_a:.4f}]")
    print(f"  OriOT      {boot_b.mean():.4f}  95% CI [{lo_b:.4f}, {hi_b:.4f}]")
    print(f"  delta      {boot_d.mean():+.4f}  95% CI [{lo_d:.4f}, {hi_d:.4f}]  "
          f"P(delta<=0)={float((boot_d <= 0).mean()):.4f}")

    # ------------------ orientation-error sensitivity --------------------
    print(f"\n=== sensitivity to orientation-prediction error ===")
    o_true = seq["orientation"].astype(str).values
    oi = {c: i for i, c in enumerate(ori_classes)}
    tv = np.array([oi[o] for o in o_true])
    sens = {}
    for err in [0.0, 0.02, 0.05, 0.10, 0.15, 0.20]:
        r2 = np.random.default_rng(7)
        oc = tv.copy()
        if err > 0:
            flip = r2.random(len(tv)) < err
            oc[flip] = (oc[flip] + r2.integers(1, len(ori_classes), flip.sum())
                        ) % len(ori_classes)
        Po_e = np.zeros((len(y), len(ori_classes)))
        Po_e[np.arange(len(y)), oc] = 1.0
        p = SB.dec_joint(Pb_new, Po_e, groups, folds, cell, ori_classes, LAM,
                         classes=classes)
        sens[err] = round(float(hf1(y, p)[0]), 6)
        print(f"  err={err:.2f}  H-F1={sens[err]:.6f}")
    # hard-bucket decoder for comparison
    p_bucket = SB.dec_bucket_cap(Pb_new, groups, folds, tv, cap=2)
    sens["bucket_true_ori"] = round(float(hf1(y, p_bucket)[0]), 6)
    print(f"  [hard bucket, TRUE orientation] H-F1={sens['bucket_true_ori']:.6f}")

    print(f"\n=== runtime ===")
    print(f"  one full decode: {t_dec*1000:.1f} ms  "
          f"({t_dec/len(y)*1e6:.2f} us per sequence, N={len(y)})")

    out = dict(
        per_fold={k: [round(float(v), 6) for v in vs] for k, vs in pf.items()},
        mean=dict(quota_ot=round(float(a.mean()), 6),
                  oriot_nested=round(float(b.mean()), 6)),
        sd=dict(quota_ot=round(float(a.std(ddof=1)), 6),
                oriot_nested=round(float(b.std(ddof=1)), 6)),
        paired_t=dict(t=round(float(t), 4), p=float(pv)),
        wilcoxon=dict(W=float(wst), p=float(wpv)),
        folds_improved=int((d > 0).sum()),
        bootstrap=dict(B=B,
                       quota_ot_ci=[round(float(lo_a), 4), round(float(hi_a), 4)],
                       oriot_ci=[round(float(lo_b), 4), round(float(hi_b), 4)],
                       delta_mean=round(float(boot_d.mean()), 4),
                       delta_ci=[round(float(lo_d), 4), round(float(hi_d), 4)],
                       p_delta_le_0=float((boot_d <= 0).mean())),
        sensitivity=sens,
        runtime=dict(decode_ms=round(float(t_dec * 1000), 1),
                     us_per_sequence=round(float(t_dec / len(y) * 1e6), 2)))
    json.dump(out, open(S6 / "stage6f_stats.json", "w"), indent=2)
    print(f"\n[saved] {S6/'stage6f_stats.json'}")


if __name__ == "__main__":
    main()
