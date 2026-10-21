# -*- coding: utf-8 -*-
"""Second independent audit: statistics, per-class table, data-shape claims."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path("E:/cmi-detect")
S2C = ROOT / "outputs/stage2c"
S2E = ROOT / "outputs/stage2e"
S3A = ROOT / "outputs/stage3a"

TARGET = ["Above ear - pull hair", "Cheek - pinch skin", "Eyebrow - pull hair",
          "Eyelash - pull hair", "Forehead - pull hairline", "Forehead - scratch",
          "Neck - pinch skin", "Neck - scratch"]


def h_f1(yt, yp, classes):
    tb = np.isin(yt, [classes.index(g) for g in TARGET])
    pb = np.isin(yp, [classes.index(g) for g in TARGET])
    tp = int((tb & pb).sum()); fp = int((~tb & pb).sum()); fn = int((tb & ~pb).sum())
    f_bin = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0

    def col(a):
        return np.array([classes[i] if classes[i] in TARGET else "NT" for i in a])
    f9 = f1_score(col(yt), col(yp), average="macro",
                  labels=sorted(set(TARGET + ["NT"])), zero_division=0)
    return 0.5 * f_bin + 0.5 * f9


def main():
    classes = json.load(open(S2C / "tf42_classes.json"))
    y = np.load(S2C / "tf42_y.npy")
    groups = np.load(S2C / "tf42_groups.npy", allow_pickle=True).astype(str)

    # ---- claim: samples per sequence min/median/max = 29 / 59 / 700 -------
    df = pd.read_parquet(ROOT / "outputs/stage1/train_cache.parquet")
    n = df.groupby("sequence_id", observed=True).size()
    print(f"samples/sequence  min={n.min()} median={int(n.median())} max={n.max()}")

    # ---- claim: SEQ_000007, T=57, Cheek - pinch skin, ToF -1 = 18% -------
    sub = df[df["sequence_id"] == "SEQ_000007"]
    if len(sub):
        tof = [c for c in df.columns if c.startswith("tof_")]
        miss = float((sub[tof] == -1).to_numpy().mean())
        print(f"SEQ_000007 rows={len(sub)} gesture={sub['gesture'].iloc[0]} "
              f"tof_missing={miss:.4f}")
    else:
        print("SEQ_000007 not found; scanning for any T=57 Cheek sequence")
        cand = df[df["gesture"] == "Cheek - pinch skin"].groupby("sequence_id").size()
        print("  Cheek sequences with 57 samples:", int((cand == 57).sum()))

    # ---- per-class F1: argmax vs Quota-OT --------------------------------
    pred_arg = None
    src = {"cnn_hier": "cnn_hier_oof_full.npy", "m42": "m42_oof_full.npy",
           "m43": "m43_oof_full.npy", "m44": "m44_oof_full.npy",
           "tf42": "tf42_oof_full.npy"}
    W = {"cnn_hier": 0.55, "m43": 0.20, "gbt_s": 0.15,
         "m44": 0.10, "tf42": 0.10, "m42": 0.05}
    tot = sum(W.values())
    P = np.zeros((len(y), len(classes)))
    for k, f in src.items():
        P += (W[k] / tot) * np.load(S2C / f)
    P += (W["gbt_s"] / tot) * np.load(S2E / "gbt_slevel_oof.npy")

    pred_a = P.argmax(1)
    pred_q = np.load(S3A / "stage3g_final_pred.npy")
    rows = []
    for i, c in enumerate(classes):
        fa = f1_score((y == i).astype(int), (pred_a == i).astype(int), zero_division=0)
        fq = f1_score((y == i).astype(int), (pred_q == i).astype(int), zero_division=0)
        rows.append((c, fa, fq, fq - fa))
    rows.sort(key=lambda r: -r[3])
    print("\n=== per-class F1 (argmax -> Quota-OT) ===")
    for c, fa, fq, d in rows:
        print(f"  {c:44s} {fa:.4f} -> {fq:.4f}  {d:+.4f}")

    # ---- count misallocation L1 ------------------------------------------
    seq = (df.groupby("sequence_id", observed=True)
           .agg(subject=("subject", "first"), gesture=("gesture", "first")).reset_index())
    ids = np.load(S2C / "tf42_seq_ids.npy", allow_pickle=True).astype(str) \
        if (S2C / "tf42_seq_ids.npy").exists() else None
    print("\n(count-L1 check needs seq id alignment; see note)")

    # ---- subject-level bootstrap ----------------------------------------
    rng = np.random.default_rng(0)
    subs = np.unique(groups)
    idx_by_s = {s: np.where(groups == s)[0] for s in subs}
    ha, hq = [], []
    for _ in range(2000):
        pick = rng.choice(subs, size=len(subs), replace=True)
        rows_i = np.concatenate([idx_by_s[s] for s in pick])
        ha.append(h_f1(y[rows_i], pred_a[rows_i], classes))
        hq.append(h_f1(y[rows_i], pred_q[rows_i], classes))
    ha = np.array(ha); hq = np.array(hq); d = hq - ha
    print(f"\n=== subject-level bootstrap (2000 reps) ===")
    print(f"  Quota-OT 95% CI  [{np.percentile(hq,2.5):.4f}, {np.percentile(hq,97.5):.4f}]")
    print(f"  baseline  95% CI  [{np.percentile(ha,2.5):.4f}, {np.percentile(ha,97.5):.4f}]")
    print(f"  delta    95% CI  [{np.percentile(d,2.5):+.4f}, {np.percentile(d,97.5):+.4f}]"
          f"   P(d<=0)={float((d<=0).mean()):.4f}")

    # ---- paired t-test over folds ---------------------------------------
    strat = np.array([1 if classes[i] in TARGET else 0 for i in y])
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True,
                                      random_state=42).split(
        np.arange(len(y)), strat, groups=groups))
    fa = [h_f1(y[va], pred_a[va], classes) for _, va in folds]
    fq = [h_f1(y[va], pred_q[va], classes) for _, va in folds]
    dif = np.array(fq) - np.array(fa)
    from scipy import stats
    t, p = stats.ttest_rel(fq, fa)
    print(f"\n  per-fold argmax {[round(v,4) for v in fa]} mean={np.mean(fa):.4f} sd={np.std(fa,ddof=1):.4f}")
    print(f"  per-fold quota  {[round(v,4) for v in fq]} mean={np.mean(fq):.4f} sd={np.std(fq,ddof=1):.4f}")
    print(f"  paired t={t:.4f} p={p:.3e}  positive folds={(dif>0).sum()}/5")


if __name__ == "__main__":
    main()
