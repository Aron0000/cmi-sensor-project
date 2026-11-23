# -*- coding: utf-8 -*-
"""
Stage 2c (addendum) - fuse the new multi-branch CNN with the LightGBM baseline.

Motivation (our own contribution, item I12):
  * the LightGBM baseline reaches binary F1 = 0.9751 (Target vs Non-Target is
    essentially saturated for it), while the CNN is stronger on the 8-way BFRB
    discrimination -> their error structures are complementary.
  * the official metric is H-F1 = 0.5*F1_binary + 0.5*macroF1(8 BFRB + collapsed
    non_target), so we blend probabilities and search the weight on OOF with the
    OFFICIAL metric (not plain accuracy).

Sequence alignment
  stage2c builds its arrays from `sorted(train.sequence_id.unique())` after
  dropping the two upside-down subjects; `outputs/stage1/train_sequence_index.csv`
  is stored in exactly that same order (verified: its sequence_id column is
  sorted, and stage2's y_true/groups match it element-wise).  So the stage2c
  rows are simply `index_csv[~subject.isin(BAD_SUBJECTS)]`.

Run:  ./.venv/Scripts/python.exe stage2c_fusion.py
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path("E:/cmi-detect")
OUT = ROOT / "outputs/stage2c"
S1 = ROOT / "outputs/stage1"
S2 = ROOT / "outputs/stage2"

BAD_SUBJECTS = ["SUBJ_045235", "SUBJ_019262"]
TARGET_GESTURES = [
    "Above ear - pull hair", "Cheek - pinch skin", "Eyebrow - pull hair",
    "Eyelash - pull hair", "Forehead - pull hairline", "Forehead - scratch",
    "Neck - pinch skin", "Neck - scratch",
]


def hierarchical_f1(yt_names, yp_names):
    tb = np.array([g in TARGET_GESTURES for g in yt_names])
    pb = np.array([g in TARGET_GESTURES for g in yp_names])
    f_bin = f1_score(tb, pb, pos_label=True, zero_division=0)
    ct = [g if g in TARGET_GESTURES else "non_target" for g in yt_names]
    cp = [g if g in TARGET_GESTURES else "non_target" for g in yp_names]
    f_mac = f1_score(ct, cp, average="macro", labels=sorted(set(ct) | set(cp)),
                     zero_division=0)
    return 0.5 * f_bin + 0.5 * f_mac, f_bin, f_mac


def main():
    classes = json.load(open(OUT / "public_cnn_classes.json", encoding="utf-8"))
    K = len(classes)
    y = np.load(OUT / "public_cnn_y.npy")
    groups = np.load(OUT / "public_cnn_groups.npy", allow_pickle=True).astype(str)
    P_full = np.load(OUT / "public_cnn_oof_full.npy")
    P_imu = np.load(OUT / "public_cnn_oof_imu.npy")

    idx = pd.read_csv(S1 / "train_sequence_index.csv")
    keep = ~idx["subject"].astype(str).isin(BAD_SUBJECTS)
    assert keep.sum() == len(y), (keep.sum(), len(y))
    assert (idx.loc[keep.values, "gesture"].to_numpy() ==
            np.array([classes[i] for i in y])).all()

    gbt_classes = json.load(open(S2 / "label_classes.json", encoding="utf-8"))
    assert gbt_classes == classes, "class order mismatch between stage2 and stage2c"
    P_gbt = np.load(S2 / "oof_proba.npy")[keep.values]        # (N, K)

    yt_names = [classes[i] for i in y]
    rows = []

    def report(tag, P):
        pred = P.argmax(1)
        h, b, m = hierarchical_f1(yt_names, [classes[i] for i in pred])
        m18 = f1_score(y, pred, average="macro")
        acc = accuracy_score(y, pred)
        bf = f1_score(y, pred, average=None)
        t = [i for i, c in enumerate(classes) if c in TARGET_GESTURES]
        rows.append(dict(model=tag, h_f1=round(float(h), 4),
                         binary_f1=round(float(b), 4),
                         macro_f1_9class=round(float(m), 4),
                         macro_f1_18class=round(float(m18), 4),
                         bfrb8_macro_f1=round(float(bf[t].mean()), 4),
                         accuracy=round(float(acc), 4)))
        print(f"{tag:34s} H-F1={h:.4f} (bin={b:.4f}, macro9={m:.4f}) "
              f"macro18={m18:.4f} bfrb8={bf[t].mean():.4f} acc={acc:.4f}")
        return h

    report("CNN (stage2c, full)", P_full)
    report("CNN (stage2c, IMU-only)", P_imu)
    report("LightGBM (stage2)", P_gbt)

    # ---- blend search on the OFFICIAL metric --------------------------------
    best_w, best_h = None, -1.0
    curve = []
    for w in np.arange(0.0, 1.01, 0.05):
        P = w * P_full + (1 - w) * P_gbt
        pred = P.argmax(1)
        h, b, m = hierarchical_f1(yt_names, [classes[i] for i in pred])
        curve.append((round(float(w), 2), round(float(h), 4)))
        if h > best_h:
            best_h, best_w = h, w
    print(f"\nblend weight search (w*CNN + (1-w)*GBT): best w={best_w:.2f} "
          f"H-F1={best_h:.4f}")
    print("  curve:", curve)
    report(f"CNN*GBT blend (w={best_w:.2f})", best_w * P_full + (1 - best_w) * P_gbt)

    # fixed, non-tuned reference point
    report("CNN*GBT blend (w=0.75, untuned)",
           0.75 * P_full + 0.25 * P_gbt)

    # ---- per-fold spread of the best configuration --------------------------
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    strat = np.array([1 if c in TARGET_GESTURES else 0 for c in
                      np.array([classes[i] for i in y])])
    Pbest = best_w * P_full + (1 - best_w) * P_gbt
    fh = []
    for tr, va in sgkf.split(np.arange(len(y)), strat, groups=groups):
        h, _, _ = hierarchical_f1([classes[i] for i in y[va]],
                                  [classes[i] for i in Pbest[va].argmax(1)])
        fh.append(round(float(h), 4))
    print(f"\nper-fold H-F1 (blend): {fh}  mean={np.mean(fh):.4f} "
          f"+/- {np.std(fh):.4f}")

    json.dump(dict(rows=rows, best_w=float(best_w), curve=curve,
                   per_fold_blend=fh,
                   blend_mean=round(float(np.mean(fh)), 4),
                   blend_std=round(float(np.std(fh)), 4)),
              open(OUT / "fusion_metrics.json", "w"), indent=2)
    pd.DataFrame(rows).to_csv(OUT / "fusion_comparison.csv", index=False)
    print("\nsaved -> outputs/stage2c/fusion_metrics.json, fusion_comparison.csv")


if __name__ == "__main__":
    main()
