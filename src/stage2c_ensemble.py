# -*- coding: utf-8 -*-
"""
Stage 2c (final) - three-way ensemble of
    (a) CNN run #1 : public recipe, 120 epochs, seed 42
    (b) CNN run #2 : + metric-aligned hierarchical loss (ours), 180 epochs, seed 43
    (c) LightGBM   : stage-2 baseline with 268 hand-crafted aggregate features

All three use StratifiedGroupKFold(5) grouped by `subject` with random_state=42,
so their OOF rows are aligned element-wise and can be blended directly.

To avoid over-fitting the blend weights to OOF we report BOTH the OOF-tuned
weights and a fixed, untuned reference point.

Run:  ./.venv/Scripts/python.exe stage2c_ensemble.py
"""

import json
import itertools
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path("E:/cmi-detect")
OUT = ROOT / "outputs/stage2c"
S1 = ROOT / "outputs/stage1"
S2 = ROOT / "outputs/stage2"
TOF_OUT = TOF = None  # placeholder to keep namespace small

BAD_SUBJECTS = ["SUBJ_045235", "SUBJ_019262"]
TARGET_GESTURES = [
    "Above ear - pull hair", "Cheek - pinch skin", "Eyebrow - pull hair",
    "Eyelash - pull hair", "Forehead - pull hairline", "Forehead - scratch",
    "Neck - pinch skin", "Neck - scratch",
]


def make_fast_hf1(classes):
    """Vectorised official H-F1 over integer label arrays."""
    K = len(classes)
    T = np.array(sorted(classes.index(g) for g in TARGET_GESTURES))
    NT = np.array([i for i in range(K) if i not in set(T.tolist())])
    collapse = np.full(K, 8, dtype=np.int64)
    for pos, c in enumerate(T):
        collapse[c] = pos

    def hf1(yt, yp):
        tb = np.isin(yt, T)
        pb = np.isin(yp, T)
        tp = int((tb & pb).sum()); fp = int((~tb & pb).sum()); fn = int((tb & ~pb).sum())
        f_bin = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        ct = collapse[yt]; cp = collapse[yp]
        f1s = np.empty(9)
        for c in range(9):
            a = int(((ct == c) & (cp == c)).sum())
            b = int(((ct != c) & (cp == c)).sum())
            d = int(((ct == c) & (cp != c)).sum())
            f1s[c] = 2 * a / (2 * a + b + d) if (2 * a + b + d) else 0.0
        mac9 = float(f1s.mean())
        return 0.5 * f_bin + 0.5 * mac9, f_bin, mac9, float(f1s[:8].mean())
    return hf1


def main():
    classes = json.load(open(OUT / "public_cnn_classes.json", encoding="utf-8"))
    K = len(classes)
    hf1 = make_fast_hf1(classes)

    y = np.load(OUT / "public_cnn_y.npy")
    groups = np.load(OUT / "public_cnn_groups.npy", allow_pickle=True).astype(str)

    P1 = np.load(OUT / "public_cnn_oof_full.npy")
    P1i = np.load(OUT / "public_cnn_oof_imu.npy")
    P2 = np.load(OUT / "cnn_hier_oof_full.npy")
    P2i = np.load(OUT / "cnn_hier_oof_imu.npy")

    idx = pd.read_csv(S1 / "train_sequence_index.csv")
    keep = (~idx["subject"].astype(str).isin(BAD_SUBJECTS)).to_numpy()
    gbt_classes = json.load(open(S2 / "label_classes.json", encoding="utf-8"))
    assert gbt_classes == classes and keep.sum() == len(y)
    P3 = np.load(S2 / "oof_proba.npy")[keep]

    rows = []

    def rep(tag, P):
        h, b, m, b8 = hf1(y, P.argmax(1))
        m18 = f1_score(y, P.argmax(1), average="macro")
        acc = accuracy_score(y, P.argmax(1))
        rows.append(dict(model=tag, h_f1=round(float(h), 4), binary_f1=round(float(b), 4),
                         macro_f1_9class=round(float(m), 4),
                         macro_f1_18class=round(float(m18), 4),
                         bfrb8_macro_f1=round(float(b8), 4),
                         accuracy=round(float(acc), 4)))
        print(f"{tag:38s} H-F1={h:.4f}  bin={b:.4f}  macro9={m:.4f}  "
              f"macro18={m18:.4f}  bfrb8={b8:.4f}  acc={acc:.4f}")
        return h

    print("=== single models (full sensors) ===")
    rep("CNN #1 public recipe (120ep, s42)", P1)
    rep("CNN #2 +hier-loss (180ep, s43)", P2)
    rep("LightGBM baseline (268 agg. features)", P3)

    print("\n=== equal-weight references (untuned) ===")
    rep("mean(CNN#1, CNN#2)", (P1 + P2) / 2)
    rep("mean(CNN#1, CNN#2, GBT)/3", (P1 + P2 + P3) / 3)

    # ---- weight search ------------------------------------------------------
    best = (-1.0, None)
    for w in itertools.product(np.arange(0.0, 1.01, 0.05), repeat=3):
        if abs(sum(w) - 1.0) > 1e-6:
            continue
        P = w[0] * P1 + w[1] * P2 + w[2] * P3
        h, *_ = hf1(y, P.argmax(1))
        if h > best[0]:
            best = (h, w)
    hw, w = best
    print(f"\n3-way weight search: w(CNN1,CNN2,GBT)={tuple(round(float(x),2) for x in w)} "
          f"-> H-F1={hw:.4f}")
    Ptuned = w[0] * P1 + w[1] * P2 + w[2] * P3
    rep(f"3-way tuned blend {tuple(round(float(x),2) for x in w)}", Ptuned)

    # ---- per-fold spread ----------------------------------------------------
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    strat = np.array([1 if classes[i] in TARGET_GESTURES else 0 for i in y])
    for tag, P in [("CNN#2 alone", P2), ("3-way tuned blend", Ptuned)]:
        fh = [round(float(hf1(y[va], P[va].argmax(1))[0]), 4)
              for _, va in sgkf.split(np.arange(len(y)), strat, groups=groups)]
        print(f"  per-fold H-F1 {tag:20s}: {fh}  mean={np.mean(fh):.4f} "
              f"+/- {np.std(fh):.4f}")

    # ---- per-class table ----------------------------------------------------
    per = f1_score(y, Ptuned.argmax(1), average=None)
    tmask = np.array([c in TARGET_GESTURES for c in classes])
    print(f"\nBFRB 8-class macro F1 (blend) = {per[tmask].mean():.4f}   "
          f"NonTarget 10-class = {per[~tmask].mean():.4f}")
    pc = pd.DataFrame({"gesture": classes, "type": np.where(tmask, "BFRB", "non-target"),
                       "f1": per.round(4)}).sort_values(["type", "f1"],
                                                        ascending=[True, False])
    pc.to_csv(OUT / "ensemble_per_class_f1.csv", index=False)
    print(pc.to_string(index=False))

    json.dump(dict(rows=rows, tuned_weights=[float(x) for x in w],
                   tuned_h_f1=round(float(hw), 4)),
              open(OUT / "ensemble_metrics.json", "w"), indent=2)
    pd.DataFrame(rows).to_csv(OUT / "ensemble_comparison.csv", index=False)
    np.save(OUT / "ensemble_oof_full.npy", Ptuned)
    print("\nsaved -> outputs/stage2c/ensemble_*.csv|json, ensemble_oof_full.npy")


if __name__ == "__main__":
    main()
