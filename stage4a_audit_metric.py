# -*- coding: utf-8 -*-
"""
Stage 4a - credibility audit, part 1: METRIC DEFINITION & IMPLEMENTATION.

Goal: verify the reported H-F1 = 0.9079 by a code path that shares NOTHING with
`stage2g_final_ensemble.make_fast_hf1`.  We rebuild the official Kaggle metric
from scratch with sklearn primitives only, and cross-check three ways:

  path A : sklearn f1_score(average='binary') on Target-vs-NonTarget
         + sklearn f1_score(average='macro') on the 9-class collapsed problem
  path B : hand-written confusion-count arithmetic (no sklearn)
  path C : the project's own make_fast_hf1 (what every experiment used)

If A == B == C the implementation is correct.  Any mismatch is a hard bug.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path("E:/cmi-detect")
S1 = ROOT / "outputs/stage1"
S2C = ROOT / "outputs/stage2c"
S3A = ROOT / "outputs/stage3a"

sys.path.insert(0, str(ROOT))
from stage2g_final_ensemble import make_fast_hf1  # noqa: E402

TARGET_GESTURES = [
    "Above ear - pull hair", "Cheek - pinch skin", "Eyebrow - pull hair",
    "Eyelash - pull hair", "Forehead - pull hairline", "Forehead - scratch",
    "Neck - pinch skin", "Neck - scratch",
]


def official_hf1_sklearn(yt_name, yp_name):
    """Path A: pure sklearn, string labels, zero shared code."""
    f_bin = f1_score((yt_name == "TARGET_BIN").astype(int) if False else
                     np.isin(yt_name, TARGET_GESTURES).astype(int),
                     np.isin(yp_name, TARGET_GESTURES).astype(int),
                     average="binary", pos_label=1, zero_division=0)
    # collapse non-targets into one label
    yt9 = np.where(np.isin(yt_name, TARGET_GESTURES), yt_name, "non_target")
    yp9 = np.where(np.isin(yp_name, TARGET_GESTURES), yp_name, "non_target")
    labs = sorted(TARGET_GESTURES) + ["non_target"]
    f_mac9 = f1_score(yt9, yp9, labels=labs, average="macro", zero_division=0)
    return 0.5 * f_bin + 0.5 * f_mac9, f_bin, f_mac9


def official_hf1_manual(yt_idx, yp_idx, classes):
    """Path B: hand-counted TP/FP/FN, no library at all."""
    K = len(classes)
    T = set(classes.index(g) for g in TARGET_GESTURES)
    tp = fp = fn = 0
    for a, b in zip(yt_idx, yp_idx):
        ta, pa = a in T, b in T
        if ta and pa:
            tp += 1
        elif (not ta) and pa:
            fp += 1
        elif ta and (not pa):
            fn += 1
    f_bin = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    # 9 collapsed classes: 0..7 = the 8 BFRB (by sorted TARGET_GESTURES order), 8 = non_target
    order = sorted(TARGET_GESTURES)
    col = {}
    for pos, g in enumerate(order):
        col[classes.index(g)] = pos
    f1s = []
    for c in range(9):
        a = b = d = 0
        for t, p in zip(yt_idx, yp_idx):
            ct = col.get(t, 8)
            cp = col.get(p, 8)
            if ct == c and cp == c:
                a += 1
            elif ct != c and cp == c:
                b += 1
            elif ct == c and cp != c:
                d += 1
        f1s.append(2 * a / (2 * a + b + d) if (2 * a + b + d) else 0.0)
    f_mac9 = float(np.mean(f1s))
    return 0.5 * f_bin + 0.5 * f_mac9, f_bin, f_mac9, float(np.mean(f1s[:8]))


def main():
    classes = json.load(open(S2C / "public_cnn_classes.json", encoding="utf-8"))
    y = np.load(S2C / "public_cnn_y.npy")
    print(f"classes={len(classes)}  n={len(y)}")
    print("classes:", classes)

    report = {}
    for tag, fn in [("stage3g_final_pred", S3A / "stage3g_final_pred.npy"),
                    ("stage3f_exact_pred", S3A / "stage3f_exact_pred.npy"),
                    ("stage3j_pred", S3A / "stage3j_pred.npy"),
                    ("stage3e_nested_pred", S3A / "stage3e_nested_pred.npy"),
                    ("structural_cap8_pred", S3A / "structural_cap8_pred.npy")]:
        if not fn.exists():
            continue
        yp = np.load(fn)
        assert len(yp) == len(y), f"{tag}: {len(yp)} != {len(y)}"
        yp = np.asarray(yp).astype(int)

        yt_name = np.array([classes[i] for i in y], dtype=object)
        yp_name = np.array([classes[i] for i in yp], dtype=object)

        hA, bA, mA = official_hf1_sklearn(yt_name, yp_name)
        hB, bB, mB, bfrbB = official_hf1_manual(y, yp, classes)
        hf1 = make_fast_hf1(classes)
        hC, bC, mC, bfrbC = hf1(y, yp)

        acc = float((y == yp).mean())
        mac18 = f1_score(y, yp, labels=list(range(len(classes))),
                         average="macro", zero_division=0)

        report[tag] = dict(A_sk=round(float(hA), 6), B_manual=round(float(hB), 6),
                           C_project=round(float(hC), 6),
                           bin=round(float(hA), 6), macro9=round(float(mA), 6),
                           bfrb8=round(float(bfrbB), 6), macro18=round(float(mac18), 6),
                           acc=round(acc, 6),
                           agree_ABC=bool(abs(hA - hB) < 1e-9 and abs(hA - hC) < 1e-9))
        print(f"\n[{tag}]")
        print(f"  A sklearn H-F1 = {hA:.6f}   bin={bA:.6f}  macro9={mA:.6f}")
        print(f"  B manual  H-F1 = {hB:.6f}   bin={bB:.6f}  macro9={mB:.6f}  bfrb8={bfrbB:.6f}")
        print(f"  C project H-F1 = {hC:.6f}   bin={bC:.6f}  macro9={mC:.6f}  bfrb8={bfrbC:.6f}")
        print(f"  macro18={mac18:.6f}  acc={acc:.6f}")
        print(f"  A==B==C ? {report[tag]['agree_ABC']}")

    json.dump(report, open(S3A / "audit_metric.json", "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    print("\nwrote audit_metric.json")


if __name__ == "__main__":
    main()
