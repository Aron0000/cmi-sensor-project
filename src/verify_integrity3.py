# -*- coding: utf-8 -*-
"""Third audit: per-class baseline identity, count-L1, negative-result ledger."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path("E:/cmi-detect")
S2C = ROOT / "outputs/stage2c"
S2E = ROOT / "outputs/stage2e"
S2G = ROOT / "outputs/stage2g"
S3A = ROOT / "outputs/stage3a"

TARGET = ["Above ear - pull hair", "Cheek - pinch skin", "Eyebrow - pull hair",
          "Eyelash - pull hair", "Forehead - pull hairline", "Forehead - scratch",
          "Neck - pinch skin", "Neck - scratch"]


def main():
    classes = json.load(open(S2C / "tf42_classes.json"))
    y = np.load(S2C / "tf42_y.npy")
    groups = np.load(S2C / "tf42_groups.npy", allow_pickle=True).astype(str)
    K = len(classes)

    W = {"cnn_hier": 0.55, "m43": 0.20, "gbt_s": 0.15,
         "m44": 0.10, "tf42": 0.10, "m42": 0.05}
    tot = sum(W.values())
    P = sum((W[k] / tot) * np.load(S2C / f) for k, f in [
        ("cnn_hier", "cnn_hier_oof_full.npy"), ("m42", "m42_oof_full.npy"),
        ("m43", "m43_oof_full.npy"), ("m44", "m44_oof_full.npy"),
        ("tf42", "tf42_oof_full.npy")])
    P = P + (W["gbt_s"] / tot) * np.load(S2E / "gbt_slevel_oof.npy")

    frozen = np.load(S2G / "ensemble_best_oof.npy").argmax(1)   # 0.8746 baseline
    argmax_rt = P.argmax(1)                                     # 0.8720 argmax
    quota = np.load(S3A / "stage3g_final_pred.npy")             # 0.9079

    print("=== per-class F1: frozen baseline(0.8746) / argmax(0.8720) / Quota-OT ===")
    print(f"{'class':44s} {'frozen':>8s} {'argmax':>8s} {'quota':>8s} {'paper':>8s}")
    paper_base = json.load(open(ROOT / "paper" / "tables" / "paper_numbers.json"))
    pc = paper_base.get("per_class_base", {})
    for i, c in enumerate(classes):
        f_frozen = f1_score((y == i).astype(int), (frozen == i).astype(int), zero_division=0)
        f_arg = f1_score((y == i).astype(int), (argmax_rt == i).astype(int), zero_division=0)
        f_q = f1_score((y == i).astype(int), (quota == i).astype(int), zero_division=0)
        print(f"{c:44s} {f_frozen:8.4f} {f_arg:8.4f} {f_q:8.4f}")

    # ---- count misallocation L1 -------------------------------------------
    print("\n=== per-subject count misallocation L1 vs true counts ===")
    for tag, pred in [("argmax(0.8720)", argmax_rt), ("frozen(0.8746)", frozen),
                      ("Quota-OT", quota)]:
        l1 = []
        for s in np.unique(groups):
            m = groups == s
            tv = np.bincount(y[m], minlength=K)
            pv = np.bincount(pred[m], minlength=K)
            l1.append(float(np.abs(tv - pv).sum()))
        print(f"  {tag:16s} mean L1 = {np.mean(l1):.4f}   (paper: argmax 25.29, Q-OT 0.41)")


if __name__ == "__main__":
    main()
