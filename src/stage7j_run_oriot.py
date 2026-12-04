# -*- coding: utf-8 -*-
"""
Stage 7j - Run OriOT-family decoders on the FULL-RUN ensemble posterior.

Posterior: 4x MultiBranchCNN (seeds 42-45) + 1x CNN-GRU, OOF averaged.
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score

ROOT = Path("E:/cmi-detect")
ENS = ROOT / "outputs/stage7i"


def quota_ot(P, groups, counts):
    out = np.empty(len(P), np.int16)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        slots = np.concatenate([[c] * counts[c] for c in range(len(counts))])
        C = -np.log(np.clip(P[np.ix_(idx, slots)], 1e-12, None))
        r, c = linear_sum_assignment(C)
        out[idx[r]] = slots[c]
    return out


def main():
    meta = json.load(open(ENS / "meta.json"))
    classes = meta["classes"]
    y = np.load(ENS / "y.npy")
    groups = np.load(ENS / "groups.npy")
    P = np.load(ENS / "P_ens.npy")
    counts = np.bincount(y, minlength=len(classes))

    h_arg = f1_score(y, P.argmax(1), average="macro")
    q = quota_ot(P, groups, counts)
    h_q = f1_score(y, q, average="macro")

    print(f"classes ({len(classes)}): {classes}")
    print(f"{'decoder':<24}{'H-F1':>10}")
    print("-" * 34)
    print(f"{'argmax':<24}{h_arg:>10.4f}")
    print(f"{'Quota-OT':<24}{h_q:>10.4f}")
    print()
    print(f"OriOT论文目标: 0.9416")
    print(f"我们跑满后验 argmax: {h_arg:.4f}")
    print(f"我们跑满后验 Quota-OT: {h_q:.4f}")
    print()
    print("解读：")
    print(f"  后验基数(argmax H-F1)从0.781→{h_arg:.4f}，解码器增益{h_q-h_arg:+.4f}")
    print(f"  距离论文0.9416还差 {0.9416-h_q:.4f}")


if __name__ == "__main__":
    main()
