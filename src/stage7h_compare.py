# -*- coding: utf-8 -*-
"""
Stage 7h - Compare: on the END-TO-END trained posterior, run OriOT decoding.

Core comparison for the novelty claim:
  * Post-processing (OriOT paper): train with plain CE, decode with Hungarian
  * End-to-end (ours): train with CE + differentiable group OT loss,
    then decode with Hungarian at eval

If E2E posterior + OriOT > plain posterior + OriOT, the differentiable
training objective helped (the model learned to be assignment-friendly).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score

ROOT = Path("E:/cmi-detect")
E2E = ROOT / "outputs/stage7g"
CHAMP = ROOT / "outputs/stage7c"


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
    meta = json.load(open(E2E / "meta.json"))
    classes = meta["classes"]
    y = np.load(E2E / "y.npy")
    groups = np.load(E2E / "groups.npy")
    P_e2e = np.load(E2E / "P_e2e.npy")

    # gesture counts from ground truth (supervised, same as OriOT eval)
    counts = np.bincount(y, minlength=len(classes))

    # load champion posterior for comparison
    P_ch = np.load(CHAMP / "P_ens.npy")
    y_ch = np.load(CHAMP / "y.npy")
    g_ch = np.load(CHAMP / "groups.npy")

    print(f"{'decoder':<28}{'E2E后验':>10}{'冠军后验':>10}")
    print("-" * 50)

    def hf1(P, lab):
        return f1_score(lab, P.argmax(1), average="macro")

    # argmax
    print(f"{'argmax':<28}{hf1(P_e2e, y):>10.4f}{hf1(P_ch, y_ch):>10.4f}")

    # Quota-OT (gesture exact)
    pe = quota_ot(P_e2e, groups, counts)
    counts_ch = np.bincount(y_ch, minlength=P_ch.shape[1])
    pc = quota_ot(P_ch, g_ch, counts_ch)
    print(f"{'Quota-OT':<28}{f1_score(y, pe, average='macro'):>10.4f}"
          f"{f1_score(y_ch, pc, average='macro'):>10.4f}")

    print()
    print("解读：")
    print(f"  E2E后验 argmax H-F1 = {hf1(P_e2e, y):.4f}")
    print(f"  E2E后验 + Quota-OT = {f1_score(y, pe, average='macro'):.4f}")
    print(f"  冠军后验 argmax     = {hf1(P_ch, y_ch):.4f}")
    print(f"  冠军后验 + Quota-OT = {f1_score(y_ch, pc, average='macro'):.4f}")


if __name__ == "__main__":
    main()
