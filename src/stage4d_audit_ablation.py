# -*- coding: utf-8 -*-
"""
Stage 4d - credibility audit, part 4: ABLATION COMPLETENESS & ROBUSTNESS.

  A1  leave-one-member-out under the final decoder (is every member earning
      its weight, or is the blend just noise?).
  A2  min_seq guard sensitivity (36 is hard-coded; is it inert or load-bearing?).
  A3  fold-split seed sensitivity -- note the decoder is per-subject and
      GroupKFold keeps groups whole, so we verify that claim empirically.
  A4  single-member + quota, to show the decoder is not carried by one model.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import StratifiedGroupKFold

import stage2f_champion as FC
import stage2g_final_ensemble as SG

OUT = FC.OUT
E_OUT = FC.OUT.parent / "stage2e"
A_OUT = FC.OUT.parent / "stage3a"

FINAL_W = {"cnn_hier": 0.55, "m43": 0.20, "gbt_s": 0.15,
           "m44": 0.10, "tf42": 0.10, "m42": 0.05}


def load():
    src = {"cnn_hier": OUT / "cnn_hier_oof_full.npy",
           "m42": OUT / "m42_oof_full.npy", "m43": OUT / "m43_oof_full.npy",
           "m44": OUT / "m44_oof_full.npy", "tf42": OUT / "tf42_oof_full.npy",
           "gbt_s": E_OUT / "gbt_slevel_oof.npy"}
    P = {k: np.load(f) for k, f in src.items() if f.exists()}
    classes = json.load(open(OUT / "tf42_classes.json"))
    y = np.load(OUT / "tf42_y.npy")
    groups = np.load(OUT / "tf42_groups.npy", allow_pickle=True).astype(str)
    return P, classes, y, groups


def blend(P, ws):
    tot = sum(ws.values())
    out = np.zeros_like(next(iter(P.values())))
    for k, w in ws.items():
        if w:
            out += w * P[k]
    return out / tot


def make_solve(base_q, min_seq):
    def solve(Prob, groups, folds):
        K = Prob.shape[1]
        L = np.log(np.clip(Prob, 1e-7, 1.0))
        pred = Prob.argmax(1).copy()
        n = len(groups)
        for _, va in folds:
            for s in np.unique(groups[va]):
                idx = np.where((groups == s) & np.isin(np.arange(n), va))[0]
                N = len(idx)
                if N < min_seq:
                    continue
                s_ = float(base_q.sum())
                ex = base_q * N / s_
                q = np.floor(ex).astype(np.int64)
                rem = N - int(q.sum())
                if rem > 0:
                    for i in np.argsort(-(ex - q))[:rem]:
                        q[i] += 1
                if int(q.sum()) != N:
                    q[0] += N - int(q.sum())
                cols = np.repeat(np.arange(K), q)
                if len(cols) != N:
                    continue
                C = -L[np.ix_(idx, np.arange(K))]
                M = np.zeros((N, N))
                M[:, :] = C[:, cols]
                r, c = linear_sum_assignment(M)
                lab = np.empty(N, dtype=np.int64)
                lab[r] = cols[c]
                pred[idx] = lab
        return pred
    return solve


def main():
    P, classes, y, groups = load()
    K = len(classes)
    hf1 = SG.make_fast_hf1(classes)
    strat = np.array([1 if classes[i] in FC.TARGET_GESTURES else 0 for i in y])
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(sgkf.split(np.arange(len(y)), strat, groups=groups))

    cnt = (pd.DataFrame({"g": groups, "c": y}).groupby(["g", "c"], observed=True)
           .size().rename("n").reset_index())
    mean = cnt.groupby("c", observed=True)["n"].mean()
    base_q = np.array([8 if float(mean.get(i, 0.0)) > 7 else
                       (6 if float(mean.get(i, 0.0)) > 3 else 2)
                       for i in range(K)], dtype=np.int64)
    solve = make_solve(base_q, 36)
    res = {}

    full = solve(blend(P, FINAL_W), groups, folds)
    hf = hf1(y, full)[0]
    print(f"reference (all members, quota) H-F1 = {hf:.6f}")

    # ---------------- A1 leave-one-member-out ---------------------------
    print("\n=== A1 leave-one-member-out (quota decoder) ===")
    loo = {}
    for k in FINAL_W:
        w = {a: b for a, b in FINAL_W.items() if a != k}
        p = solve(blend(P, w), groups, folds)
        v = hf1(y, p)[0]
        loo[k] = round(float(v), 4)
        print(f"  drop {k:10s} -> {v:.4f}  ({v-hf:+.4f})")
    res["A1_loo"] = loo

    # ---------------- A4 single member ----------------------------------
    print("\n=== A4 single member + quota ===")
    solo = {}
    for k in P:
        p = solve(P[k], groups, folds)
        v = hf1(y, p)[0]
        solo[k] = round(float(v), 4)
        print(f"  {k:10s} alone -> {v:.4f}")
    res["A4_solo"] = solo

    # ---------------- A2 min_seq sensitivity ----------------------------
    print("\n=== A2 min_seq guard sensitivity ===")
    ms = {}
    for m in [0, 18, 36, 60, 90, 200]:
        sv = make_solve(base_q, m)
        p = sv(blend(P, FINAL_W), groups, folds)
        v = hf1(y, p)[0]
        ms[m] = round(float(v), 4)
        print(f"  min_seq={m:4d} -> {v:.6f}")
    print("  (if flat, the guard never fires and is not a tuned parameter)")
    res["A2_min_seq"] = ms

    # ---------------- A3 fold-seed sensitivity --------------------------
    print("\n=== A3 fold-split seed sensitivity ===")
    seeds = {}
    for sd in [0, 1, 7, 42, 2024]:
        f2 = list(StratifiedGroupKFold(n_splits=5, shuffle=True,
                                       random_state=sd).split(
            np.arange(len(y)), strat, groups=groups))
        p = solve(blend(P, FINAL_W), groups, f2)
        v = hf1(y, p)[0]
        seeds[sd] = round(float(v), 6)
        print(f"  seed={sd:5d} -> {v:.6f}")
    uniq = len(set(seeds.values()))
    print(f"  distinct values = {uniq} "
          f"({'decoder is split-invariant (expected: groups kept whole)' if uniq == 1 else 'SPLIT-DEPENDENT'})")
    res["A3_seed"] = dict(values=seeds, distinct=int(uniq))

    json.dump(res, open(A_OUT / "audit_ablation.json", "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    print(f"\n[written] {A_OUT / 'audit_ablation.json'}")


if __name__ == "__main__":
    sys.exit(main())
