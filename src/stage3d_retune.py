# -*- coding: utf-8 -*-
"""
Stage 3d - re-search the ensemble weights UNDER structural decoding, and try to
squeeze further variants on top of the cap=8 result.

Context: stage3c established the honest result
    base blend argmax                       H-F1 = 0.8746
    + per-subject gesture cap 8             H-F1 = 0.8961   (nested-stable)

Structural decoding changes the effective decision rule, so the weights that
were optimal for plain argmax are not necessarily optimal now. Everything here
keeps the same 5-fold split and the same H-F1 definition.

Protocol note: a full nested weight re-search would need one structural decode
per candidate per fold, which is slow (each decode ~10 s). Instead:
  step 1  curate ~12 candidate blends and score them in place
  step 2  take the top candidates and verify them NESTEDLY (weights chosen on
          the other four folds, applied to the held-out fold)
Only a candidate that survives step 2 is adopted.

Run:  ./.venv/Scripts/python.exe stage3d_retune.py
"""
import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

import stage2f_champion as FC
import stage2g_final_ensemble as SG

OUT = FC.OUT
E_OUT = FC.OUT.parent / "stage2e"
EXP_OUT = FC.OUT.parent / "stage3a"
TARGET_GESTURES = FC.TARGET_GESTURES
CHAMPION = 0.886193


def load():
    src = {
        "cnn_hier": OUT / "cnn_hier_oof_full.npy",
        "cnn_public": OUT / "public_cnn_oof_full.npy",
        "m42": OUT / "m42_oof_full.npy",
        "m43": OUT / "m43_oof_full.npy",
        "m44": OUT / "m44_oof_full.npy",
        "tf42": OUT / "tf42_oof_full.npy",
        "gbt_s": E_OUT / "gbt_slevel_oof.npy",
    }
    P = {k: np.load(f) for k, f in src.items() if f.exists()}
    classes = json.load(open(OUT / "tf42_classes.json"))
    y = np.load(OUT / "tf42_y.npy")
    groups = np.load(OUT / "tf42_groups.npy", allow_pickle=True).astype(str)
    return P, classes, y, groups


def blend(P, ws):
    tot = sum(ws.values())
    out = np.zeros_like(next(iter(P.values())))
    for k, w in ws.items():
        out += w * P[k]
    return out / max(tot, 1e-9)


def assign_rows(C, caps):
    n, K = C.shape
    cols = np.repeat(np.arange(K), caps)
    m = len(cols)
    M = np.zeros((max(n, m), m))
    M[:n, :] = C[:, cols]
    r, c = linear_sum_assignment(M)
    lab = np.empty(n, dtype=np.int64)
    for i, j in zip(r, c):
        if i < n:
            lab[i] = cols[j]
    return lab


def structural(Prob, y, groups, folds, cap=8, min_seq=18, rows_idx=None):
    K = Prob.shape[1]
    L = np.log(np.clip(Prob, 1e-7, 1.0))
    pred = Prob.argmax(1).copy()
    for _, va in folds:
        todo = va if rows_idx is None else np.intersect1d(va, rows_idx)
        for s in np.unique(groups[todo]):
            idx = np.where((groups == s) & np.isin(np.arange(len(y)), todo))[0]
            if len(idx) < min_seq:
                continue
            pred[idx] = assign_rows(-L[np.ix_(idx, np.arange(K))],
                                    np.full(K, cap, dtype=np.int64))
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-top", type=int, default=3)
    a = ap.parse_args()

    P, classes, y, groups = load()
    K = len(classes)
    hf1 = SG.make_fast_hf1(classes)
    strat = np.array([1 if classes[i] in TARGET_GESTURES else 0 for i in y])
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(sgkf.split(np.arange(len(y)), strat, groups=groups))

    CANDS = {
        "W0 current (0.4/0.2/0.1/0.3)":
            {"cnn_hier": 0.4, "m43": 0.2, "m44": 0.1, "gbt_s": 0.3},
        "W1 + tf42 0.1":
            {"cnn_hier": 0.4, "m43": 0.2, "m44": 0.1, "gbt_s": 0.2,
             "tf42": 0.1},
        "W2 + tf42 0.2":
            {"cnn_hier": 0.35, "m43": 0.2, "m44": 0.1, "gbt_s": 0.15,
             "tf42": 0.2},
        "W3 add m42 (all 3 seeds)":
            {"cnn_hier": 0.3, "m42": 0.15, "m43": 0.15, "m44": 0.1,
             "gbt_s": 0.3},
        "W4 all 7 members equal":
            {k: 1.0 for k in P},
        "W5 CNN seeds equal + gbt 0.25":
            {"cnn_hier": 0.25, "m42": 0.15, "m43": 0.15, "m44": 0.15,
             "gbt_s": 0.25, "cnn_public": 0.05},
        "W6 no gbt_s":
            {"cnn_hier": 0.5, "m42": 0.15, "m43": 0.2, "m44": 0.15},
        "W7 heavier cnn_hier":
            {"cnn_hier": 0.55, "m43": 0.2, "m44": 0.1, "gbt_s": 0.15},
        "W8 lighter gbt":
            {"cnn_hier": 0.45, "m43": 0.2, "m44": 0.15, "gbt_s": 0.2},
        "W9 include public_cnn":
            {"cnn_hier": 0.35, "cnn_public": 0.1, "m43": 0.2, "m44": 0.05,
             "gbt_s": 0.3},
        "W10 cnn_hier only":
            {"cnn_hier": 1.0},
        "W11 50/50 hier+gbt":
            {"cnn_hier": 0.5, "gbt_s": 0.5},
    }
    CANDS = {k: {m: v for m, v in w.items() if m in P}
             for k, w in CANDS.items()}

    print("=== step 1: curated blends scored IN PLACE under cap=8 ===")
    scores = []
    for name, ws in CANDS.items():
        Prob = blend(P, ws)
        pred = structural(Prob, y, groups, folds, 8)
        h, b, m, m8 = hf1(y, pred)
        plain = hf1(y, Prob.argmax(1))[0]
        print(f"  {name:32s} structural={h:.4f}  (plain argmax {plain:.4f})  "
              f"macro9={m:.4f} bfrb8={m8:.4f}")
        scores.append((h, name, ws))
    scores.sort(reverse=True, key=lambda t: t[0])

    base_name = "W0 current (0.4/0.2/0.1/0.3)"
    base_h = [s[0] for s in scores if s[1] == base_name][0]
    print(f"\nreference {base_name}: {base_h:.4f}")

    print(f"\n=== step 2: NESTED verification of top {a.verify_top} ===")
    top = scores[:a.verify_top]
    results = []
    for _, name, ws in top:
        # nested: for each fold, pick the best member-set among `top` using the
        # other folds, then apply to the held-out fold
        sel_pred = np.zeros(len(y), dtype=np.int64)
        chosen = []
        for f, (tr, va) in enumerate(folds):
            best_v, best_w = -1, None
            for _, n2, w2 in top:
                Pr = blend(P, w2)
                pr = structural(Pr, y, groups, folds, 8, rows_idx=tr)
                v = hf1(y[tr], pr[tr])[0]
                if v > best_v:
                    best_v, best_w = v, (n2, w2)
            Pr = blend(P, best_w[1])
            pr = structural(Pr, y, groups, folds, 8, rows_idx=va)
            sel_pred[va] = pr[va]
            chosen.append(f"fold{f}:{best_w[0].split()[0]}")
        hn, bn, mn, m8n = hf1(y, sel_pred)
        fs = [hf1(y[va], sel_pred[va])[0] for _, va in folds]
        print(f"  {name:32s} nested H-F1={hn:.4f}  folds="
              f"{[round(v, 4) for v in fs]}")
        results.append((hn, name, ws, chosen))

    best = max(results, key=lambda t: t[0])
    print(f"\n[BEST nested] {best[1]} -> {best[0]:.4f}  "
          f"(champion gap {CHAMPION - best[0]:+.4f})")
    json.dump(dict(top_in_place=[(n, round(float(h), 4)) for h, n, _ in scores],
                   nested=[dict(name=n, h_f1=round(float(h), 4), chosen=c)
                           for h, n, _, c in results],
                   best=dict(name=best[1],
                             weights=best[2], h_f1=round(float(best[0]), 4))),
              open(EXP_OUT / "stage3d_retune.json", "w"), indent=2)
    print(f"[written] {EXP_OUT / 'stage3d_retune.json'}")


if __name__ == "__main__":
    sys.exit(main())
