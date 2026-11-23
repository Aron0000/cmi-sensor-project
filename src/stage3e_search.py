# -*- coding: utf-8 -*-
"""
Stage 3e - fine weight search under structural decoding + cap re-sweep.

stage3d showed two things that contradict the pre-structural findings:
  * the Transformer member HELPS now (0.9008-0.9010) although it HURT before
    structural decoding (-0.0008)
  * the GBT member HURTS now (0.50/0.50 blend drops to 0.8827) although it was
    the third-heaviest member before
Reason: the transportation problem consumes calibrated *relative* log-prob
differences; gbt_s's very sharp probabilities (binary F1 0.9989 at much lower
accuracy) distort them, while a decorrelated member adds genuine new evidence.

So the weights must be re-optimised jointly with the structural decoder. This
runs coordinate ascent (in place, cheap) then verifies the winner nestedly.

Run:  ./.venv/Scripts/python.exe stage3e_search.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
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
    if tot <= 0:
        return None
    out = np.zeros_like(next(iter(P.values())))
    for k, w in ws.items():
        out += w * P[k]
    return out / tot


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


_struct_cache = {}


def structural(Prob, y, groups, folds, cap, min_seq=18, rows_idx=None,
               cache=True):
    key = (Prob.tobytes(), cap, None if rows_idx is None else rows_idx.sum())
    if cache and key in _struct_cache:
        return _struct_cache[key]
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
    if cache:
        _struct_cache[key] = pred
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=str,
                    default="cnn_hier:0.55,m43:0.2,m44:0.1,gbt_s:0.15")
    ap.add_argument("--step", type=float, default=0.05)
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()

    P, classes, y, groups = load()
    K = len(classes)
    hf1 = SG.make_fast_hf1(classes)
    strat = np.array([1 if classes[i] in TARGET_GESTURES else 0 for i in y])
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(sgkf.split(np.arange(len(y)), strat, groups=groups))

    ws = {}
    for part in a.start.split(","):
        if not part.strip():
            continue
        k, v = part.split(":")
        if k in P:
            ws[k] = float(v)
    for k in P:
        ws.setdefault(k, 0.0)
    members = list(P.keys())

    def score(w, cap=8):
        Pr = blend(P, w)
        if Pr is None:
            return -1
        return hf1(y, structural(Pr, y, groups, folds, cap))[0]

    best = score(ws)
    print(f"[start] {ws} -> {best:.4f}")
    for r in range(a.rounds):
        improved = False
        for k in members:
            cur = ws[k]
            for d in (+a.step, -a.step):
                trial = dict(ws)
                trial[k] = max(0.0, cur + d)
                if sum(trial.values()) <= 0:
                    continue
                v = score(trial)
                if v > best + 1e-9:
                    best, ws = v, trial
                    improved = True
                    print(f"  r{r} {k} {cur:.2f}->{trial[k]:.2f}  {v:.4f}")
        if not improved:
            break
    print(f"\n[weights after search] {[f'{k}:{v:.2f}' for k, v in ws.items() if v > 0]}"
          f" -> {best:.4f}")

    # ---- cap re-sweep on the new weights ------------------------------
    print("\n=== cap re-sweep on the tuned weights ===")
    Pr = blend(P, ws)
    cap_scores = {}
    for cap in [6, 7, 8, 9, 10, 12]:
        v = hf1(y, structural(Pr, y, groups, folds, cap))[0]
        cap_scores[cap] = round(float(v), 4)
        print(f"  cap={cap:2d} -> {v:.4f}")
    best_cap = max(cap_scores, key=cap_scores.get)
    print(f"  best cap={best_cap}")

    # ---- nested verification of the whole pipeline --------------------
    print("\n=== nested verification (weights + cap chosen per fold on the "
          "other 4 folds) ===")
    grid_ws = [dict(zip(["cnn_hier", "m43", "m44", "gbt_s", "tf42"],
                        [0.55, 0.2, 0.1, 0.15, 0.0])),
               dict(zip(["cnn_hier", "m43", "m44", "gbt_s", "tf42"],
                        [0.45, 0.2, 0.15, 0.2, 0.0]))]
    grid_ws = [w for w in grid_ws if all(k in P for k in w)]
    grid_ws.append(ws)
    caps = [7, 8, 9]
    pred = np.zeros(len(y), dtype=np.int64)
    picks = []
    for f, (tr, va) in enumerate(folds):
        best_v, best_cfg = -1, None
        for w in grid_ws:
            Prx = blend(P, w)
            for c in caps:
                pr = structural(Prx, y, groups, folds, c, rows_idx=tr)
                v = hf1(y[tr], pr[tr])[0]
                if v > best_v:
                    best_v, best_cfg = v, (w, c)
        Prx = blend(P, best_cfg[0])
        pr = structural(Prx, y, groups, folds, best_cfg[1], rows_idx=va)
        pred[va] = pr[va]
        picks.append(dict(fold=f, cap=best_cfg[1],
                          weights={k: round(x, 2) for k, x in
                                   best_cfg[0].items() if x > 0}))
        print(f"  fold {f}: cap={best_cfg[1]} -> H-F1="
              f"{hf1(y[va], pr[va])[0]:.4f}")
    h, b, m, m8 = hf1(y, pred)
    fs = [hf1(y[va], pred[va])[0] for _, va in folds]
    from sklearn.metrics import accuracy_score, f1_score
    acc = accuracy_score(y, pred)
    m18 = f1_score(y, pred, average="macro")
    print(f"\n[NESTED FINAL] H-F1={h:.4f}  bin={b:.4f}  macro9={m:.4f}  "
          f"bfrb8={m8:.4f}  macro18={m18:.4f}  acc={acc:.4f}")
    print(f"  folds={[round(v, 4) for v in fs]}  "
          f"mean={np.mean(fs):.4f} std={np.std(fs):.4f}")
    print(f"  champion 0.886193 -> {CHAMPION - h:+.4f}")

    json.dump(dict(tuned_weights={k: v for k, v in ws.items() if v > 0},
                   tuned_in_place=round(float(best), 4),
                   cap_sweep=cap_scores, best_cap=best_cap,
                   nested_final=dict(
                       h_f1=round(float(h), 4), binary_f1=round(float(b), 4),
                       macro9=round(float(m), 4), bfrb8=round(float(m8), 4),
                       macro18=round(float(m18), 4), acc=round(float(acc), 4),
                       per_fold=[round(float(v), 4) for v in fs],
                       fold_std=round(float(np.std(fs)), 4),
                       vs_champion=round(float(h - CHAMPION), 4)),
                   picks=picks),
              open(EXP_OUT / "stage3e_search.json", "w"), indent=2)
    np.save(EXP_OUT / "stage3e_nested_pred.npy", pred)
    print(f"[written] {EXP_OUT / 'stage3e_search.json'}")


if __name__ == "__main__":
    sys.exit(main())
