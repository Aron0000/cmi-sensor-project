# -*- coding: utf-8 -*-
"""
Stage 3h - metric-aligned assignment cost.

With the EXACT quota from stage3f, every class gets a predicted count equal to
its true count c_g. Then for each class

    precision_g = recall_g = TP_g / c_g         ->  F1_g = TP_g / c_g

and for the collapsed binary task the same argument over the 64 BFRB rows gives

    F_binary = TP_bin / 64

Substituting into the official metric

    H-F1 = 0.5 * F_binary + 0.5 * (1/9) * ( sum_{g in BFRB} TP_g/c_g
                                            + sum_{g in NT}   TP_g/c_g )

and noting TP_bin = sum_{g in BFRB} TP_g, the metric is EXACTLY LINEAR in the
per-class true-positive counts:

    H-F1 = sum_g  w_g * TP_g
    w_g = 0.5/64 + 0.5/(9*c_g)          for the 8 BFRB gestures (c_g = 8)
    w_g = 0.5/(9*c_g)                   for the non-target gestures

For the (8,6,2) quota pattern that is
    w_BFRB    = 0.0078125 + 0.0069444 = 0.0147569
    w(g6)     = 0.5/(9*6)             = 0.0092593
    w(g2)     = 0.5/(9*2)             = 0.0277778
so the metric cares about the rare non-target gestures even more than about an
individual BFRB gesture -- quite different from plain likelihood maximisation.

Expected value over the model's own probabilities gives the linear objective

    argmax_x  sum_i sum_g  P[i,g] * w_g * x_ig      s.t. exact quotas

i.e. the assignment cost must be  -P[i,g]*w_g  rather than  -log P[i,g].
This file measures that change (single variable) and a few ablations.

Run:  ./.venv/Scripts/python.exe stage3h_cost.py
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

import stage2f_champion as FC
import stage2g_final_ensemble as SG

OUT = FC.OUT
E_OUT = FC.OUT.parent / "stage2e"
EXP_OUT = FC.OUT.parent / "stage3a"
TARGET_GESTURES = FC.TARGET_GESTURES
CHAMPION = 0.886193

WEIGHTS = {"cnn_hier": 0.55, "m43": 0.20, "gbt_s": 0.15,
           "m44": 0.10, "tf42": 0.10, "m42": 0.05}
QUOTA = None  # filled from stage3g export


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
        if w:
            out += w * P[k]
    return out / tot


def scale_quota(base, N):
    exact = base * N / float(base.sum())
    q = np.floor(exact).astype(np.int64)
    rem = N - int(q.sum())
    if rem > 0:
        for i in np.argsort(-(exact - q))[:rem]:
            q[i] += 1
    return q


def metric_weights(base_q, classes):
    """w_g from the closed-form linearisation of H-F1."""
    w = np.zeros(len(classes), dtype=np.float64)
    nt = sum(q for g, q in zip(classes, base_q) if g not in TARGET_GESTURES)
    nt = float(nt)
    for i, (g, q) in enumerate(zip(classes, base_q)):
        if g in TARGET_GESTURES:
            w[i] = 0.5 / 64.0 + 0.5 / (9.0 * q)
        else:
            w[i] = 0.5 / (9.0 * q) + 0.5 / (9.0 * nt)
    return w


def solve_cost(Prob, y, groups, folds, base_q, cost="metric", min_seq=36,
               rows_idx=None, tau=1.0):
    K = Prob.shape[1]
    Pn = Prob / np.clip(Prob.sum(1, keepdims=True), 1e-9, None)
    w = metric_weights(base_q, classes=None) if False else None
    pred = Prob.argmax(1).copy()
    wvec = _W_CACHE
    Lm = np.log(np.clip(Pn, 1e-9, 1.0))
    for _, va in folds:
        todo = va if rows_idx is None else np.intersect1d(va, rows_idx)
        for s in np.unique(groups[todo]):
            idx = np.where((groups == s) & np.isin(np.arange(len(y)), todo))[0]
            N = len(idx)
            if N < min_seq:
                continue
            q = scale_quota(base_q, N)
            if int(q.sum()) != N:
                q[0] += N - int(q.sum())
            cols = np.repeat(np.arange(K), q)
            if len(cols) != N:
                continue
            Psub = Pn[np.ix_(idx, np.arange(K))]
            if cost == "metric":
                C = -(Psub * wvec[None, :])
            elif cost == "prob":
                C = -Psub
            elif cost == "logit":
                C = -Lm[np.ix_(idx, np.arange(K))]
            elif cost == "blend":
                C = -((1 - tau) * Lm[np.ix_(idx, np.arange(K))]
                      + tau * (Psub * wvec[None, :]) * 100.0)
            else:
                raise ValueError(cost)
            M = np.zeros((N, N))
            M[:, :] = C[:, cols]
            r, c = linear_sum_assignment(M)
            lab = np.empty(N, dtype=np.int64)
            lab[r] = cols[c]
            pred[idx] = lab
    return pred


def main():
    global _W_CACHE
    a = argparse.ArgumentParser().parse_args([])
    P, classes, y, groups = load()
    K = len(classes)
    hf1 = SG.make_fast_hf1(classes)
    strat = np.array([1 if classes[i] in TARGET_GESTURES else 0 for i in y])
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(sgkf.split(np.arange(len(y)), strat, groups=groups))

    gj = json.load(open(EXP_OUT / "stage3g_tuned.json"))
    base_q = np.array([gj["quota"][c] for c in classes], dtype=np.int64)
    wv = metric_weights(base_q, classes)
    _W_CACHE = wv

    print("[metric-derived per-class weights]")
    for c, q, w in sorted(zip(classes, base_q, wv), key=lambda t: -t[2]):
        tag = "BFRB" if c in TARGET_GESTURES else "    "
        print(f"   {c:46s} c={q}  w={w:.6f}  {tag}")

    Prob = blend(P, WEIGHTS)
    base_pred = Prob.argmax(1)
    h0 = hf1(y, base_pred)[0]
    base_folds = [hf1(y[va], base_pred[va])[0] for _, va in folds]
    print(f"\n[plain argmax] H-F1={h0:.4f}")

    rows = []
    for cost in ["logit", "prob", "metric"]:
        pr = solve_cost(Prob, y, groups, folds, base_q, cost=cost)
        h, b, m, m8 = hf1(y, pr)
        fs = [hf1(y[va], pr[va])[0] for _, va in folds]
        wins = sum(1 for x, y_ in zip(fs, base_folds) if x > y_)
        print(f"  cost={cost:7s} H-F1={h:.4f} ({h-h0:+.4f})  bin={b:.4f}  "
              f"macro9={m:.4f}  bfrb8={m8:.4f}  acc={(pr==y).mean():.4f}  "
              f"{wins}/5  folds={[round(v,4) for v in fs]}")
        rows.append(dict(cost=cost, h_f1=round(float(h), 4),
                         delta=round(float(h - h0), 4),
                         binary_f1=round(float(b), 4),
                         macro9=round(float(m), 4), bfrb8=round(float(m8), 4),
                         acc=round(float((pr == y).mean()), 4),
                         per_fold=[round(float(v), 4) for v in fs]))

    # interpolation between likelihood and metric-aligned cost
    print("\n=== tau sweep (0 = pure likelihood, 1 = pure metric) ===")
    best = (-1, None)
    for tau in [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]:
        pr = solve_cost(Prob, y, groups, folds, base_q, cost="blend", tau=tau)
        h = hf1(y, pr)[0]
        print(f"  tau={tau:.2f} -> H-F1={h:.4f}")
        if h > best[0]:
            best = (h, tau)
    print(f"  best tau={best[1]} -> {best[0]:.4f}")

    top = max(rows, key=lambda r: r["h_f1"])
    print(f"\n[BEST cost] {top['cost']} -> {top['h_f1']:.4f}  "
          f"champion gap {top['h_f1'] - CHAMPION:+.4f}")
    json.dump(dict(metric_weights={c: float(w) for c, w in zip(classes, wv)},
                   variants=rows, tau_best=best[1],
                   tau_best_h_f1=round(float(best[0]), 4)),
              open(EXP_OUT / "stage3h_cost.json", "w"), indent=2)
    print(f"[written] {EXP_OUT / 'stage3h_cost.json'}")


if __name__ == "__main__":
    sys.exit(main())
