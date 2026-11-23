# -*- coding: utf-8 -*-
"""
Stage 3i - combine strategies under the exact-quota decoder.

stage3g best: probability-space blend -> quota -> H-F1 0.9079.
Diagnostics from a per-member pass showed every member gains +0.027..+0.041
from the quota except gbt_s (+0.007), and the best SINGLE member reaches 0.8957,
so both member quality and member diversity still matter.

Remaining cheap levers (no training cost), each tested as a single change:

  C1 logit-space blend instead of probability-space blend
  C2 add the unused members (cnn_public) into the pool
  C3 assignment-level voting: solve the quota per member, then combine the
     resulting hard labels by weighted vote
  C4 two-stage: per-member quota solutions blended by their probabilities
  C5 re-run coordinate ascent over ALL 7 members starting from the optimum

Run:  ./.venv/Scripts/python.exe stage3i_combine.py
"""
import argparse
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

BEST_W = {"cnn_hier": 0.55, "m43": 0.20, "gbt_s": 0.15,
          "m44": 0.10, "tf42": 0.10, "m42": 0.05}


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


def scale(base, N):
    e = base * N / float(base.sum())
    q = np.floor(e).astype(np.int64)
    r = N - int(q.sum())
    if r > 0:
        for i in np.argsort(-(e - q))[:r]:
            q[i] += 1
    return q


class Solver:
    """caches per-probability-matrix solutions; they are reused a lot."""

    def __init__(self, y, groups, folds, base_q, K):
        self.y, self.groups, self.folds, self.bq, self.K = y, groups, folds, base_q, K
        self.cache = {}

    def solve(self, Prob, rows_idx=None):
        key = (Prob.tobytes(), None if rows_idx is None else rows_idx.sum())
        if key in self.cache:
            return self.cache[key]
        K, y, groups, folds, bq = self.K, self.y, self.groups, self.folds, self.bq
        L = np.log(np.clip(Prob / Prob.sum(1, keepdims=True), 1e-9, 1.0))
        pred = Prob.argmax(1).copy()
        for _, va in folds:
            todo = va if rows_idx is None else np.intersect1d(va, rows_idx)
            for s in np.unique(groups[todo]):
                idx = np.where((groups == s) &
                               np.isin(np.arange(len(y)), todo))[0]
                N = len(idx)
                if N < 36:
                    continue
                q = scale(bq, N)
                if int(q.sum()) != N:
                    q[0] += N - int(q.sum())
                cols = np.repeat(np.arange(K), q)
                if len(cols) != N:
                    continue
                M = np.zeros((N, N))
                M[:, :] = -L[np.ix_(idx, np.arange(K))][:, cols]
                r, c = linear_sum_assignment(M)
                lab = np.empty(N, dtype=np.int64)
                lab[r] = cols[c]
                pred[idx] = lab
        self.cache[key] = pred
        return pred


def blend_prob(P, ws):
    tot = sum(ws.values())
    out = np.zeros_like(next(iter(P.values())))
    for k, w in ws.items():
        if w:
            out += w * P[k]
    return out / max(tot, 1e-9)


def blend_logit(P, ws):
    tot = sum(ws.values())
    L = np.zeros_like(next(iter(P.values())))
    for k, w in ws.items():
        if w:
            L += w * np.log(np.clip(P[k], 1e-9, 1.0))
    L = L / max(tot, 1e-9)
    L = L - L.max(1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(1, keepdims=True)


def main():
    P, classes, y, groups = load()
    K = len(classes)
    hf1 = SG.make_fast_hf1(classes)
    strat = np.array([1 if classes[i] in TARGET_GESTURES else 0 for i in y])
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(sgkf.split(np.arange(len(y)), strat, groups=groups))
    gj = json.load(open(EXP_OUT / "stage3g_tuned.json"))
    bq = np.array([gj["quota"][c] for c in classes], dtype=np.int64)
    sv = Solver(y, groups, folds, bq, K)

    results = {}

    def rec(tag, pred):
        h, b, m, m8 = hf1(y, pred)
        results[tag] = dict(h_f1=round(float(h), 4), binary_f1=round(float(b), 4),
                            macro9=round(float(m), 4), bfrb8=round(float(m8), 4),
                            acc=round(float((pred == y).mean()), 4))
        print(f"  {tag:34s} H-F1={h:.4f}  bin={b:.4f}  macro9={m:.4f}  "
              f"bfrb8={m8:.4f}")
        return pred

    print("=== strategies ===")
    rec("C0 prob-blend (current best)", sv.solve(blend_prob(P, BEST_W)))
    rec("C1 logit-blend", sv.solve(blend_logit(P, BEST_W)))

    wpc = dict(BEST_W); wpc["cnn_public"] = 0.10
    tot = sum(wpc.values()); wpc = {k: v / tot for k, v in wpc.items()}
    rec("C2 prob-blend + cnn_public", sv.solve(blend_prob(P, wpc)))
    rec("C2b logit-blend + cnn_public", sv.solve(blend_logit(P, wpc)))

    # C3 assignment-level weighted voting over per-member quota solutions
    vote = np.zeros((len(y), K), dtype=np.float64)
    for k, w in BEST_W.items():
        if w <= 0:
            continue
        lab = sv.solve(P[k])
        vote[np.arange(len(y)), lab] += w
    # tie-break with the blended probability
    Pp = blend_prob(P, BEST_W)
    score = vote + 1e-6 * Pp
    rec("C3 assignment voting (labels)", score.argmax(1))

    # C4 per-member quota, then average their one-hot using probabilities of the
    # solved label -> equivalent to C3; instead blend "solution-informed"
    # probabilities: keep the original probabilities but only for members
    facebook = None
    for k, w in BEST_W.items():
        if w <= 0:
            continue
        lab = sv.solve(P[k])
        oh = np.zeros_like(P[k])
        oh[np.arange(len(y)), lab] = 1.0
        mixh = 0.5 * P[k] + 0.5 * oh
        facebook = mixh * w if facebook is None else facebook + mixh * w
    facebook = facebook / sum(BEST_W.values())
    rec("C4 solution-informed probs", sv.solve(facebook))

    # C5 coordinate ascent over ALL members
    print("\n=== C5 coordinate ascent over all members ===")
    ws = dict(BEST_W)
    for k in P:
        ws.setdefault(k, 0.0)
    bestv = hf1(y, sv.solve(blend_prob(P, ws)))[0]
    print(f"  start {bestv:.4f}")
    for r in range(4):
        improved = False
        for k in P:
            cur = ws[k]
            for d in (0.05, -0.05):
                t = dict(ws); t[k] = max(0.0, cur + d)
                if sum(t.values()) <= 0:
                    continue
                v = hf1(y, sv.solve(blend_prob(P, t)))[0]
                if v > bestv + 1e-9:
                    bestv, ws = v, t
                    improved = True
                    print(f"  r{r} {k} {cur:.2f}->{t[k]:.2f}  {v:.4f}")
        if not improved:
            break
    print(f"  tuned -> {bestv:.4f}  "
          f"{[f'{k}:{v:.2f}' for k, v in ws.items() if v > 0]}")
    rec("C5 tuned all-member blend", sv.solve(blend_prob(P, ws)))

    top = max(results.items(), key=lambda t: t[1]["h_f1"])
    print(f"\n[BEST] {top[0]} -> {top[1]['h_f1']:.4f}  "
          f"champion gap {top[1]['h_f1'] - CHAMPION:+.4f}")

    json.dump(dict(strategies=results, best=top[0],
                   tuned_weights={k: v for k, v in ws.items() if v > 0}),
              open(EXP_OUT / "stage3i_combine.json", "w"), indent=2)
    print(f"[written] {EXP_OUT / 'stage3i_combine.json'}")


if __name__ == "__main__":
    sys.exit(main())
