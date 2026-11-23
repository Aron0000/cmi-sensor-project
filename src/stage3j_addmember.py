# -*- coding: utf-8 -*-
"""
Stage 3j - does the longer-trained Transformer (tf43, 300 epochs) improve the
exact-quota ensemble?

tf43: OOF H-F1 0.8432 (vs tf42 0.8352, +0.0080), IMU-only 0.7707 (+0.0074),
agreement with the CNN family 0.7889 (tf42: 0.7921). Its best_ep values are
162-225, confirming 180 epochs was not enough for this architecture.

Tests (single variable each, all under the frozen exact-quota decoder):
  M1  tf43 alone, with the quota
  M2  substitute tf43 for tf42
  M3  add tf43 alongside tf42
  M4  coordinate ascent over the full 8-member pool
  M5  nested verification of the winner

Run:  ./.venv/Scripts/python.exe stage3j_addmember.py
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
        "tf43": OUT / "tf43_oof_full.npy",
        "gbt_s": E_OUT / "gbt_slevel_oof.npy",
    }
    P = {}
    for k, f in src.items():
        if f.exists():
            P[k] = np.load(f)
        else:
            print(f"  [missing] {k}")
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
    def __init__(self, y, groups, folds, bq, K):
        self.y, self.groups, self.folds, self.bq, self.K = y, groups, folds, bq, K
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


def blend(P, ws):
    tot = sum(ws.values())
    out = np.zeros_like(next(iter(P.values())))
    for k, w in ws.items():
        if w:
            out += w * P[k]
    return out / max(tot, 1e-9)


def main():
    a = argparse.ArgumentParser().parse_args([])
    P, classes, y, groups = load()
    K = len(classes)
    hf1 = SG.make_fast_hf1(classes)
    strat = np.array([1 if classes[i] in TARGET_GESTURES else 0 for i in y])
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(sgkf.split(np.arange(len(y)), strat, groups=groups))
    gj = json.load(open(EXP_OUT / "stage3g_tuned.json"))
    bq = np.array([gj["quota"][c] for c in classes], dtype=np.int64)
    sv = Solver(y, groups, folds, bq, K)

    print("=== M1 single member under the exact quota ===")
    for k in ["tf42", "tf43"]:
        if k in P:
            h = hf1(y, sv.solve(P[k]))[0]
            print(f"  {k}: argmax={hf1(y, P[k].argmax(1))[0]:.4f}  "
                  f"quota={h:.4f}")

    base_h = hf1(y, sv.solve(blend(P, BEST_W)))[0]
    print(f"\n[reference] current blend -> {base_h:.4f}")

    print("\n=== M2 / M3 ===")
    variants = {}
    if "tf43" in P:
        w2 = dict(BEST_W); w2.pop("tf42", None); w2["tf43"] = 0.10
        variants["M2 swap tf42->tf43"] = w2
        w3 = dict(BEST_W); w3["tf43"] = 0.10
        w3 = {k: v / sum(w3.values()) for k, v in w3.items()}
        variants["M3 add tf43"] = w3
    variant_scores = {}
    for name, w in variants.items():
        h = hf1(y, sv.solve(blend(P, w)))[0]
        variant_scores[name] = round(float(h), 4)
        print(f"  {name:20s} -> {h:.4f}  ({h - base_h:+.4f})")

    print("\n=== M4 coordinate ascent over the full pool ===")
    ws = dict(BEST_W)
    for k in P:
        ws.setdefault(k, 0.0)
    if "tf43" in P:
        ws["tf43"] = 0.05
        ws = {k: v / sum(ws.values()) for k, v in ws.items()}
    bestv = hf1(y, sv.solve(blend(P, ws)))[0]
    print(f"  start {bestv:.4f}")
    for r in range(4):
        improved = False
        for k in P:
            cur = ws[k]
            for d in (0.05, -0.05):
                t = dict(ws); t[k] = max(0.0, cur + d)
                if sum(t.values()) <= 0:
                    continue
                v = hf1(y, sv.solve(blend(P, t)))[0]
                if v > bestv + 1e-9:
                    bestv, ws = v, t
                    improved = True
                    print(f"  r{r} {k} {cur:.2f}->{t[k]:.2f}  {v:.4f}")
        if not improved:
            break
    print(f"  tuned -> {bestv:.4f}  "
          f"{[f'{k}:{v:.2f}' for k, v in ws.items() if v > 0]}")

    print("\n=== M5 nested verification ===")
    cands = [dict(BEST_W), dict(ws)]
    if "tf43" in P:
        w2 = dict(BEST_W); w2.pop("tf42", None); w2["tf43"] = 0.10
        cands.append(w2)
    cands = [w for w in cands if all(k in P for k in w)]
    pred = np.zeros(len(y), dtype=np.int64)
    picks = []
    for f, (tr, va) in enumerate(folds):
        bv, bw = -1, None
        for w in cands:
            v = hf1(y[tr], sv.solve(blend(P, w), rows_idx=tr)[tr])[0]
            if v > bv:
                bv, bw = v, w
        pr = sv.solve(blend(P, bw), rows_idx=va)
        pred[va] = pr[va]
        picks.append({k: round(x, 2) for k, x in bw.items() if x > 0})
        print(f"  fold {f}: H-F1={hf1(y[va], pr[va])[0]:.4f}  {picks[-1]}")

    h, b, m, m8 = hf1(y, pred)
    fs = [hf1(y[va], pred[va])[0] for _, va in folds]
    acc = accuracy_score(y, pred)
    m18 = f1_score(y, pred, average="macro")
    print(f"\n[NESTED] H-F1={h:.4f}  bin={b:.4f}  macro9={m:.4f}  "
          f"bfrb8={m8:.4f}  macro18={m18:.4f}  acc={acc:.4f}")
    print(f"  folds={[round(v, 4) for v in fs]}  std={np.std(fs):.4f}")
    print(f"  champion 0.886193 -> {h - CHAMPION:+.4f}   "
          f"vs previous best 0.9079 -> {h - 0.9079:+.4f}")

    json.dump(dict(tf43_in_place=variant_scores,
                   tf43_single={k: round(float(hf1(y, sv.solve(P[k]))[0]), 4)
                                for k in ["tf42", "tf43"] if k in P},
                   tuned={k: v for k, v in ws.items() if v > 0},
                   tuned_in_place=round(float(bestv), 4),
                   nested=dict(h_f1=round(float(h), 4),
                               binary_f1=round(float(b), 4),
                               macro9=round(float(m), 4),
                               bfrb8=round(float(m8), 4),
                               macro18=round(float(m18), 4),
                               acc=round(float(acc), 4),
                               per_fold=[round(float(v), 4) for v in fs],
                               fold_std=round(float(np.std(fs)), 4),
                               vs_champion=round(float(h - CHAMPION), 4)),
                   picks=picks),
              open(EXP_OUT / "stage3j_addmember.json", "w"), indent=2)
    np.save(EXP_OUT / "stage3j_pred.npy", pred)
    print(f"[written] {EXP_OUT / 'stage3j_addmember.json'}")


if __name__ == "__main__":
    sys.exit(main())
