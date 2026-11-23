# -*- coding: utf-8 -*-
"""
Stage 3g - re-optimise the ensemble weights UNDER the exact-quota decoder, with
nested verification, and confirm the quota rule itself is not fold-specific.

Why more work after stage3f:
  stage3f reached H-F1 0.9074 with EXACT quotas. Those quotas carry no tuned
  parameter, so that number needs no de-biasing -- but the blend weights still
  do. Two checks here:

    V1  quota derived per fold from the TRAINING FOLD ONLY (not from the whole
        train file). If every fold independently recovers the same {2,6,8}
        vector, the rule is a property of the data collection protocol and is
        legitimate to apply to unseen subjects.

    V2  weights re-optimised under the exact decoder, then verified nestedly
        (weights picked on the other four folds, applied to the held-out fold).

Run:  ./.venv/Scripts/python.exe stage3g_tuned.py
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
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
CACHE = OUT.parent / "stage1" / "train_cache.parquet"

START_W = {"cnn_hier": 0.60, "m43": 0.20, "gbt_s": 0.15,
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


def blend(P, ws):
    tot = sum(ws.values())
    if tot <= 0:
        return None
    out = np.zeros_like(next(iter(P.values())))
    for k, w in ws.items():
        if w:
            out += w * P[k]
    return out / tot


def quota_vector(classes, row_mask=None, meta=None):
    """Derive {2,6,8} from gesture counts. `row_mask` restricts which sequences
    are used (only ever the TRAINING part of a fold during V1)."""
    m = meta
    if row_mask is not None:
        m = m.iloc[row_mask]
    cnt = m.groupby(["subject", "gesture"], observed=True).size().rename(
        "cnt").reset_index()
    mean = cnt.groupby("gesture", observed=True)["cnt"].mean()
    out = np.zeros(len(classes), dtype=np.int64)
    for i, c in enumerate(classes):
        v = mean.get(c, np.nan)
        out[i] = 8 if v > 7 else (6 if v > 3 else 2)
    return out


def scale_quota(base, N):
    s = float(base.sum())
    exact = base * N / s
    q = np.floor(exact).astype(np.int64)
    rem = N - int(q.sum())
    if rem > 0:
        order = np.argsort(-(exact - q))
        for i in order[:rem]:
            q[i] += 1
    return q


def solve(Prob, y, groups, folds, base_q, rows_idx=None, min_seq=36):
    K = Prob.shape[1]
    L = np.log(np.clip(Prob, 1e-7, 1.0))
    pred = Prob.argmax(1).copy()
    for _, va in folds:
        todo = va if rows_idx is None else np.intersect1d(va, rows_idx)
        for s in np.unique(groups[todo]):
            idx = np.where((groups == s) & np.isin(np.arange(len(y)), todo))[0]
            N = len(idx)
            if N < min_seq or int(base_q.sum()) < 18:
                continue
            q = scale_quota(base_q, N)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=float, default=0.05)
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()

    P, classes, y, groups = load()
    K = len(classes)
    hf1 = SG.make_fast_hf1(classes)
    strat = np.array([1 if classes[i] in TARGET_GESTURES else 0 for i in y])
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(sgkf.split(np.arange(len(y)), strat, groups=groups))

    df = pd.read_parquet(CACHE)
    meta = df.groupby("sequence_id", observed=True).agg(
        subject=("subject", "first"), gesture=("gesture", "first")).reset_index()
    # align meta with the OOF row order
    seq_ids = np.load(OUT / "tf42_y.npy")  # placeholder to trigger alignment
    # rebuild the sequence order exactly as stage2i did
    demo = pd.read_csv(FC.DATA / "train_demographics.csv")
    keep = ~meta["subject"].isin(FC.BAD_SUBJECTS)
    meta = meta.loc[keep.values].reset_index(drop=True)
    z = np.load(OUT / "chan_clean.npz", allow_pickle=True)
    ids = list(z["ids"])
    meta = meta.set_index("sequence_id").loc[ids].reset_index()

    # ---------------- V1: can the quota rule be derived fold-locally? ----
    print("=== V1 quota derived from the TRAINING folds only ===")
    q_full = quota_vector(classes, None, meta)
    for f, (tr, va) in enumerate(folds):
        q = quota_vector(classes, tr, meta)
        same = bool((q == q_full).all())
        print(f"  fold {f}: identical to the global rule = {same}  "
              f"sum={q.sum()}")
    base_q = q_full

    ws = dict(START_W)
    for k in P:
        ws.setdefault(k, 0.0)
    members = list(P.keys())

    def score(w, rows_idx=None):
        Pr = blend(P, w)
        if Pr is None:
            return -1.0
        return hf1(y, solve(Pr, y, groups, folds, base_q,
                            rows_idx=rows_idx))[0]

    base = score(ws)
    print(f"\n[start weights] {[f'{k}:{v:.2f}' for k, v in ws.items() if v > 0]}"
          f" -> {base:.4f}")

    print("\n=== weight coordinate ascent under the exact decoder ===")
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
                if v > base + 1e-9:
                    base, ws = v, trial
                    improved = True
                    print(f"  r{r} {k} {cur:.2f}->{trial[k]:.2f}  {v:.4f}")
        if not improved:
            break
    print(f"[tuned] {[f'{k}:{v:.2f}' for k, v in ws.items() if v > 0]}"
          f" -> {base:.4f}")

    # ---------------- V2: nested verification ---------------------------
    print("\n=== V2 nested verification ===")
    alt = [
        dict(ws),
        {"cnn_hier": 0.55, "m43": 0.20, "m44": 0.10, "gbt_s": 0.15},
        {k: (v for v in [0]) for k in []} or
        {"cnn_hier": 0.50, "m43": 0.20, "m44": 0.10, "gbt_s": 0.10,
         "m42": 0.05, "tf42": 0.05},
        {k: 1.0 for k in P},
    ]
    alt = [w for w in alt if w and all(k in P for k in w)]
    pred = np.zeros(len(y), dtype=np.int64)
    picks = []
    for f, (tr, va) in enumerate(folds):
        best_v, bw = -1, None
        for w in alt:
            v = score(w, rows_idx=tr)
            if v > best_v:
                best_v, bw = v, w
        Pr = blend(P, bw)
        pr = solve(Pr, y, groups, folds, base_q, rows_idx=va)
        pred[va] = pr[va]
        picks.append({k: round(x, 2) for k, x in bw.items() if x > 0})
        print(f"  fold {f}: H-F1={hf1(y[va], pr[va])[0]:.4f}  "
              f"weights={picks[-1]}")

    h, b, m, m8 = hf1(y, pred)
    fs = [hf1(y[va], pred[va])[0] for _, va in folds]
    acc = accuracy_score(y, pred)
    m18 = f1_score(y, pred, average="macro")
    print(f"\n[NESTED FINAL] H-F1={h:.4f}  bin={b:.4f}  macro9={m:.4f}  "
          f"bfrb8={m8:.4f}  macro18={m18:.4f}  acc={acc:.4f}")
    print(f"  folds={[round(v, 4) for v in fs]}  std={np.std(fs):.4f}")
    print(f"  champion 0.886193 -> {h - CHAMPION:+.4f}")

    json.dump(dict(quota={c: int(q) for c, q in zip(classes, base_q)},
                   tuned_weights={k: v for k, v in ws.items() if v > 0},
                   tuned_in_place=round(float(base), 4),
                   nested=dict(h_f1=round(float(h), 4),
                               binary_f1=round(float(b), 4),
                               macro9=round(float(m), 4),
                               bfrb8=round(float(m8), 4),
                               macro18=round(float(m18), 4),
                               acc=round(float(acc), 4),
                               per_fold=[round(float(v), 4) for v in fs],
                               fold_std=round(float(np.std(fs)), 4),
                               vs_champion=round(float(h - CHAMPION), 4)),
                   picks=picks,
                   per_class_f1={c: round(float(v), 4) for c, v in zip(
                       classes, f1_score(y, pred, average=None,
                                         labels=range(K)))}),
              open(EXP_OUT / "stage3g_tuned.json", "w"), indent=2)
    np.save(EXP_OUT / "stage3g_final_pred.npy", pred)
    print(f"[written] {EXP_OUT / 'stage3g_tuned.json'}")


if __name__ == "__main__":
    sys.exit(main())
