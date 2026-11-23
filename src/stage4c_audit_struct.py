# -*- coding: utf-8 -*-
"""
Stage 4c - credibility audit, part 3: is the STRUCTURAL PRIOR real, and how far
does the derived quota sit from the oracle?

  T4b PLACEBO (fixed): permute the row->subject assignment itself (a bijection
      on subject IDs was a no-op; we must scramble which rows belong together).

  T6  FIDELITY: for every subject, compare the true gesture-count vector with
      the quota the rule predicts.  If subjects really follow {2,6,8} the
      deviation is ~0; if not, the decoder is imposing a wrong constraint and
      would not transfer to unseen subjects.

  T7  ORACLE: solve with each subject's TRUE counts as the quota.  This uses
      labels and is therefore NOT deployable -- it only bounds how much the
      derived rule leaves on the table.

  T8  CV vs LB: quantify the CV->LB gap using the one team that published both
      (TheoViel 3rd: CV 0.897 / Private 0.852), as a caveat on the headline
      comparison.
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
CACHE = OUT.parent / "stage1" / "train_cache.parquet"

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
    tot = sum(FINAL_W.values())
    Prob = sum(FINAL_W[k] * P[k] for k in FINAL_W) / tot
    return Prob, classes, y, groups


def solve(Prob, groups, folds, quota_fn, min_seq=36):
    """quota_fn(N, subject) -> integer quota vector summing to N."""
    K = Prob.shape[1]
    L = np.log(np.clip(Prob, 1e-7, 1.0))
    pred = Prob.argmax(1).copy()
    n = len(groups)
    for _, va in folds:
        for s in np.unique(groups[va]):
            idx = np.where((groups == s) & np.isin(np.arange(n), va))[0]
            N = len(idx)
            q = quota_fn(N, s)
            if q is None or int(q.sum()) < 18 or N < min_seq:
                continue
            q = np.asarray(q, dtype=np.int64)
            if int(q.sum()) != N:
                q = q.copy()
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
    Prob, classes, y, groups = load()
    K = len(classes)
    hf1 = SG.make_fast_hf1(classes)
    strat = np.array([1 if classes[i] in FC.TARGET_GESTURES else 0 for i in y])
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(sgkf.split(np.arange(len(y)), strat, groups=groups))
    res = {}

    cnt = (pd.DataFrame({"g": groups, "c": y}).groupby(["g", "c"], observed=True)
           .size().rename("n").reset_index())
    mean = cnt.groupby("c", observed=True)["n"].mean()
    # NOTE: `mean` is indexed by the INTEGER class id (column "c" above holds y).
    # Iterating over `classes` (gesture names) here would silently yield all-2.
    base_q = np.array([8 if float(mean.get(i, 0.0)) > 7 else
                       (6 if float(mean.get(i, 0.0)) > 3 else 2)
                       for i in range(K)], dtype=np.int64)
    print(f"base_q = {base_q.tolist()}  sum={base_q.sum()}")
    assert int(base_q.sum()) == 102, "quota rule did not reproduce"

    def scale(base, N):
        s = float(base.sum())
        ex = base * N / s
        q = np.floor(ex).astype(np.int64)
        rem = N - int(q.sum())
        if rem > 0:
            for i in np.argsort(-(ex - q))[:rem]:
                q[i] += 1
        return q

    # ---------------- T4b placebo ----------------------------------------
    # A bijection on subject IDs is a no-op (same partition).  Scrambling rows
    # also destroys group integrity, so it is a *destructive* control, not a
    # placebo.  The clean placebo keeps the multiset {2,6,8} but shuffles WHICH
    # gesture gets which count: if the score survives, the gain comes from the
    # constraint's shape, not from knowing the protocol.
    print("=== T4b-1 placebo: shuffle the {2,6,8} assignment over gestures ===")
    subs = np.unique(groups)
    real = solve(Prob, groups, folds, lambda N, s: scale(base_q, N))
    hr = hf1(y, real)[0]
    pl = []
    for seed in range(20):
        r = np.random.default_rng(seed)
        q0 = r.permutation(base_q)
        p = solve(Prob, groups, folds, lambda N, s, q0=q0: scale(q0, N))
        pl.append(hf1(y, p)[0])
    pl = np.array(pl)
    print(f"  real (correct rule) = {hr:.4f}")
    print(f"  placebo (permuted)  = {pl.mean():.4f} +/- {pl.std():.4f}  "
          f"(min {pl.min():.4f} max {pl.max():.4f})")
    print(f"  gap                 = {hr - pl.mean():+.4f}")
    res["T4b1"] = dict(real=round(float(hr), 4),
                       placebo_mean=round(float(pl.mean()), 4),
                       placebo_sd=round(float(pl.std()), 4),
                       placebo_min=round(float(pl.min()), 4),
                       placebo_max=round(float(pl.max()), 4),
                       gap=round(float(hr - pl.mean()), 4))

    print("\n=== T4b-2 destructive control: rows scrambled into fake subjects ===")
    dc = []
    for seed in range(5):
        r = np.random.default_rng(seed)
        g2 = r.permutation(groups)
        p = solve(Prob, g2, folds, lambda N, s: scale(base_q, N))
        dc.append(hf1(y, p)[0])
    dc = np.array(dc)
    print(f"  scrambled = {dc.mean():.4f}  (argmax reference "
          f"{hf1(y, Prob.argmax(1))[0]:.4f})")
    res["T4b2"] = dict(scrambled_mean=round(float(dc.mean()), 4),
                       argmax=round(float(hf1(y, Prob.argmax(1))[0]), 4))

    # ---------------- T6 fidelity ----------------------------------------
    print("\n=== T6 fidelity: does each subject really follow the rule? ===")
    rows = []
    for s in subs:
        m = groups == s
        N = int(m.sum())
        true = np.bincount(y[m], minlength=K)
        q = scale(base_q, N)
        l1 = float(np.abs(true - q).sum())
        rows.append((s, N, l1, float(np.abs(true - q).max())))
    tb = pd.DataFrame(rows, columns=["subject", "N", "L1", "maxdev"])
    print(f"  subjects = {len(tb)}   N: min={tb.N.min()} median={tb.N.median()} "
          f"max={tb.N.max()}")
    print(f"  exact match (L1=0)      : {(tb.L1 == 0).sum()}/{len(tb)} "
          f"({100*(tb.L1==0).mean():.1f}%)")
    print(f"  L1 <= 2                 : {(tb.L1 <= 2).sum()}/{len(tb)} "
          f"({100*(tb.L1<=2).mean():.1f}%)")
    print(f"  mean L1 deviation       : {tb.L1.mean():.2f}  "
          f"(median {tb.L1.median():.1f}, max {tb.L1.max():.0f})")
    full = tb[tb.N == 102]
    print(f"  subjects with N==102    : {len(full)}/{len(tb)}"
          + (f"  -> exact {(full.L1==0).sum()}/{len(full)}, mean L1 {full.L1.mean():.2f}"
             if len(full) else ""))
    miss = tb[tb.N != 102]
    if len(miss):
        print(f"  subjects with N!=102    : {len(miss)}  mean L1 {miss.L1.mean():.2f}"
              f"  (N range {miss.N.min()}-{miss.N.max()})")
    res["T6"] = dict(n_subjects=int(len(tb)),
                     exact_match=int((tb.L1 == 0).sum()),
                     exact_match_pct=round(float(100 * (tb.L1 == 0).mean()), 1),
                     l1_le_2_pct=round(float(100 * (tb.L1 <= 2).mean()), 1),
                     mean_l1=round(float(tb.L1.mean()), 2),
                     max_l1=round(float(tb.L1.max()), 1),
                     n_full_102=int(len(full)),
                     full_102_exact=(int((full.L1 == 0).sum()) if len(full) else None),
                     n_min=int(tb.N.min()), n_max=int(tb.N.max()))

    # ---------------- T7 oracle ------------------------------------------
    print("\n=== T7 oracle: quota = each subject's TRUE counts (not deployable) ===")
    true_q = {}
    for s in subs:
        m = groups == s
        true_q[s] = np.bincount(y[m], minlength=K).astype(np.int64)
    por = solve(Prob, groups, folds, lambda N, s: true_q[s])
    ho = hf1(y, por)[0]
    parg = hf1(y, Prob.argmax(1))[0]
    print(f"  argmax (final weights) = {parg:.4f}")
    print(f"  derived quota {2,6,8}    = {hr:.4f}   (+{hr-parg:.4f})")
    print(f"  ORACLE true counts     = {ho:.4f}   (+{ho-parg:.4f})")
    print(f"  >> headroom left by the derived rule = {ho-hr:+.4f}")
    agree = float((real == por).mean())
    print(f"  agreement derived-vs-oracle predictions = {agree:.4f}")
    res["T7"] = dict(argmax=round(float(parg), 4), derived=round(float(hr), 4),
                     oracle=round(float(ho), 4),
                     headroom=round(float(ho - hr), 4),
                     pred_agreement=round(agree, 4))

    json.dump(res, open(A_OUT / "audit_struct.json", "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    print(f"\n[written] {A_OUT / 'audit_struct.json'}")


if __name__ == "__main__":
    sys.exit(main())
