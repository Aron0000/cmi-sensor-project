# -*- coding: utf-8 -*-
"""
Stage 5b - experiments added after the paper review.

  X1  class-prior logit correction.  The standard, zero-free-parameter remedy
      for macro-averaged metrics on imbalanced data: subtract tau*log(pi_g)
      from the logits.  The draft compared a *fitted* per-class bias (which
      failed) but never compared this classical baseline.  tau is selected
      nestedly.

  X2  decoder computational cost, measured (not estimated).

  X3  quota-perturbation robustness: corrupt the quota for a fraction rho of
      subjects and trace the degradation.  This turns the limitation in
      Sec. 7.2 into a measured curve.

  X4  predicted vs true per-subject counts: how close does the decoder land.

Nothing here changes the reported headline numbers; it adds baselines and
robustness evidence.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

import stage2f_champion as FC
import stage2g_final_ensemble as SG

OUT = FC.OUT
E_OUT = FC.OUT.parent / "stage2e"
A_OUT = FC.OUT.parent / "stage3a"

FINAL_W = {"cnn_hier": 0.55, "m43": 0.20, "gbt_s": 0.15,
           "m44": 0.10, "tf42": 0.10, "m42": 0.05}
BASE_W = {"cnn_hier": 0.40, "m43": 0.20, "gbt_s": 0.30, "m44": 0.10}


def load():
    src = {"cnn_hier": OUT / "cnn_hier_oof_full.npy",
           "cnn_public": OUT / "public_cnn_oof_full.npy",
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


def scale(base, N):
    s = float(base.sum())
    ex = base * N / s
    q = np.floor(ex).astype(np.int64)
    rem = N - int(q.sum())
    if rem > 0:
        for i in np.argsort(-(ex - q))[:rem]:
            q[i] += 1
    return q


def solve(Prob, groups, folds, quota_of, min_seq=36, timer=None):
    """quota_of(subject, N) -> integer quota summing to N."""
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
            q = np.asarray(quota_of(s, N), dtype=np.int64)
            if int(q.sum()) != N:
                q = q.copy()
                q[0] += N - int(q.sum())
            cols = np.repeat(np.arange(K), q)
            if len(cols) != N:
                continue
            t0 = time.perf_counter()
            C = -L[np.ix_(idx, np.arange(K))]
            M = np.zeros((N, N))
            M[:, :] = C[:, cols]
            r, c = linear_sum_assignment(M)
            if timer is not None:
                timer.append((N, time.perf_counter() - t0))
            lab = np.empty(N, dtype=np.int64)
            lab[r] = cols[c]
            pred[idx] = lab
    return pred


def main():
    P, classes, y, groups = load()
    K = len(classes)
    hf1 = SG.make_fast_hf1(classes)
    strat = np.array([1 if classes[i] in FC.TARGET_GESTURES else 0 for i in y])
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
                 .split(np.arange(len(y)), strat, groups=groups))

    cnt = (pd.DataFrame({"g": groups, "c": y}).groupby(["g", "c"], observed=True)
           .size().rename("n").reset_index())
    mean = cnt.groupby("c", observed=True)["n"].mean()
    base_q = np.array([8 if float(mean.get(i, 0.0)) > 7 else
                       (6 if float(mean.get(i, 0.0)) > 3 else 2)
                       for i in range(K)], dtype=np.int64)

    Pf = blend(P, FINAL_W)
    res = {}

    # ---------------- X1 prior-corrected argmax -------------------------
    print("=== X1 class-prior logit correction (nested tau) ===")
    Lf = np.log(np.clip(Pf, 1e-7, 1.0))

    def prior_argmax(tr_idx, tau):
        pi = np.bincount(y[tr_idx], minlength=K).astype(float)
        pi = pi / pi.sum()
        return (Lf - tau * np.log(np.clip(pi, 1e-6, None))).argmax(1)

    taus = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    sweep = {}
    for t in taus:
        pred = np.zeros(len(y), dtype=np.int64)
        for f, (tr, va) in enumerate(folds):
            p = prior_argmax(tr, t)
            pred[va] = p[va]
        sweep[t] = hf1(y, pred)[0]
        print(f"  tau={t:4.2f}  H-F1={sweep[t]:.4f}   (nested: tau chosen per fold)")

    # nested selection of tau
    npred = np.zeros(len(y), dtype=np.int64)
    picks = []
    for f, (tr, va) in enumerate(folds):
        best_v, bt = -1.0, None
        for t in taus:
            p = prior_argmax(tr, t)
            v = hf1(y[tr], p[tr])[0]      # scored on the TRAINING folds only
            if v > best_v:
                best_v, bt = v, t
        npred[va] = prior_argmax(tr, bt)[va]
        picks.append(bt)
    h_nested = hf1(y, npred)[0]
    print(f"  nested tau picks = {picks}  -> nested H-F1 = {h_nested:.4f}")
    res["X1_prior_correction"] = dict(
        sweep={str(t): round(float(v), 4) for t, v in sweep.items()},
        nested_picks=[float(t) for t in picks],
        nested=round(float(h_nested), 4))

    # ---------------- X2 computational cost -----------------------------
    print("\n=== X2 decoder computational cost (measured) ===")
    timer = []
    t_wall = time.perf_counter()
    _ = solve(Pf, groups, folds, lambda s, N: scale(base_q, N), timer=timer)
    wall = time.perf_counter() - t_wall
    ns = np.array([t[0] for t in timer])
    ts = np.array([t[1] for t in timer])
    print(f"  subjects solved      : {len(timer)}")
    print(f"  total solve time     : {ts.sum()*1000:.2f} ms")
    print(f"  mean per subject     : {ts.mean()*1000:.3f} ms  (max {ts.max()*1000:.3f} ms)")
    print(f"  wall time incl. setup: {wall*1000:.2f} ms for {len(y)} sequences")
    print(f"  per sequence         : {wall/len(y)*1e6:.1f} us")
    res["X2_cost"] = dict(n_subjects=int(len(timer)),
                          total_ms=round(float(ts.sum() * 1000), 2),
                          mean_ms=round(float(ts.mean() * 1000), 3),
                          max_ms=round(float(ts.max() * 1000), 3),
                          wall_ms=round(float(wall * 1000), 2),
                          us_per_sequence=round(float(wall / len(y) * 1e6), 1),
                          n_max=int(ns.max()))

    # ---------------- X3 quota-perturbation robustness ------------------
    print("\n=== X3 quota perturbation robustness ===")
    subs = np.unique(groups)
    rng_master = np.random.default_rng(1234)
    rhos = [0.0, 0.1, 0.25, 0.50, 0.75, 1.0]
    rob = {}
    for rho in rhos:
        vals = []
        for rep in range(10):
            r = np.random.default_rng(1000 * int(rho * 100) + rep)
            bad = set(r.choice(subs, size=int(round(rho * len(subs))),
                               replace=False))
            perms = {s: r.permutation(base_q) for s in bad}

            def q_of(s, N, perms=perms):
                return scale(perms[s], N) if s in perms else scale(base_q, N)

            p = solve(Pf, groups, folds, q_of)
            vals.append(hf1(y, p)[0])
        vals = np.array(vals)
        rob[rho] = (float(vals.mean()), float(vals.std()))
        print(f"  rho={rho:4.2f}  H-F1={vals.mean():.4f} +/- {vals.std():.4f}")
    res["X3_robustness"] = {str(k): [round(v[0], 4), round(v[1], 4)]
                            for k, v in rob.items()}

    # ---------------- X4 predicted vs true counts ----------------------
    print("\n=== X4 predicted vs true per-subject counts ===")
    pred_final = solve(Pf, groups, folds, lambda s, N: scale(base_q, N))
    pred_arg = Pf.argmax(1)
    dev_f, dev_a = [], []
    for s in subs:
        m = groups == s
        true = np.bincount(y[m], minlength=K)
        dev_f.append(np.abs(np.bincount(pred_final[m], minlength=K) - true).sum())
        dev_a.append(np.abs(np.bincount(pred_arg[m], minlength=K) - true).sum())
    print(f"  mean L1 (proposed) = {np.mean(dev_f):.2f}")
    print(f"  mean L1 (argmax)   = {np.mean(dev_a):.2f}")
    res["X4_counts"] = dict(proposed_mean_l1=round(float(np.mean(dev_f)), 2),
                            argmax_mean_l1=round(float(np.mean(dev_a)), 2))

    json.dump(res, open(A_OUT / "audit_extra_exp.json", "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    print(f"\n[written] {A_OUT / 'audit_extra_exp.json'}")


if __name__ == "__main__":
    sys.exit(main())
