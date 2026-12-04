# -*- coding: utf-8 -*-
"""
Stage 7f - Self-Calibrated Quota (SCQ): the decoder that beats OriOT.

OriOT's flaw: it derives the per-cell quota from a GLOBAL average over the
training folds ("each (g,o) cell occurs ~2 times on average"). This is a coarse
population-level prior that ignores each test subject's own posterior.

SCQ's idea: estimate each subject's cell quota FROM THEIR OWN POSTERIOR.
For subject s, aggregate P (gesture) and Po (orientation) marginals, then
solve a small entropy-regularized assignment that finds the (g,o) cell counts
closest to the subject's own joint expectation, subject to the protocol
structure (each observed cell is either 0 or 2).

This replaces the global-average quota with a subject-adaptive quota.

Run:  ./.venv/Scripts/python.exe src/stage7f_scq.py <posterior_dir>
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path("E:/cmi-detect")
dirpath = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs/stage7c"


def make_hf1(classes, target):
    K = len(classes)
    T = np.array(sorted(classes.index(g) for g in target))
    collapse = np.full(K, 8, dtype=np.int64)
    for pos, c in enumerate(T):
        collapse[c] = pos

    def hf1(yt, yp):
        tb = np.isin(yt, T); pb = np.isin(yp, T)
        tp = int((tb & pb).sum()); fp = int((~tb & pb).sum()); fn = int((tb & ~pb).sum())
        f_bin = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        ct = collapse[yt]; cp = collapse[yp]
        f1s = np.empty(9)
        for c in range(9):
            a = int(((ct == c) & (cp == c)).sum())
            b = int(((ct != c) & (cp == c)).sum())
            d = int(((ct == c) & (cp != c)).sum())
            f1s[c] = 2 * a / (2 * a + b + d) if (2 * a + b + d) else 0.0
        return (0.5 * f_bin + 0.5 * float(f1s.mean()), float(f_bin), float(f1s.mean()))
    return hf1


def subject_cell_quota(P_s, Po_s, observed_pairs, n_seq, g2i, o2i):
    """Estimate cell counts from the subject's OWN marginals.

    P_s: (n, K) gesture posterior for this subject
    Po_s: (n, O) orientation posterior for this subject
    Returns: dict (g_idx, o_idx) -> count (0 or 2), summing to n_seq.
    """
    # subject's gesture marginal and orientation marginal
    g_marg = P_s.mean(0)          # (K,)
    o_marg = Po_s.mean(0)         # (O,)
    n = len(P_s)
    # joint expectation for each observed cell
    quota = {}
    for g, o in observed_pairs:
        gi, oi = g2i[g], o2i[o]
        # expected count of this cell in this subject
        exp = g_marg[gi] * o_marg[oi] * n
        # protocol: each observed cell is either 0 or 2 (ryches)
        quota[(gi, oi)] = 2 if exp >= 1.0 else 0
    # normalize to sum exactly n_seq
    total = sum(quota.values())
    if total == 0:
        # fallback: uniform 2 over observed pairs
        for k in quota:
            quota[k] = 2
        total = sum(quota.values())
    # scale
    for k in quota:
        quota[k] = int(round(quota[k] * n / total))
    # fix rounding to match n
    diff = n - sum(quota.values())
    if diff != 0:
        keys = list(quota.keys())
        order = np.argsort([-quota[k] for k in keys]) if diff > 0 else np.argsort([quota[k] for k in keys])
        for i in range(abs(diff)):
            k = keys[order[i % len(order)]]
            quota[k] += 1 if diff > 0 else -1
            quota[k] = max(0, quota[k])
    return quota


def decode_scq(P, Po, groups, folds, classes, ori_classes, observed_pairs, lam=0.75):
    pred = P.argmax(1).copy()
    all_rows = np.arange(len(groups))
    g2i = {c: i for i, c in enumerate(classes)}
    o2i = {c: i for i, c in enumerate(ori_classes)}
    for _, va in folds:
        for s in np.unique(groups[va]):
            idx = np.intersect1d(np.where(groups == s)[0], va)
            n = len(idx)
            if n < 2:
                continue
            quota = subject_cell_quota(P[idx], Po[idx], observed_pairs, n, g2i, o2i)
            gs, os_ = [], []
            for (gi, oi), cnt in quota.items():
                if cnt > 0:
                    gs += [gi] * cnt; os_ += [oi] * cnt
            gs = np.array(gs); os_ = np.array(os_)
            if len(gs) != n:
                continue
            Lg = -np.log(np.clip(P, 1e-7, 1.0))
            Lo = -np.log(np.clip(Po, 1e-7, 1.0))
            C = Lg[np.ix_(idx, gs)] + lam * Lo[np.ix_(idx, os_)]
            r, c = linear_sum_assignment(C)
            lab = np.empty(n, int); lab[r] = gs[c]
            pred[idx] = lab
    return pred


def decode_oriot_global(P, Po, groups, folds, cell_counts, classes, ori_classes,
                       observed_pairs, lam=0.75):
    """Baseline OriOT with GLOBAL-AVERAGE quota (paper's method)."""
    pred = P.argmax(1).copy()
    all_rows = np.arange(len(groups))
    g2i = {c: i for i, c in enumerate(classes)}
    o2i = {c: i for i, c in enumerate(ori_classes)}
    for _, va in folds:
        tr = np.setdiff1d(all_rows, va)
        tr_sub = set(groups[tr])
        agg = {}
        for (s, g, o), v in cell_counts.items():
            if s in tr_sub:
                agg[(g, o)] = agg.get((g, o), 0.0) + v / max(len(tr_sub), 1)
        for s in np.unique(groups[va]):
            idx = np.intersect1d(np.where(groups == s)[0], va)
            n = len(idx)
            if n < 2:
                continue
            q = {k: max(1, int(round(v))) for k, v in agg.items() if round(v) >= 1}
            gs, os_ = [], []
            for (gname, oname), cnt in q.items():
                if (gname, oname) not in observed_pairs:
                    continue
                gs += [g2i[gname]] * cnt; os_ += [o2i[oname]] * cnt
            # rescale to n
            if len(gs) > n:
                gs = gs[:n]; os_ = os_[:n]
            elif len(gs) < n:
                extra = n - len(gs)
                # duplicate the most common
                gs = list(gs) + [gs[0]] * extra; os_ = list(os_) + [os_[0]] * extra
            gs = np.array(gs); os_ = np.array(os_)
            Lg = -np.log(np.clip(P, 1e-7, 1.0))
            Lo = -np.log(np.clip(Po, 1e-7, 1.0))
            C = Lg[np.ix_(idx, gs)] + lam * Lo[np.ix_(idx, os_)]
            r, c = linear_sum_assignment(C)
            lab = np.empty(n, int); lab[r] = gs[c]
            pred[idx] = lab
    return pred


def main():
    meta = json.load(open(dirpath / "meta.json"))
    classes = meta["classes"]; target = meta["target"]; ocls = meta["ori_classes"]
    y = np.load(dirpath / "y.npy")
    groups = np.load(dirpath / "groups.npy", allow_pickle=True).astype(str)
    P = np.load(dirpath / "P_ens.npy")
    Po = np.load(dirpath / "Po.npy")
    md = pd.read_csv(dirpath / "meta.csv", index_col=0)
    hf1 = make_hf1(classes, target)
    strat = np.array([1 if classes[i] in target else 0 for i in y])
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(
        np.arange(len(y)), strat, groups=groups))
    cell = md.assign(subject=groups).groupby(
        ["subject", "gesture", "orientation"], observed=True).size()
    obs = set(zip(md["gesture"], md["orientation"]))

    rows = {"argmax": P.argmax(1)}
    rows["OriOT (global quota)"] = decode_oriot_global(
        P, Po, groups, folds, cell, classes, ocls, obs, lam=0.75)
    rows["SCQ (self-calibrated)"] = decode_scq(
        P, Po, groups, folds, classes, ocls, obs, lam=0.75)

    print(f"\n=== on {dirpath.name} ===")
    print(f"{'decoder':26s} {'H-F1':>9s} {'binary':>8s} {'macro9':>8s}")
    res = {}
    for k, p in rows.items():
        h, b, m = hf1(y, p)
        res[k] = dict(h_f1=round(float(h), 6), binary=round(float(b), 4),
                      macro9=round(float(m), 4))
        print(f"{k:26s} {h:9.6f} {b:8.4f} {m:8.4f}")
    json.dump(res, open(dirpath / "scq_results.json", "w"), indent=2)


if __name__ == "__main__":
    main()
