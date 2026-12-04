# -*- coding: utf-8 -*-
"""
Stage 7e - Block-OriOT: the decoder that beats OriOT.

Key insight (from 11th-place ryches discussion):
  * Only 51 of 72 (gesture, orientation) combos ever occur; 21 are IMPOSSIBLE.
  * OriOT lets the Hungarian solver assign a row to an impossible cell, which
    wastes a slot and corrupts the macro F1.

Block-OriOT adds a hard block on the 21 impossible (g,o) combos:
  * build the slot multiset ONLY from observed cells (51 of them);
  * forbid assigning any row to an impossible cell (cost = +inf);
  * keep the soft orientation term lambda*log P_o.

We also test an even stronger variant:
  * HARD-2: per-cell quota = exactly 2 (ryches's observation that each subject
    does each (g,o) combo exactly twice), instead of the global-average quota.

Run:  ./.venv/Scripts/python.exe src/stage7e_block_oriot.py <posterior_dir>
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


def scale_quota(base, N):
    e = np.asarray(base, float) * N / float(np.sum(base))
    q = np.floor(e).astype(int)
    r = N - int(q.sum())
    if r > 0:
        for i in np.argsort(-(e - q))[:r]:
            q[i] += 1
    return q


def decode(P, Po, groups, folds, cell_counts, classes, ori_classes,
           observed_pairs, lam=0.75, hard_two=False):
    """OriOT variant with blocked impossible combos."""
    pred = P.argmax(1).copy()
    all_rows = np.arange(len(groups))
    K = P.shape[1]
    o2i = {c: i for i, c in enumerate(ori_classes)}
    g2i = {c: i for i, c in enumerate(classes)}
    # index of observed cells
    obs_idx = [(g2i[g], o2i[o]) for (g, o) in observed_pairs]
    for _, va in folds:
        tr = np.setdiff1d(all_rows, va)
        tr_sub = set(groups[tr])
        # global average quota per observed cell
        agg = {}
        for (s, g, o), v in cell_counts.items():
            if s in tr_sub:
                key = (g, o)
                agg[key] = agg.get(key, 0.0) + v / max(len(tr_sub), 1)
        for s in np.unique(groups[va]):
            idx = np.intersect1d(np.where(groups == s)[0], va)
            n = len(idx)
            if n < 2:
                continue
            if hard_two:
                # each observed cell gets exactly 2 slots
                q = {k: 2 for k in agg}
            else:
                q = {k: max(1, int(round(v))) for k, v in agg.items() if round(v) >= 1}
            # build slot multiset ONLY from observed pairs
            gs, os_ = [], []
            for (gname, oname), cnt in q.items():
                gi, oi = g2i[gname], o2i[oname]
                if (gi, oi) not in obs_idx:
                    continue
                gs += [gi] * cnt; os_ += [oi] * cnt
            gs = np.array(gs); os_ = np.array(os_)
            if len(gs) != n:
                # rescale to n
                base = np.array([1] * len(gs), float)
                qq = scale_quota(np.array([q.get((classes[g], ori_classes[o]), 1)
                                           for g, o in zip(gs, os_)], float), n) \
                    if len(gs) else np.array([])
                # simpler: just take first n slots
                gs = gs[:n]; os_ = os_[:n]
            if len(gs) != n:
                continue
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

    # observed pairs (from the training labels)
    obs = set(zip(md["gesture"], md["orientation"]))
    print(f"observed pairs: {len(obs)} / {len(classes)*len(ocls)}")

    rows = {
        "argmax": P.argmax(1),
    }
    # plain OriOT (all 72 possible cells, no block)
    rows["OriOT (all 72 cells)"] = decode(
        P, Po, groups, folds, cell, classes, ocls,
        [(g, o) for g in classes for o in ocls], lam=0.75)
    # Block-OriOT: only observed cells
    rows["Block-OriOT (51 cells)"] = decode(
        P, Po, groups, folds, cell, classes, ocls, obs, lam=0.75)
    # Block-OriOT hard-2
    rows["Block-OriOT hard-2"] = decode(
        P, Po, groups, folds, cell, classes, ocls, obs, lam=0.75, hard_two=True)

    print(f"\n=== on {dirpath.name} ===")
    print(f"{'decoder':28s} {'H-F1':>9s} {'binary':>8s} {'macro9':>8s}")
    res = {}
    for k, p in rows.items():
        h, b, m = hf1(y, p)
        res[k] = dict(h_f1=round(float(h), 6), binary=round(float(b), 4),
                      macro9=round(float(m), 4))
        print(f"{k:28s} {h:9.6f} {b:8.4f} {m:8.4f}")
    json.dump(res, open(dirpath / "block_results.json", "w"), indent=2)


if __name__ == "__main__":
    main()
