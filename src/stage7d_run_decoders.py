# -*- coding: utf-8 -*-
"""Run the novel decoders on a given posterior directory (stage7 or stage7c)."""
import json, sys, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd

# reuse stage7b's decoder functions
spec = importlib.util.spec_from_file_location(
    "d7b", r"E:/cmi-detect/src/stage7b_decoders.py")
d7b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d7b)

ROOT = Path("E:/cmi-detect")
dirpath = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs/stage7c"

def main():
    meta = json.load(open(dirpath / "meta.json"))
    classes = meta["classes"]; target = meta["target"]
    ori_classes = meta["ori_classes"]
    y = np.load(dirpath / "y.npy")
    groups = np.load(dirpath / "groups.npy", allow_pickle=True).astype(str)
    P = np.load(dirpath / "P_ens.npy")
    Po = np.load(dirpath / "Po.npy")
    meta_df = pd.read_csv(dirpath / "meta.csv", index_col=0)
    hf1 = d7b.make_hf1(classes, target)
    from sklearn.model_selection import StratifiedGroupKFold
    strat = np.array([1 if classes[i] in target else 0 for i in y])
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True,
                                      random_state=42).split(
                                          np.arange(len(y)), strat, groups=groups))
    cell = meta_df.assign(subject=groups).groupby(
        ["subject", "gesture", "orientation"], observed=True).size()

    def ori_decode(Po_use, lam):
        pred = P.argmax(1).copy()
        all_rows = np.arange(len(groups))
        for _, va in folds:
            tr = np.setdiff1d(all_rows, va)
            pq = d7b.pair_quota(cell, set(groups[tr]), len(set(groups[tr])))
            for s in np.unique(groups[va]):
                idx = np.intersect1d(np.where(groups == s)[0], va)
                n = len(idx)
                if n < 2: continue
                keys = sorted(pq); base = np.array([pq[k] for k in keys], float)
                q = d7b.scale_quota(base, n)
                o2i = {c: i for i, c in enumerate(ori_classes)}
                g2i = {c: i for i, c in enumerate(classes)}
                gs = np.repeat(np.array([g2i[k[0]] for k in keys]), q)
                os_ = np.repeat(np.array([o2i[k[1]] for k in keys]), q)
                if len(gs) != n: continue
                lab, _ = d7b.joint_assign(P, Po_use, idx, gs, os_, lam)
                pred[idx] = lab
        return pred

    rows = {"D0 argmax": P.argmax(1)}
    best_lam = 0.75
    rows["D2 OriOT"] = ori_decode(Po, best_lam)
    rows["N1 IFD"] = d7b.ifd_decode(P, Po, groups, folds, cell, ori_classes,
                                    classes, lam=best_lam, K=6, iters=3)
    rows["N3 MAC"] = d7b.mac_decode(P, Po, groups, folds, cell, ori_classes,
                                    classes, lam=best_lam, mu=0.5)

    print(f"\n=== decoders on {dirpath.name} ===")
    print(f"{'decoder':14s} {'H-F1':>9s} {'binary':>8s} {'macro9':>8s}")
    res = {}
    for k, p in rows.items():
        h, b, m, _ = hf1(y, p)
        res[k] = dict(h_f1=round(float(h), 6), binary=round(float(b), 4),
                      macro9=round(float(m), 4))
        print(f"{k:14s} {h:9.6f} {b:8.4f} {m:8.4f}")
    json.dump(res, open(dirpath / "decoder_results.json", "w"), indent=2)

if __name__ == "__main__":
    main()
