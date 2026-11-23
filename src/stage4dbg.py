import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "E:/cmi-detect")
import stage2f_champion as FC, stage2g_final_ensemble as SG, stage3g_tuned as S3

P, classes, y, groups = S3.load()
print("n=", len(y), "n_subj=", len(np.unique(groups)))
cnt = pd.DataFrame({"g": groups, "c": y}).groupby(["g","c"], observed=True).size().rename("n").reset_index()
mean = cnt.groupby("c", observed=True)["n"].mean()
print("mean per class:")
for i,c in enumerate(classes):
    print(f"  {i:2d} {c[:40]:42s} mean={mean.get(i,0):.3f}")
base_q = np.array([8 if mean.get(c,0)>7 else (6 if mean.get(c,0)>3 else 2) for c in range(len(classes))], dtype=np.int64)
print("base_q", base_q.tolist(), "sum", base_q.sum())

# per-subject true counts for 3 subjects
for s in list(np.unique(groups))[:3]:
    m = groups==s
    true = np.bincount(y[m], minlength=len(classes))
    print(f"\nsubj {s} N={m.sum()}")
    print("  true:", true.tolist())
    print("  base:", base_q.tolist())
    print("  diff:", (true-base_q).tolist(), "L1=", np.abs(true-base_q).sum())

# how many (subject,gesture) cells have which count
print("\ncell count distribution:")
print(cnt.groupby("n").size())

# check: does GroupKFold keep subjects whole?
from sklearn.model_selection import StratifiedGroupKFold
strat = np.array([1 if classes[i] in FC.TARGET_GESTURES else 0 for i in y])
folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(np.arange(len(y)), strat, groups=groups))
for f,(tr,va) in enumerate(folds):
    inter = set(groups[tr]) & set(groups[va])
    print(f"fold {f}: |tr|={len(tr)} |va|={len(va)} shared subjects={len(inter)}")

# N seen inside solve
for f,(tr,va) in enumerate(folds):
    Ns = [int(((groups==s)&np.isin(np.arange(len(y)),va)).sum()) for s in np.unique(groups[va])]
    print(f"fold {f}: n_subj_va={len(Ns)} N min/med/max={min(Ns)}/{int(np.median(Ns))}/{max(Ns)}")
