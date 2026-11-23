# -*- coding: utf-8 -*-
"""
Stage 2j - does the architecturally heterogeneous member (TemporalTransformer)
actually raise the stage2g ensemble ceiling?

stage2g best (no tf):  H-F1 = 0.8746
  weights: cnn_hier 0.4 / m43 0.2 / m44 0.1 / gbt_s 0.3

tf42 full 5-fold OOF:  H-F1 = 0.8352, IMU-only = 0.7633
  agreement with the CNN family = 0.7921 (the 3 CNN seeds agree at ~0.880)

Single model is weaker than the CNNs (0.8352 vs 0.8539), so the only question is
whether its decorrelated errors outweigh its weaker decision surface.  Two tests:
  (A) add tf on top of the frozen stage2g optimum, scan the weight
  (B) full re-search over all five members including tf, coarse->fine grid
  (C) per-fold breakdown, to see whether the gain (if any) is fold-uniform
"""
import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

import stage2g_final_ensemble as PC
import stage2f_champion as FC

OUT = FC.OUT          # outputs/stage2c (all CNN/transformer OOF live here)
E_OUT = FC.OUT.parent / "stage2e"
classes = json.load(open(OUT / "tf42_classes.json"))
K = len(classes)
y = np.load(OUT / "tf42_y.npy")
groups = np.load(OUT / "tf42_groups.npy", allow_pickle=True).astype(str)
yt = [classes[i] for i in y]
TARGET_GESTURES = FC.TARGET_GESTURES

hf1 = PC.make_fast_hf1(classes)

MEMBERS = {
    "cnn_hier":  "cnn_hier_oof_full.npy",
    "public_cnn": "public_cnn_oof_full.npy",
    "m42": "m42_oof_full.npy",
    "m43": "m43_oof_full.npy",
    "m44": "m44_oof_full.npy",
    "gbt_s":  "gbt_slevel_oof.npy",
    "tf42":   "tf42_oof_full.npy",
}
P = {}
for k, f in MEMBERS.items():
    if f is None:
        cand = list(OUT.glob("*gbt*oof_full*.npy")) + list(OUT.glob("slevel*oof*.npy"))
        print("gbt candidates:", [c.name for c in cand])
        if not cand:
            continue
        f = cand[0].name
    p = OUT / f
    if not p.exists():
        p = E_OUT / f
    if not p.exists():
        print("  MISSING", k, f); continue
    P[k] = np.load(p)
    print(f"  loaded {k:11s} <- {p}")
keys = [k for k in MEMBERS if k in P]
print("members:", keys)
for k in keys:
    print(f"  {k:11s} H-F1={hf1(y, P[k].argmax(1))[0]:.4f}")


def blend(ws):
    out = np.zeros_like(next(iter(P.values())))
    tot = 0.0
    for k, w in ws.items():
        if w > 0:
            out += w * P[k]; tot += w
    return out / max(tot, 1e-9)


def score(ws):
    return hf1(y, blend(ws).argmax(1))[0]


BASE = {"cnn_hier": 0.4, "m43": 0.2, "m44": 0.1, "gbt_s": 0.3}
BASE = {k: v for k, v in BASE.items() if k in P}
if "tf42" in P:
    for k in BASE:
        BASE[k] *= 0.8
    BASE["tf42"] = 0.2
print("\n=== (A) add tf on top of the stage2g optimum (rescaled) ===")
print(f"  baseline (no tf)                -> {hf1(y, blend({k: v / sum(BASE.values()) for k, v in BASE.items() if k != 'tf42'}).argmax(1))[0]:.4f}")
best_a, best_wa = -1, None
for wt in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
    ws = {k: v * (1 - wt) for k, v in BASE.items() if k != "tf42"}
    if wt > 0:
        ws["tf42"] = wt
    h = score(ws)
    print(f"  tf_weight={wt:.2f} -> H-F1={h:.4f}")
    if h > best_a:
        best_a, best_wa = h, ws

print("\n=== (B) full grid re-search including tf (step 0.1) ===")
grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
best_b, best_wb = -1, None
for combo in itertools.product(grid, repeat=len(keys)):
    s = sum(combo)
    if abs(s - 1.0) > 1e-6:
        continue
    ws = dict(zip(keys, combo))
    if ws.get("tf42", 0) == 0:
        continue
    h = hf1(y, blend(ws).argmax(1))[0]
    if h > best_b:
        best_b, best_wb = h, ws
print(f"  best = {best_b:.4f}  weights = "
      + str({k: v for k, v in best_wb.items() if v > 0}))

# include the tf-free optimum for a fair comparison
best_nt, best_wnt = -1, None
for combo in itertools.product(grid, repeat=len(keys)):
    s = sum(combo)
    if abs(s - 1.0) > 1e-6:
        continue
    ws = dict(zip(keys, combo))
    if ws.get("tf42", 0) > 0:
        continue
    h = hf1(y, blend(ws).argmax(1))[0]
    if h > best_nt:
        best_nt, best_wnt = h, ws
print(f"  best WITHOUT tf = {best_nt:.4f}  weights = "
      + str({k: v for k, v in best_wnt.items() if v > 0}))
print(f"  => gain from adding tf = {best_b - best_nt:+.4f}")

if best_b > best_nt:
    FINAL = best_wb
else:
    FINAL = best_wnt
Pf = blend(FINAL)
pred = Pf.argmax(1)
h, b, m, _ = hf1(y, pred)
m18 = f1_score(y, pred, average="macro")
acc = accuracy_score(y, pred)
print(f"\n[FINAL] H-F1={h:.4f} bin={b:.4f} macro9={m:.4f} "
      f"macro18={m18:.4f} acc={acc:.4f}")

# per-class F1 + per-fold
print("\nper-class F1:")
f1c = f1_score(y, pred, average=None, labels=range(K))
for c, v in zip(classes, f1c):
    print(f"  {c:22s} {v:.4f}")

from sklearn.model_selection import StratifiedGroupKFold
strat = np.array([1 if c in TARGET_GESTURES else 0 for c in
                  [classes[i] for i in y]])
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
print("\nper-fold H-F1:")
fs = []
for i, (_, va) in enumerate(sgkf.split(np.arange(len(y)), strat, groups=groups)):
    v = hf1(y[va], pred[va])[0]; fs.append(v)
    print(f"  fold {i}: {v:.4f}")
print(f"  mean={np.mean(fs):.4f} std={np.std(fs):.4f}")

np.save(OUT / "tf42_blend_oof.npy", Pf)
json.dump(dict(final_weights={k: v for k, v in FINAL.items() if v > 0},
               h_f1=round(float(h), 4), binary_f1=round(float(b), 4),
               macro9=round(float(m), 4), macro18=round(float(m18), 4),
               acc=round(float(acc), 4),
               per_class_f1={c: round(float(v), 4) for c, v in zip(classes, f1c)},
               per_fold=[round(float(v), 4) for v in fs],
               best_with_tf=round(float(best_b), 4),
               best_without_tf=round(float(best_nt), 4),
               gain_from_tf=round(float(best_b - best_nt), 4)),
          open(OUT / "tf42_ensemble_metrics.json", "w"), indent=2)
