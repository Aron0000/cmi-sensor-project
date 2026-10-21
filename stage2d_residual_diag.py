# -*- coding: utf-8 -*-
"""
Residual-error diagnosis on the current best ensemble (stage2c 3-way blend),
used to ground the improvement roadmap in measured evidence rather than guesses.

Outputs: outputs/stage2c/residual_diagnosis.json + a printed report
Run: ./.venv/Scripts/python.exe stage2d_residual_diag.py
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score, confusion_matrix

ROOT = Path("E:/cmi-detect")
OUT = ROOT / "outputs/stage2c"
S1 = ROOT / "outputs/stage1"
BAD = ["SUBJ_045235", "SUBJ_019262"]
TARGET = ["Above ear - pull hair", "Cheek - pinch skin", "Eyebrow - pull hair",
          "Eyelash - pull hair", "Forehead - pull hairline", "Forehead - scratch",
          "Neck - pinch skin", "Neck - scratch"]

classes = json.load(open(OUT / "public_cnn_classes.json", encoding="utf-8"))
K = len(classes)
y = np.load(OUT / "public_cnn_y.npy")
groups = np.load(OUT / "public_cnn_groups.npy", allow_pickle=True).astype(str)
P = np.load(OUT / "ensemble_oof_full.npy")
P_imu = np.load(OUT / "cnn_hier_oof_imu.npy")
pred = P.argmax(1)

idx = pd.read_csv(S1 / "train_sequence_index.csv")
sub = idx.loc[~idx["subject"].astype(str).isin(BAD)].reset_index(drop=True)
assert len(sub) == len(y)
demo = pd.read_csv(ROOT / "cmi-detect-behavior-with-sensor-data/train_demographics.csv")
hand = dict(zip(demo["subject"], demo["handedness"]))
tmask = np.array([c in TARGET for c in classes])
diag = {}

# ---- 1. residual confusion pairs -------------------------------------------
cm = confusion_matrix(y, pred, labels=range(K))
np.fill_diagonal(cm, 0)
pairs = []
for a in range(K):
    for b in range(K):
        if cm[a, b] > 0:
            pairs.append((int(cm[a, b]), classes[a], classes[b]))
pairs.sort(reverse=True)
diag["top_residual_confusions"] = [
    {"n": n, "true": t, "pred": p} for n, t, p in pairs[:15]]
n_err = int((y != pred).sum())
diag["n_errors"] = n_err
diag["error_rate"] = round(n_err / len(y), 4)
bfrb_err = sum(cm[a, b] for a in range(K) if tmask[a] for b in range(K) if tmask[b])
diag["errors_bfrb_to_bfrb"] = int(bfrb_err)
diag["errors_bfrb_to_nontarget"] = int(sum(cm[a, b] for a in range(K) if tmask[a]
                                            for b in range(K) if not tmask[b]))
diag["errors_nontarget_to_bfrb"] = int(sum(cm[a, b] for a in range(K) if not tmask[a]
                                            for b in range(K) if tmask[b]))
diag["errors_nontarget_to_nontarget"] = int(sum(cm[a, b] for a in range(K)
                                                if not tmask[a] for b in range(K)
                                                if not tmask[b]))
print(f"\n=== 1. residual error structure (n_err={n_err}, {n_err/len(y)*100:.2f}%) ===")
for n, t, p in pairs[:10]:
    print(f"   {n:4d}  {t:38s} -> {p}")
print(f"   BFRB->BFRB {diag['errors_bfrb_to_bfrb']} | "
      f"BFRB->NT {diag['errors_bfrb_to_nontarget']} | "
      f"NT->BFRB {diag['errors_nontarget_to_bfrb']} | "
      f"NT->NT {diag['errors_nontarget_to_nontarget']}")

# ---- 2. per-class F1 + how much headroom each class carries ---------------
per = f1_score(y, pred, average=None)
cnt = np.bincount(y, minlength=K)
diag["per_class"] = {classes[i]: {"f1": round(float(per[i]), 4),
                                 "n": int(cnt[i]),
                                 "is_target": bool(tmask[i])} for i in range(K)}
print("\n=== 2. per-class F1 (sorted, weakest first) ===")
for i in np.argsort(per):
    print(f"   {classes[i]:38s} F1={per[i]:.4f}  n={cnt[i]:4d}  "
          f"{'BFRB' if tmask[i] else 'NT'}")
diag["bfrb8_macro_f1"] = round(float(per[tmask].mean()), 4)
diag["nt10_macro_f1"] = round(float(per[~tmask].mean()), 4)
# how much H-F1 would improve if one class were fixed
marg = (per[tmask] - per[tmask].mean()) / 9.0 * 0.5
diag["bfrb8_headroom_contrib"] = {classes[i]: round(float(marg[j]), 5)
                                  for j, i in enumerate(np.where(tmask)[0])}

# ---- 3. per-subject difficulty -------------------------------------------
rows = []
for s in sorted(set(groups)):
    m = groups == s
    acc = float((pred[m] == y[m]).mean())
    hb = float(f1_score(np.isin(y[m], np.where(tmask)[0]),
                        np.isin(pred[m], np.where(tmask)[0]),
                        pos_label=True, zero_division=0))
    per_c = f1_score(y[m], pred[m], average=None, labels=range(K), zero_division=0)
    rows.append(dict(subject=s, n=int(m.sum()), acc=round(acc, 4), bin_f1=round(hb, 4),
                     macro18=round(float(per_c.mean()), 4),
                     tof_frac=round(float(sub.loc[m, "tof_fully_absent_frac"].mean()), 4),
                     handed=hand.get(s, -1)))
ps = pd.DataFrame(rows).sort_values("acc")
ps.to_csv(OUT / "residual_per_subject.csv", index=False)
diag["per_subject_acc"] = dict(min=round(float(ps.acc.min()), 4),
                               p25=round(float(ps.acc.quantile(.25)), 4),
                               median=round(float(ps.acc.median()), 4),
                               p75=round(float(ps.acc.quantile(.75)), 4),
                               max=round(float(ps.acc.max()), 4),
                               std=round(float(ps.acc.std()), 4))
diag["worst_subjects"] = ps.head(8).to_dict("records")
print("\n=== 3. per-subject accuracy spread ===")
print(f"   min {ps.acc.min():.4f} | p25 {ps.acc.quantile(.25):.4f} | "
      f"med {ps.acc.median():.4f} | p75 {ps.acc.quantile(.75):.4f} | "
      f"max {ps.acc.max():.4f} | std {ps.acc.std():.4f}")
print(ps.head(8)[["subject", "n", "acc", "macro18", "tof_frac", "handed"]]
      .to_string(index=False))

# ---- 4. ToF contribution (clean, same weights, ToF/THM channels zeroed) ---
from stage2c_ensemble import make_fast_hf1
_hf1 = make_fast_hf1(classes)
pi = P_imu.argmax(1)
h_full, _, _, _ = _hf1(y, P.argmax(1))
h_imu, _, _, _ = _hf1(y, pi)
diag["tof_value"] = dict(
    note="same CNN#2 weights; ToF/THM channels zeroed at inference",
    cnn2_full_h_f1=round(float(h_full), 4),
    cnn2_imu_only_h_f1=round(float(h_imu), 4),
    delta=round(float(h_full - h_imu), 4),
    public_imu_only_reference=0.8336)
print("\n=== 4. modality value (CNN#2 weights, ToF/THM zeroed) ===")
print(f"   full H-F1 {h_full:.4f} vs IMU-only H-F1 {h_imu:.4f} "
      f"(delta {h_full-h_imu:+.4f}); public IMU-only ref 0.8336")

# ---- 5. sequence length ---------------------------------------------------
ln = sub["n_rows"].to_numpy()
qs = pd.qcut(ln, 4, labels=False, duplicates="drop")
bl = {}
for b in range(int(qs.max()) + 1):
    m = qs == b
    bl[f"Q{b+1}[{int(ln[m].min())}-{int(ln[m].max())}]"] = dict(
        n=int(m.sum()), acc=round(float((pred[m] == y[m]).mean()), 4),
        macro18=round(float(f1_score(y[m], pred[m], average="macro")), 4))
diag["length_buckets"] = bl
print("\n=== 5. sequence length buckets ===")
for k, v in bl.items():
    print(f"   {k:14s} n={v['n']:5d} acc={v['acc']:.4f} macro18={v['macro18']:.4f}")

# ---- 6. handedness --------------------------------------------------------
hl = {}
for h, name in [(1, "right"), (0, "left")]:
    m = np.array([hand.get(s, -1) == h for s in groups])
    if m.sum():
        hl[name] = dict(n=int(m.sum()), acc=round(float((pred[m] == y[m]).mean()), 4),
                        macro18=round(float(f1_score(y[m], pred[m], average="macro")), 4))
diag["handedness"] = hl
print("\n=== 6. handedness ===")
for k, v in hl.items():
    print(f"   {k:6s} n={v['n']:5d} acc={v['acc']:.4f} macro18={v['macro18']:.4f}")

# ---- 7. confidence / abstention ------------------------------------------
conf = P.max(1)
corr = (pred == y)
diag["confidence"] = {}
for lo, hi in [(0, .5), (.5, .7), (.7, .85), (.85, .95), (.95, 1.01)]:
    m = (conf >= lo) & (conf < hi)
    if m.sum():
        diag["confidence"][f"{lo}-{hi}"] = dict(
            n=int(m.sum()), acc=round(float(corr[m].mean()), 4),
            coverage=round(float(m.mean()), 4))
print("\n=== 7. confidence calibration (abstention potential) ===")
for k, v in diag["confidence"].items():
    print(f"   p_true in [{k:9s}] n={v['n']:5d} coverage={v['coverage']:.3f} "
          f"acc={v['acc']:.4f}")

json.dump(diag, open(OUT / "residual_diagnosis.json", "w"), indent=2, ensure_ascii=False)
print("\nsaved -> outputs/stage2c/residual_diagnosis.json, residual_per_subject.csv")
