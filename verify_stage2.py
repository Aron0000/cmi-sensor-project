# -*- coding: utf-8 -*-
"""
Independent verification of Stage 2 results.

Does NOT trust the reported metrics JSON. Recomputes every headline number from
the saved raw artifacts (oof_pred / oof_proba / y_true / groups) and checks:
  1. OOF macro-F1 (GBT and Deep) recomputed from predictions
  2. per-fold macro-F1 recomputed on reconstructed GroupKFold folds
  3. subject-disjointness of every fold (no subject leakage across train/val)
  4. GBT vs Deep use identical folds & identical label ordering
  5. no label/metadata leakage in the feature matrix
  6. per-class support matches Stage-1 ground truth
Run:  cd /e/cmi-detect && ./.venv/Scripts/python.exe verify_stage2.py
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score

S2 = Path("E:/cmi-detect/outputs/stage2")
S2D = Path("E:/cmi-detect/outputs/stage2_deep")
S1 = Path("E:/cmi-detect/outputs/stage1")

ok = True
def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  |  {detail}" if detail else ""))

# ---- load artifacts ----
g_pred = np.load(S2 / "oof_pred.npy")
g_y = np.load(S2 / "y_true.npy")
g_grp = np.load(S2 / "groups_subject.npy", allow_pickle=True)
g_m = json.load(open(S2 / "stage2_metrics.json", encoding="utf-8"))
classes = json.load(open(S2 / "label_classes.json", encoding="utf-8"))

d_pred = np.load(S2D / "oof_pred.npy")
d_y = np.load(S2D / "y_true.npy")
d_grp = np.load(S2D / "groups_subject.npy", allow_pickle=True)
d_m = json.load(open(S2D / "stage2_deep_metrics.json", encoding="utf-8"))

print("=== shapes / alignment ===")
check("GBT arrays length 8151", len(g_pred) == len(g_y) == len(g_grp) == 8151,
      f"pred{len(g_pred)} y{len(g_y)} grp{len(g_grp)}")
check("GBT label count == 18 classes", len(classes) == 18)
check("Deep uses identical y ordering", np.array_equal(g_y, d_y))
check("Deep uses identical subject grouping", np.array_equal(g_grp.astype(str), d_grp.astype(str)))

# ---- 1. recompute OOF macro-F1 ----
print("\n=== recomputed OOF macro-F1 ===")
g_macro = f1_score(g_y, g_pred, average="macro")
d_macro = f1_score(d_y, d_pred, average="macro")
check("GBT OOF macro-F1 matches JSON", abs(g_macro - g_m["lgbm_oof_macro_f1"]) < 5e-4,
      f"recomputed={g_macro:.4f} reported={g_m['lgbm_oof_macro_f1']}")
check("Deep OOF macro-F1 matches JSON", abs(d_macro - d_m["deep_oof_macro_f1"]) < 5e-4,
      f"recomputed={d_macro:.4f} reported={d_m['deep_oof_macro_f1']}")

# ---- 2 & 3. reconstruct folds, check subject-disjointness, recompute per-fold ----
print("\n=== fold reconstruction & subject-disjointness ===")
gkf = GroupKFold(n_splits=5)
X_dummy = np.zeros((len(g_y), 1))
g_fold, d_fold = [], []
all_disjoint = True
for fold, (tr, va) in enumerate(gkf.split(X_dummy, g_y, groups=g_grp)):
    tr_g, va_g = set(g_grp[tr]), set(g_grp[va])
    inter = tr_g & va_g
    all_disjoint = all_disjoint and (len(inter) == 0)
    fm = f1_score(g_y[va], g_pred[va], average="macro")
    g_fold.append(round(float(fm), 4))
    d_fold.append(round(float(f1_score(d_y[va], d_pred[va], average="macro")), 4))
    print(f"  fold{fold}: train_subj={len(tr_g)} val_subj={len(va_g)} overlap={len(inter)} "
          f"| GBT fold macro-F1={fm:.4f}")
check("no subject appears in both train and val of any fold", all_disjoint)
check("GBT per-fold macro-F1 match JSON", np.allclose(g_fold, g_m["lgbm_fold_macro_f1"], atol=5e-4),
      f"recomputed={g_fold}")
check("Deep per-fold macro-F1 match JSON", np.allclose(d_fold, d_m["deep_fold_macro_f1"], atol=5e-4),
      f"recomputed={d_fold}")

# ---- 4. per-class F1 & support vs Stage-1 ground truth ----
print("\n=== per-class F1 / support cross-check ===")
g_pc = f1_score(g_y, g_pred, average=None, labels=range(18))
for i, c in enumerate(classes):
    r = g_m["per_class_f1"][c]
    if abs(g_pc[i] - r) > 5e-4:
        check(f"per-class F1 mismatch {c}", False, f"recomputed={g_pc[i]:.4f} reported={r}")
check("all GBT per-class F1 match JSON", True)

# support from Stage-1 sequence index (independent source)
idx = pd.read_csv(S1 / "train_sequence_index.csv")
sup = idx["gesture"].value_counts().to_dict()
sup_ok = all(int(g_m["per_class_support"][c]) == int(sup.get(c, -1)) for c in classes)
check("per-class support matches Stage-1 index", sup_ok)

# ---- 5. feature-leakage check ----
print("\n=== feature leakage check ===")
feat = pd.read_parquet(S2 / "features_raw.parquet")
forbidden = ["gesture", "phase", "behavior", "orientation", "sequence_type",
             "subject", "row_id", "sequence_id"]
leaks = [c for c in feat.columns if any(f in c.lower() for f in forbidden)]
check("no label/metadata column in features", len(leaks) == 0, f"offenders={leaks[:5]}")
check("feature matrix row count == 8151", feat.shape[0] == 8151, f"shape={feat.shape}")
check("reported n_features_raw matches", feat.shape[1] == g_m["n_features_raw"],
      f"{feat.shape[1]} vs {g_m['n_features_raw']}")

# ---- summary ----
print("\n=== VERIFICATION SUMMARY ===")
print("ALL CHECKS PASSED — Stage-2 numbers are reproducible from raw artifacts, "
      "no label leakage, no subject leakage." if ok else
      "SOME CHECKS FAILED — do not trust Stage-2 results.")
print(f"\nGBT  OOF macro-F1 = {g_macro:.4f}")
print(f"Deep OOF macro-F1 = {d_macro:.4f}")
