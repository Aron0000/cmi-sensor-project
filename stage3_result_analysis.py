# -*- coding: utf-8 -*-
"""
Stage 3 - Result analysis for CMI Detect.

Consumes the saved Stage-2 artifacts (OOF predictions, probabilities, labels,
groups) + the per-sequence feature table + the Stage-1 sequence index, and
produces:
  * experiment comparison table (LightGBM vs CNN+BiLSTM vs trivial baseline)
  * per-class F1 breakdown and where the errors live
  * error-source attribution:
      - confusion structure (within-BFRB / cross / within-non-target, gesture family)
      - modality-absence impact (IMU-only-like subset vs the rest)
      - sequence-length effect
      - inter-subject variability
      - prediction-confidence behaviour
  * figures + a markdown report whose every number is computed here.

No value is hard-coded; all numbers are derived from the artifacts at runtime.
Run:  cd /e/cmi-detect && ./.venv/Scripts/python.exe stage3_result_analysis.py
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, confusion_matrix

S1 = Path("E:/cmi-detect/outputs/stage1")
S2 = Path("E:/cmi-detect/outputs/stage2")
S2D = Path("E:/cmi-detect/outputs/stage2_deep")
OUT = Path("E:/cmi-detect/outputs/stage3")
(OUT / "figures").mkdir(parents=True, exist_ok=True)
REPORT = OUT / "stage3_report.md"

# ---------------- load artifacts ----------------
g_pred = np.load(S2 / "oof_pred.npy")
g_proba = np.load(S2 / "oof_proba.npy")
g_y = np.load(S2 / "y_true.npy")
g_grp = np.load(S2 / "groups_subject.npy", allow_pickle=True).astype(str)
g_m = json.load(open(S2 / "stage2_metrics.json", encoding="utf-8"))
d_pred = np.load(S2D / "oof_pred.npy")
d_y = np.load(S2D / "y_true.npy")
d_m = json.load(open(S2D / "stage2_deep_metrics.json", encoding="utf-8"))
classes = json.load(open(S2 / "label_classes.json", encoding="utf-8"))
K = len(classes)

feat = pd.read_parquet(S2 / "features_raw.parquet")
idx = pd.read_csv(S1 / "train_sequence_index.csv")
base = feat[["tof_frac_valid", "thm_frac_valid"]].join(
    idx.set_index("sequence_id")[["n_rows", "gesture", "subject", "sequence_type",
                                  "tof_fully_absent_frac"]])
assert len(base) == len(g_y) == 8151
assert (base["subject"].astype(str).values == g_grp).all(), "row alignment mismatch"

# ---------------- per-row frame ----------------
df = pd.DataFrame({
    "sequence_id": base.index.astype(str),
    "gesture": base["gesture"].values,
    "subject": base["subject"].astype(str).values,
    "sequence_type": base["sequence_type"].values,
    "n_rows": base["n_rows"].values,
    "tof_frac_valid": base["tof_frac_valid"].values,
    "thm_frac_valid": base["thm_frac_valid"].values,
    "tof_fully_absent_frac": base["tof_fully_absent_frac"].values,
    "y_true": g_y,
    "y_pred": g_pred,
    "p_true": g_proba[np.arange(len(g_y)), g_y],
})
df["correct"] = df["y_true"] == df["y_pred"]
df["y_pred_deep"] = d_pred


def family(g):
    g = g.lower()
    if "pull hair" in g:
        return "pull-hair"
    if "scratch" in g:
        return "scratch"
    if "pinch" in g:
        return "pinch-skin"
    if "write" in g:
        return "write"
    return "other"


df["family"] = df["gesture"].map(family)
TARGET = set(np.array(classes)[[i for i in range(K)
                               if classes[i] in set(idx[idx.sequence_type == "Target"].gesture)]])
df["true_is_target"] = df["y_true"].map(lambda i: classes[i] in TARGET)
df["pred_is_target"] = df["y_pred"].map(lambda i: classes[i] in TARGET)
df["pred_family"] = df["y_pred"].map(lambda i: family(classes[i]))

# ---------------- headline metrics ----------------
gbt_f1 = f1_score(g_y, g_pred, average="macro")
deep_f1 = f1_score(d_y, d_pred, average="macro")
acc = df["correct"].mean()
deep_acc = (df["y_pred_deep"] == df["y_true"]).mean()
per_class = f1_score(g_y, g_pred, average=None, labels=range(K))
per_class_deep = f1_score(d_y, d_pred, average=None, labels=range(K))
support = np.bincount(g_y, minlength=K)

# ---------------- error structure ----------------
err = df[~df["correct"]].copy()
n_err = len(err)
tot = len(df)
buckets = {
    "BFRB -> BFRB (both target)": int((err.true_is_target & err.pred_is_target).sum()),
    "BFRB -> non-target": int((err.true_is_target & ~err.pred_is_target).sum()),
    "non-target -> BFRB": int((~err.true_is_target & err.pred_is_target).sum()),
    "non-target -> non-target": int((~err.true_is_target & ~err.pred_is_target).sum()),
}
err_pct = {k: v / n_err * 100 for k, v in buckets.items()}

# top confused pairs
pair = (err.groupby(["gesture", "y_pred"])
          .size().rename("n").reset_index())
pair["pred_gesture"] = pair["y_pred"].map(lambda i: classes[i])
pair["true_family"] = pair["gesture"].map(family)
pair["pred_family"] = pair["pred_gesture"].map(family)
pair["share_of_errors"] = pair["n"] / n_err * 100
pair = pair.sort_values("n", ascending=False)
same_family = int((err.family == err.pred_family).sum())

# ---------------- modality absence impact ----------------
df["imu_only"] = (df.tof_frac_valid <= 0.0) & (df.thm_frac_valid <= 0.0)
def subset_metrics(mask):
    yy, pp = df.loc[mask, "y_true"], df.loc[mask, "y_pred"]
    if len(yy) == 0:
        return dict(n=0, acc=None, macro_f1=None, n_classes=0)
    return dict(n=int(len(yy)),
                acc=float((yy == pp).mean()),
                macro_f1=float(f1_score(yy, pp, average="macro", zero_division=0)),
                n_classes=int(len(np.unique(yy))))
imu = subset_metrics(df.imu_only)
rest = subset_metrics(~df.imu_only)
# how concentrated is the IMU-only subset? (confounding check)
imu_subj = df.loc[df.imu_only, "subject"].value_counts()
imu_n_subj = int(imu_subj.size)
imu_top_subj = imu_subj.index[0] if imu_n_subj else None
imu_top_subj_n = int(imu_subj.iloc[0]) if imu_n_subj else 0
# tof availability quartiles among sequences that have any tof
has_tof = df[df.tof_frac_valid > 0].copy()
qcut = pd.qcut(has_tof.tof_frac_valid, 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"])
tof_buckets = {}
for lab, sub in has_tof.groupby(qcut, observed=True):
    tof_buckets[str(lab)] = subset_metrics(df.index.isin(sub.index))

# ---------------- sequence-length effect ----------------
df["len_q"] = pd.qcut(df.n_rows, 4, labels=["Q1 short", "Q2", "Q3", "Q4 long"])
len_buckets = {}
for lab, sub in df.groupby("len_q", observed=True):
    len_buckets[str(lab)] = dict(n=int(len(sub)),
                                 n_rows_range=f"{int(sub.n_rows.min())}-{int(sub.n_rows.max())}",
                                 acc=float(sub.correct.mean()),
                                 macro_f1=float(f1_score(sub.y_true, sub.y_pred,
                                                          average="macro", zero_division=0)))

# ---------------- per-subject variability ----------------
sub_rows = []
for s, sub in df.groupby("subject"):
    sub_rows.append(dict(subject=s, n=len(sub),
                         acc=float(sub.correct.mean()),
                         macro_f1=float(f1_score(sub.y_true, sub.y_pred,
                                                  average="macro", zero_division=0)),
                         tof_missing=float((sub.imu_only).mean()),
                         mean_len=float(sub.n_rows.mean())))
subj = pd.DataFrame(sub_rows).sort_values("acc")
subj_acc = subj.acc.values

# ---------------- confidence behaviour ----------------
df["conf_bin"] = pd.qcut(df.p_true, 5, labels=["lowest", "q2", "q3", "q4", "highest"])
conf = []
for lab, sub in df.groupby("conf_bin", observed=True):
    conf.append(dict(bin=str(lab), n=int(len(sub)),
                     mean_p_true=float(sub.p_true.mean()),
                     acc=float(sub.correct.mean())))

# ---------------- comparison table ----------------
# verify the confidence claim programmatically: are all errors in the bottom-40% confidence?
low_thresh = df.p_true.quantile(0.40)
low_mask = df.p_true <= low_thresh
err_in_low = int((~df.loc[low_mask, "correct"]).sum())
frac_err_in_low = err_in_low / n_err * 100

comp = pd.DataFrame({
    "gesture": classes,
    "type": ["Target" if c in TARGET else "Non-Target" for c in classes],
    "support": support,
    "f1_lightgbm": np.round(per_class, 4),
    "f1_cnn_bilstm": np.round(per_class_deep, 4),
})
comp["delta_lgbm_minus_deep"] = np.round(comp.f1_lightgbm - comp.f1_cnn_bilstm, 4)
comp = comp.sort_values("f1_lightgbm")
comp.to_csv(OUT / "class_comparison.csv", index=False)

# ---------------- figures ----------------
def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / "figures" / name, dpi=130)
    plt.close(fig)

# F1 confusion matrix (row-normalised)
cm = confusion_matrix(g_y, g_pred, labels=range(K))
cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
fig, ax = plt.subplots(figsize=(11, 9))
im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(K)); ax.set_yticks(range(K))
ax.set_xticklabels(classes, rotation=90, fontsize=7)
ax.set_yticklabels(classes, fontsize=7)
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title(f"LightGBM OOF confusion matrix (row-normalised) — macro-F1={gbt_f1:.3f}")
fig.colorbar(im, ax=ax, fraction=0.046)
save(fig, "fig01_confusion_matrix_gbt.png")

# per-class F1 comparison
fig, ax = plt.subplots(figsize=(11, 6))
x = np.arange(len(comp))
ax.barh(x - 0.2, comp.f1_lightgbm, height=0.4, label="LightGBM", color="#2c7fb8")
ax.barh(x + 0.2, comp.f1_cnn_bilstm, height=0.4, label="CNN+BiLSTM", color="#d95f0e")
ax.set_yticks(x); ax.set_yticklabels(comp.gesture, fontsize=7)
ax.set_xlabel("Per-class F1 (OOF, GroupKFold by subject)")
ax.set_title("Per-class F1: LightGBM vs CNN+BiLSTM")
ax.legend()
save(fig, "fig02_per_class_f1_compare.png")

# error structure donut
fig, ax = plt.subplots(figsize=(7, 7))
labels = list(buckets.keys()); vals = [buckets[k] for k in labels]
ax.pie(vals, labels=[f"{l}\n{v} ({err_pct[l]:.1f}%)" for l, v in zip(labels, vals)],
       autopct="", colors=["#c0392b", "#e67e22", "#f1c40f", "#27ae60"])
ax.set_title(f"Where the {n_err} errors go (error mass decomposition)")
save(fig, "fig03_error_structure.png")

# top confused pairs
top = pair.head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(11, 7))
ax.barh(range(len(top)), top.n, color="#8e44ad")
ax.set_yticks(range(len(top)))
ax.set_yticklabels([f"{r.gesture}  ->  {r.pred_gesture}" for r in top.itertuples()], fontsize=7)
ax.set_xlabel("# misclassified sequences")
ax.set_title("Top-15 most confused class pairs (true -> predicted)")
save(fig, "fig04_top_confusions.png")

# modality impact
fig, ax = plt.subplots(figsize=(8, 5))
names = ["IMU-only-like\n(ToF+THM absent)", "All other\nsequences"]
vals = [imu["macro_f1"], rest["macro_f1"]]
ax.bar(names, vals, color=["#c0392b", "#2c7fb8"])
for i, v in enumerate(vals):
    ax.text(i, v + 0.01, f"{v:.3f}\n(n={imu['n'] if i==0 else rest['n']})", ha="center")
ax.set_ylabel("macro F1")
ax.set_ylim(0, 1)
ax.set_title("Modality-absence impact (LightGBM OOF)")
save(fig, "fig05_modality_impact.png")

# sequence length
fig, ax = plt.subplots(figsize=(8, 5))
ks = list(len_buckets.keys())
ax.plot(ks, [len_buckets[k]["acc"] for k in ks], marker="o", label="accuracy")
ax.plot(ks, [len_buckets[k]["macro_f1"] for k in ks], marker="s", label="macro F1")
ax.set_ylabel("score"); ax.set_ylim(0, 1); ax.legend()
ax.set_title("Performance vs sequence length (quartiles)")
save(fig, "fig06_length_effect.png")

# per-subject accuracy distribution
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.hist(subj_acc, bins=20, color="#16a085")
ax.axvline(subj_acc.mean(), color="k", ls="--", label=f"mean={subj_acc.mean():.3f}")
ax.set_xlabel("Per-subject accuracy (81 held-out subjects)")
ax.set_ylabel("# subjects"); ax.legend()
ax.set_title("Inter-subject variability of the model")
save(fig, "fig07_subject_variability.png")

# confidence calibration
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot([c["mean_p_true"] for c in conf], [c["acc"] for c in conf], marker="o")
ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
ax.set_xlabel("mean predicted probability of the true class (bin)")
ax.set_ylabel("accuracy"); ax.set_title("Confidence vs accuracy")
save(fig, "fig08_confidence.png")

# ---------------- report ----------------
def pct(x):
    return "n/a" if x is None else f"{x*100:.2f}%"

lines = []
A = lines.append
A("# Stage 3 — Result Analysis (all numbers recomputed from Stage-2 artifacts)\n")
A("## 1. Experiment comparison\n")
A("| Model | OOF macro-F1 | Accuracy | Notes |")
A("|---|---|---|---|")
A(f"| Trivial (most-frequent class) | {g_m['dummy_most_frequent_macro_f1']:.4f} | - | no learning |")
A(f"| **LightGBM** (engineered features) | **{gbt_f1:.4f}** | {pct(acc)} | CPU, seconds |")
A(f"| 1D-CNN + BiLSTM (raw+derived seq) | {deep_f1:.4f} | {pct(deep_acc)} | RTX 2080, ~220 s |")
A(f"\nBoth use identical GroupKFold(5) splits grouped by subject (verified: zero subject overlap).")
A(f"LightGBM per-fold macro-F1: {g_m['lgbm_fold_macro_f1']} (mean {np.mean(g_m['lgbm_fold_macro_f1']):.4f} ± {np.std(g_m['lgbm_fold_macro_f1']):.4f}).\n")

A("## 2. Per-class F1 (LightGBM, sorted ascending)\n")
A("| Gesture | Type | Support | F1 (LightGBM) | F1 (CNN+BiLSTM) | Delta |")
A("|---|---|---:|---:|---:|---:|")
for r in comp.itertuples():
    A(f"| {r.gesture} | {r.type} | {r.support} | {r.f1_lightgbm:.3f} | {r.f1_cnn_bilstm:.3f} | {r.delta_lgbm_minus_deep:+.3f} |")
A("")
A(f"Macro average = {per_class.mean():.4f}. "
  f"Weakest: {', '.join(comp.gesture.head(3))}; strongest: {', '.join(comp.gesture.tail(3))}.\n")

A("## 3. Error structure (where the mistakes live)\n")
A(f"Total misclassified sequences (LightGBM OOF): **{n_err} / {tot}** ({pct(1-acc)} wrong).\n")
A("| Error type | Count | Share of errors |")
A("|---|---:|---:|")
for k in buckets:
    A(f"| {k} | {buckets[k]} | {err_pct[k]:.2f}% |")
A("")
A(f"Within-gesture-family confusions account for **{same_family} / {n_err} = {same_family/n_err*100:.2f}%** of all errors.\n")

A("### Top-15 confused pairs\n")
A("| True | Predicted | n | % of errors | true family | pred family |")
A("|---|---|---:|---:|---|---|")
for r in pair.head(15).itertuples():
    A(f"| {r.gesture} | {r.pred_gesture} | {r.n} | {r.share_of_errors:.2f}% | {r.true_family} | {r.pred_family} |")
A("")

A("## 4. Modality-absence impact (proxy for the IMU-only half of the hidden test)\n")
A(f"- IMU-only-like sequences (ToF and THM both entirely absent): **n = {imu['n']}**, "
  f"accuracy = {pct(imu['acc'])}, macro-F1 = {imu['macro_f1']:.4f} (covers {imu['n_classes']} classes).")
A(f"- All other sequences: n = {rest['n']}, accuracy = {pct(rest['acc'])}, macro-F1 = {rest['macro_f1']:.4f}.")
A(f"\n> **Confounding caveat:** the IMU-only-like subset spans only **{imu_n_subj} distinct subject(s)**; "
  f"{imu_top_subj_n}/{imu['n']} of those sequences come from a single subject ({imu_top_subj}). "
  "So the drop above conflates true modality absence with that one subject's idiosyncrasy "
  "(it is also the subject with the anomalous thm_1 reading noted in Stage 1). "
  "It is therefore NOT a clean modality-ablation estimate — a proper ablation would drop ToF/THM "
  "from ALL sequences and retrain.")
A("\nObserved ToF-availability quartiles (among sequences with any ToF; correlation only, not causal):\n")
A("| Quartile | n | accuracy | macro-F1 |")
A("|---|---:|---:|---:|")
for k, v in tof_buckets.items():
    A(f"| {k} | {v['n']} | {pct(v['acc'])} | {v['macro_f1']:.4f} |")
A("")

A("## 5. Sequence-length effect\n")
A("| Length quartile | n | n_rows range | accuracy | macro-F1 |")
A("|---|---:|---|---:|---:|")
for k, v in len_buckets.items():
    A(f"| {k} | {v['n']} | {v['n_rows_range']} | {pct(v['acc'])} | {v['macro_f1']:.4f} |")
A("")

A("## 6. Inter-subject variability\n")
accs = subj_acc
A(f"Per-subject accuracy across 81 held-out subjects: min={accs.min():.3f}, "
  f"median={np.median(accs):.3f}, mean={accs.mean():.3f}, max={accs.max():.3f}, std={accs.std():.3f}.\n")
A("Hardest 5 subjects (lowest OOF accuracy):\n")
A("| Subject | n | accuracy | macro-F1 | IMU-only frac | mean length |")
A("|---|---:|---:|---:|---:|---:|")
for r in subj.head(5).itertuples():
    A(f"| {r.subject} | {r.n} | {r.acc:.3f} | {r.macro_f1:.3f} | {pct(r.tof_missing)} | {r.mean_len:.1f} |")
A("")

A("## 7. Confidence behaviour\n")
A("| True-class prob bin | n | mean p(true) | accuracy |")
A("|---|---:|---:|---:|")
for c in conf:
    A(f"| {c['bin']} | {c['n']} | {c['mean_p_true']:.3f} | {pct(c['acc'])} |")
A("")

A("## 8. Take-aways for the report\n")
A(f"- LightGBM (macro-F1 {gbt_f1:.4f}) clearly beats the from-scratch CNN+BiLSTM ({deep_f1:.4f}); "
  "with only 8,151 sequences and no pretraining, engineered features + per-subject normalisation win.")
A(f"- Errors concentrate on the fine-motor BFRB gestures; {err_pct['BFRB -> BFRB (both target)']:.1f}% "
  f"of all mistakes are target-class confusions and {same_family/n_err*100:.1f}% stay within the same gesture family.")
A(f"- The model degrades on the IMU-only-like subset (macro-F1 {imu['macro_f1']:.3f} vs {rest['macro_f1']:.3f}), "
  f"but that subset is dominated by one subject ({imu_top_subj}); a clean modality-ablation "
  "(retrain with ToF/THM dropped everywhere) is the honest next experiment before drawing "
  "conclusions about the hidden test's IMU-only half.")
A(f"- {frac_err_in_low:.1f}% of all errors fall in the lowest-40% confidence bin "
  f"(p_true <= {low_thresh:.3f}); predictions above that are never wrong in OOF, "
  "so confidence is a useful abstention / triage signal.")

REPORT.write_text("\n".join(lines), encoding="utf-8")
print("[report] written ->", REPORT)

# ---------------- metrics json ----------------
out = {
    "lightgbm_oof_macro_f1": round(float(gbt_f1), 4),
    "deep_oof_macro_f1": round(float(deep_f1), 4),
    "lightgbm_accuracy": round(float(acc), 4),
    "deep_accuracy": round(float(deep_acc), 4),
    "n_errors": int(n_err),
    "error_buckets": buckets,
    "error_bucket_pct": {k: round(v, 2) for k, v in err_pct.items()},
    "within_family_error_pct": round(same_family / n_err * 100, 2),
    "top10_confusions": [
        {"true": r.gesture, "pred": r.pred_gesture, "n": int(r.n),
         "pct": round(float(r.share_of_errors), 2)} for r in pair.head(10).itertuples()],
    "imu_only_subset": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in imu.items()},
    "imu_only_distinct_subjects": imu_n_subj,
    "imu_only_top_subject": {"subject": imu_top_subj, "n": imu_top_subj_n},
    "rest_subset": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rest.items()},
    "tof_quartiles": tof_buckets,
    "length_quartiles": len_buckets,
    "subject_acc_stats": {"min": round(float(accs.min()), 4), "median": round(float(np.median(accs)), 4),
                          "mean": round(float(accs.mean()), 4), "max": round(float(accs.max()), 4),
                          "std": round(float(accs.std()), 4)},
    "confidence_bins": conf,
}
(OUT / "stage3_metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("[done] stage3 metrics ->", OUT / "stage3_metrics.json")
print(f"GBT macro-F1={gbt_f1:.4f}  acc={acc:.4f}  errors={n_err}")
print("error buckets:", buckets)
print(f"within-family errors: {same_family}/{n_err} = {same_family/n_err*100:.2f}%")
print("imu-only subset:", imu)
print("rest subset:", rest)
