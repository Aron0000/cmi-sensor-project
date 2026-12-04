# -*- coding: utf-8 -*-
"""
Stage 2 - Modeling baseline for CMI Detect Behavior with Sensor Data.

Goal (per user spec):
  * Sequence-level feature engineering:
      - per-channel descriptive statistics
      - sliding-window statistics
      - frequency-domain (FFT) features
      - per-subject normalization (z-score within subject)
  * Model: gradient boosting tree (LightGBM) as a runnable baseline.
  * Validation: GroupKFold grouped by `subject` (no data leakage across subjects).
  * Metric: macro F1 (sklearn).
  * All numbers are produced by running this script on the real train.csv.

Dependencies: numpy, pandas, scipy, scikit-learn, lightgbm, matplotlib
Run:  cd /e/cmi-detect && ./.venv/Scripts/python.exe stage2_modeling.py
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from sklearn.dummy import DummyClassifier
from sklearn.utils.class_weight import compute_class_weight
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "cmi-detect-behavior-with-sensor-data"
CACHE = ROOT / "outputs/stage1/train_cache.parquet"
OUT = ROOT / "outputs/stage2"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(parents=True, exist_ok=True)

IMU = ["acc_x", "acc_y", "acc_z", "rot_w", "rot_x", "rot_y", "rot_z"]
THM = [f"thm_{i}" for i in range(1, 6)]
TOF_SENSORS = list(range(1, 6))
TOF = [f"tof_{s}_v{p}" for s in TOF_SENSORS for p in range(64)]

SEED = 42
N_SPLITS = 5


# ----------------------------------------------------------------------------
# 1. Load
# ----------------------------------------------------------------------------
def load():
    if CACHE.exists():
        print(f"[load] parquet cache found -> {CACHE}")
        df = pd.read_parquet(CACHE)
    else:
        print(f"[load] reading CSV {DATA/'train.csv'} ...")
        df = pd.read_csv(DATA / "train.csv", low_memory=False)
    # ToF sentinel -1 -> NaN (no sensor response)
    df[TOF] = df[TOF].replace(-1, np.nan)
    print(f"[load] shape={df.shape}")
    return df


# ----------------------------------------------------------------------------
# 2. Per-sequence feature extraction
# ----------------------------------------------------------------------------
def chan_stats(x, name, out):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    nv = int(np.sum(~np.isnan(x)))
    if nv > 0:
        out[f"{name}_mean"] = float(np.nanmean(x))
        out[f"{name}_std"] = float(np.nanstd(x)) if nv > 1 else 0.0
        out[f"{name}_min"] = float(np.nanmin(x))
        out[f"{name}_max"] = float(np.nanmax(x))
        out[f"{name}_median"] = float(np.nanmedian(x))
        out[f"{name}_q05"] = float(np.nanpercentile(x, 5))
        out[f"{name}_q95"] = float(np.nanpercentile(x, 95))
        out[f"{name}_rms"] = float(np.sqrt(np.nanmean(x ** 2)))
        out[f"{name}_range"] = out[f"{name}_max"] - out[f"{name}_min"]
        xc = x - np.nanmean(x)
        out[f"{name}_zcr"] = float(np.nansum(np.diff(np.sign(xc)) != 0) / max(1, n - 1))
        out[f"{name}_energy"] = float(np.nansum(x ** 2))
        out[f"{name}_mad"] = float(np.nanmean(np.abs(np.diff(x))))
        out[f"{name}_skew"] = float(st.skew(x, nan_policy="omit")) if nv > 2 else 0.0
        out[f"{name}_kurt"] = float(st.kurtosis(x, nan_policy="omit")) if nv > 2 else 0.0
    else:
        for s in ["mean", "std", "min", "max", "median", "q05", "q95",
                  "rms", "range", "zcr", "energy", "mad", "skew", "kurt"]:
            out[f"{name}_{s}"] = 0.0


def spectral(x, name, out):
    x = np.asarray(x, dtype=np.float64)
    m = ~np.isnan(x)
    if m.sum() < 4:
        for s in ["domfreq", "centroid", "entropy", "power"]:
            out[f"{name}_sp_{s}"] = 0.0
        return
    xv = x[m] - np.mean(x[m])
    n = len(xv)
    f = np.fft.rfft(xv)
    amp2 = np.abs(f) ** 2
    total = amp2.sum()
    if total <= 0:
        for s in ["domfreq", "centroid", "entropy", "power"]:
            out[f"{name}_sp_{s}"] = 0.0
        return
    freqs = np.arange(len(amp2))
    prob = amp2 / total
    out[f"{name}_sp_domfreq"] = float(freqs[np.argmax(amp2)] / n)
    out[f"{name}_sp_centroid"] = float((freqs * amp2).sum() / total / n)
    out[f"{name}_sp_entropy"] = float(-(prob * np.log(prob + 1e-12)).sum())
    out[f"{name}_sp_power"] = float(total / n)


def window_stats(x, name, w, out):
    x = np.asarray(x, dtype=np.float64)
    if np.sum(~np.isnan(x)) < w + 1:
        out[f"{name}_win{w}_mean"] = 0.0
        out[f"{name}_win{w}_std"] = 0.0
        out[f"{name}_win{w}_range"] = 0.0
        return
    s = pd.Series(x[~np.isnan(x)])
    rmean = s.rolling(w, min_periods=1).mean().to_numpy()
    rstd = s.rolling(w, min_periods=1).std().to_numpy()
    out[f"{name}_win{w}_mean"] = float(np.nanmean(rmean))
    out[f"{name}_win{w}_std"] = float(np.nanmean(rstd))
    out[f"{name}_win{w}_range"] = float(np.nanmax(rmean) - np.nanmin(rmean))


def extract(g):
    out = {}
    ax = g["acc_x"].to_numpy(float)
    ay = g["acc_y"].to_numpy(float)
    az = g["acc_z"].to_numpy(float)
    acc = np.stack([ax, ay, az], axis=1)
    acc_mag = np.linalg.norm(acc, axis=1)
    acc_jerk = np.diff(acc_mag)

    for c in IMU:
        chan_stats(g[c].to_numpy(float), c, out)
    chan_stats(acc_mag, "acc_mag", out)
    chan_stats(acc_jerk, "acc_jerk", out)

    for c, arr in [("acc_x", ax), ("acc_y", ay), ("acc_z", az), ("acc_mag", acc_mag)]:
        spectral(arr, c, out)

    window_stats(acc_mag, "acc_mag", 10, out)
    window_stats(acc_mag, "acc_mag", 25, out)

    # Thermopile
    thm_vf = []
    for i in range(1, 6):
        c = f"thm_{i}"
        x = g[c].to_numpy(float)
        chan_stats(x, c, out)
        vf = float(np.mean(~np.isnan(x)))
        thm_vf.append(vf)
        v = x[~np.isnan(x)]
        out[f"thm_{i}_trend"] = float(v[-1] - v[0]) if len(v) > 1 else 0.0
    out["thm_frac_valid"] = float(np.mean(thm_vf))
    tmat = g[THM].to_numpy(float)
    out["thm_avg_temp"] = float(np.nanmean(tmat))
    out["thm_temp_range"] = float(np.nanmax(tmat) - np.nanmin(tmat))

    # Time-of-Flight (5 sensors x 64 pixels 8x8 grid)
    tof_vf = []
    for s in TOF_SENSORS:
        cols = [f"tof_{s}_v{p}" for p in range(64)]
        m = g[cols].to_numpy(float)
        valid = m[~np.isnan(m)]
        frac = float(np.mean(~np.isnan(m)))
        tof_vf.append(frac)
        out[f"tof{s}_frac_valid"] = frac
        if len(valid) > 0:
            out[f"tof{s}_mean"] = float(np.mean(valid))
            out[f"tof{s}_std"] = float(np.std(valid))
            out[f"tof{s}_median"] = float(np.median(valid))
            out[f"tof{s}_min"] = float(np.min(valid))
            out[f"tof{s}_max"] = float(np.max(valid))
            gm = np.nanmean(m.reshape(-1, 8, 8), axis=0)  # 8x8 mean grid
            out[f"tof{s}_sp_topbot"] = float(np.nanmean(gm[:4]) - np.nanmean(gm[4:]))
            out[f"tof{s}_sp_leftright"] = float(np.nanmean(gm[:, :4]) - np.nanmean(gm[:, 4:]))
        else:
            for k in ["mean", "std", "median", "min", "max", "sp_topbot", "sp_leftright"]:
                out[f"tof{s}_{k}"] = 0.0
    out["tof_frac_valid"] = float(np.mean(tof_vf))
    out["tof_any_present"] = 1.0 if np.mean(tof_vf) > 0 else 0.0
    return out


def build_features(df):
    t0 = time.time()
    rows = []
    sids = []
    n = 0
    for sid, g in df.groupby("sequence_id", sort=False, observed=True):
        rows.append(extract(g))
        sids.append(sid)
        n += 1
        if n % 1000 == 0:
            print(f"  features {n}/8151  ({time.time()-t0:.0f}s)")
    feat = pd.DataFrame(rows, index=sids)
    print(f"[features] built {feat.shape} in {time.time()-t0:.1f}s")
    return feat


# ----------------------------------------------------------------------------
# 3. Per-subject normalization
# ----------------------------------------------------------------------------
def add_subject_zscore(feat, subject_arr):
    g = feat.groupby(subject_arr)
    mean = g.transform("mean")
    std = g.transform("std")
    std = std.fillna(1.0).replace(0.0, 1.0)  # constant within subject -> keep deviation 0
    norm = (feat - mean) / std
    norm.columns = ["z_" + c for c in feat.columns]
    return pd.concat([feat, norm], axis=1)


# ----------------------------------------------------------------------------
# 4. Modeling
# ----------------------------------------------------------------------------
def main():
    t_start = time.time()
    df = load()

    # sequence -> subject map (each sequence has exactly one subject, verified in stage1)
    seq_subj = df[["sequence_id", "subject"]].drop_duplicates().set_index("sequence_id")["subject"]
    seq_gesture = df[["sequence_id", "gesture"]].drop_duplicates().set_index("sequence_id")["gesture"]

    feat_cache = OUT / "features_raw.parquet"
    if feat_cache.exists():
        feat = pd.read_parquet(feat_cache)
        print(f"[features] loaded cached {feat.shape}")
    else:
        feat = build_features(df)
        feat.to_parquet(feat_cache)
        print(f"[features] cached -> {feat_cache}")

    # align
    feat = feat.loc[seq_subj.index]
    subject_arr = seq_subj.loc[feat.index]
    y_raw = seq_gesture.loc[feat.index]

    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y = le.fit_transform(y_raw.values)
    classes = le.classes_

    X = add_subject_zscore(feat, subject_arr)
    feat_names = list(X.columns)
    print(f"[data] X={X.shape}  n_classes={len(classes)}  n_subjects={subject_arr.nunique()}")

    # ---- Naive baseline: most-frequent-class (global) ----
    dum = DummyClassifier(strategy="most_frequent")
    dum.fit(X.values, y)
    pred_dum = dum.predict(X.values)
    macro_dummy = f1_score(y, pred_dum, average="macro")
    print(f"[baseline] Dummy(most_frequent) macro-F1 = {macro_dummy:.4f}")

    # ---- LightGBM with GroupKFold by subject ----
    gkf = GroupKFold(n_splits=N_SPLITS)
    oof = np.zeros((len(y), len(classes)))
    fold_macro = []
    fold_reports = []
    fold_sizes = []
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X.values, y, groups=subject_arr.values)):
        ytr = y[tr_idx]
        classes_tr = np.unique(ytr)
        cw = compute_class_weight("balanced", classes=classes_tr, y=ytr)
        cw_map = {c: w for c, w in zip(classes_tr, cw)}
        sw = np.array([cw_map[v] for v in ytr])

        clf = LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=63,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            random_state=SEED, n_jobs=-1, verbose=-1)
        clf.fit(X.iloc[tr_idx].values, ytr, sample_weight=sw)

        p = clf.predict_proba(X.iloc[va_idx].values)
        oof[va_idx] = p
        pred = p.argmax(1)
        macro = f1_score(y[va_idx], pred, average="macro")
        fold_macro.append(macro)
        fold_sizes.append((len(tr_idx), len(va_idx)))
        rep = classification_report(y[va_idx], pred, target_names=classes,
                                    output_dict=True, zero_division=0)
        fold_reports.append(rep)
        print(f"[fold {fold}] subjects held-out; val_seq={len(va_idx)}  macro-F1={macro:.4f}")

    oof_pred = oof.argmax(1)
    macro_oof = f1_score(y, oof_pred, average="macro")
    print(f"[OOF] overall macro-F1 = {macro_oof:.4f}  "
          f"(mean fold {np.mean(fold_macro):.4f} +/- {np.std(fold_macro):.4f})")

    # per-class F1 averaged across folds (OOF gives a single pooled estimate)
    per_class_f1 = f1_score(y, oof_pred, average=None, labels=range(len(classes)))
    per_class_support = np.bincount(y, minlength=len(classes))

    # confusion matrix (row-normalized)
    cm = confusion_matrix(y, oof_pred, labels=range(len(classes)))
    cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)

    # ---- save artifacts ----
    np.save(OUT / "oof_pred.npy", oof_pred)
    np.save(OUT / "oof_proba.npy", oof)
    np.save(OUT / "y_true.npy", y)
    np.save(OUT / "groups_subject.npy", subject_arr.values.astype(str))
    with open(OUT / "label_classes.json", "w") as f:
        json.dump(list(classes), f, ensure_ascii=False)

    # feature importance (fit on all data for ranking)
    clf_all = LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63,
                             subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                             random_state=SEED, n_jobs=-1, verbose=-1)
    clf_all.fit(X.values, y)
    imp = pd.Series(clf_all.feature_importances_, index=feat_names).sort_values(ascending=False)
    imp.head(30).to_csv(OUT / "top_features.csv")

    # metrics json
    metrics = {
        "n_sequences": int(len(y)),
        "n_subjects": int(subject_arr.nunique()),
        "n_features_raw": int(feat.shape[1]),
        "n_features_total": int(X.shape[1]),
        "n_classes": int(len(classes)),
        "validation": "GroupKFold(n_splits=5) grouped by subject",
        "metric": "macro F1",
        "dummy_most_frequent_macro_f1": round(float(macro_dummy), 4),
        "lgbm_oof_macro_f1": round(float(macro_oof), 4),
        "lgbm_fold_macro_f1": [round(float(v), 4) for v in fold_macro],
        "lgbm_fold_mean": round(float(np.mean(fold_macro)), 4),
        "lgbm_fold_std": round(float(np.std(fold_macro)), 4),
        "fold_sizes": [list(map(int, s)) for s in fold_sizes],
        "per_class_f1": {classes[i]: round(float(per_class_f1[i]), 4) for i in range(len(classes))},
        "per_class_support": {classes[i]: int(per_class_support[i]) for i in range(len(classes))},
        "runtime_sec": round(time.time() - t_start, 1),
    }
    with open(OUT / "stage2_metrics.json", "w") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("[save] metrics ->", OUT / "stage2_metrics.json")

    # ---- figures ----
    # confusion matrix
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes))); ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=90, fontsize=7)
    ax.set_yticklabels(classes, fontsize=7)
    ax.set_xlabel("Predicted gesture"); ax.set_ylabel("True gesture")
    ax.set_title(f"Confusion matrix (row-normalized) — LGBM GroupKFold OOF\nmacro-F1={macro_oof:.3f}")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "fig01_confusion_matrix.png", dpi=130)
    plt.close(fig)

    # per-class F1
    order = np.argsort(per_class_f1)
    fig, ax = plt.subplots(figsize=(11, 6))
    vals = per_class_f1[order]
    labels = [classes[i] for i in order]
    colors = ["#c0392b" if v < 0.5 else ("#e67e22" if v < 0.75 else "#27ae60") for v in vals]
    ax.barh(range(len(vals)), vals, color=colors)
    ax.set_yticks(range(len(vals))); ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Macro-F1 (per class, OOF)")
    ax.set_title("Per-class F1 — LGBM baseline (GroupKFold by subject)")
    ax.axvline(np.mean(per_class_f1), color="k", ls="--", lw=1, label=f"mean={np.mean(per_class_f1):.2f}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "fig02_per_class_f1.png", dpi=130)
    plt.close(fig)

    # feature importance
    fig, ax = plt.subplots(figsize=(9, 8))
    top = imp.head(25)
    ax.barh(range(len(top))[::-1], top.values, color="#2c7fb8")
    ax.set_yticks(range(len(top))[::-1]); ax.set_yticklabels(top.index, fontsize=7)
    ax.set_xlabel("LightGBM importance (gain count)")
    ax.set_title("Top 25 features")
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "fig03_feature_importance.png", dpi=130)
    plt.close(fig)

    print(f"[done] total runtime {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
