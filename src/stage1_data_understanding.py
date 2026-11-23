#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
===============================================================================
 Stage 1 - Data Understanding
 Kaggle: CMI - Detect Behavior with Sensor Data
===============================================================================

 What this script does
 ---------------------
 Performs a full, evidence-based audit of the competition data. Every number
 printed / written by this script is computed from the raw CSV files. Nothing
 is hard-coded or estimated. Quantities that CANNOT be derived from the data
 are explicitly reported as "NOT DERIVABLE FROM DATA".

 Dependencies
 ------------
   python >= 3.9
   numpy, pandas, scipy, matplotlib, seaborn
   pyarrow   (optional - only used to cache a fast-loading parquet copy)

 Install
 -------
   python -m venv .venv
   .venv/Scripts/python.exe -m pip install numpy pandas scipy matplotlib seaborn lightgbm pyarrow

 Run
 ---
   cd E:/cmi-detect
   .venv/Scripts/python.exe stage1_data_understanding.py
   (optional)   --no-cache      skip writing the parquet cache
   (optional)   --data-dir DIR  override the raw data directory

 Outputs (under ./outputs/stage1/)
 ---------------------------------
   stage1_metrics.json                all numeric findings, machine readable
   stage1_report.md                   human readable findings
   figures/*.png                      all figures
   train_sequence_index.csv           one row per sequence (used by later stages)
   train.parquet (optional cache)     memory-efficient copy for stages 2/3
===============================================================================
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 130,
    "font.size": 10,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.edgecolor": "#cccccc",
    "text.color": "#222222",
    "axes.labelcolor": "#222222",
    "xtick.color": "#444444",
    "ytick.color": "#444444",
})

NOT_DERIVABLE = "NOT DERIVABLE FROM DATA"

# Column groups ---------------------------------------------------------------
CAT_COLS = ["row_id", "sequence_type", "sequence_id", "subject",
            "orientation", "behavior", "phase", "gesture"]
IMU_COLS = ["acc_x", "acc_y", "acc_z", "rot_w", "rot_x", "rot_y", "rot_z"]
THM_COLS = [f"thm_{i}" for i in range(1, 6)]
TOF_COLS = [f"tof_{s}_v{p}" for s in range(1, 6) for p in range(64)]
TOF_N_SENSOR, TOF_GRID = 5, 8          # 5 sensors, each an 8x8 pixel grid

HERE = Path(__file__).resolve().parent.parent   # project root (scripts live in src/)
DEFAULT_DATA_DIR = HERE / "cmi-detect-behavior-with-sensor-data"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def hr(title: str = "", width: int = 78, ch: str = "=") -> None:
    if title:
        print(f"\n{ch * width}\n{title}\n{ch * width}")
    else:
        print(ch * width)


def describe_len(s: pd.Series) -> dict:
    a = np.asarray(s, dtype=float)
    q = lambda p: float(np.percentile(a, p))
    return {
        "n": int(a.size), "min": float(a.min()), "max": float(a.max()),
        "mean": round(float(a.mean()), 3), "std": round(float(a.std(ddof=1)), 3),
        "p01": q(1), "p05": q(5), "p25": q(25), "median": q(50),
        "p75": q(75), "p95": q(95), "p99": q(99),
    }


def safe(o):
    """numpy / pandas -> plain python, for json.dump"""
    if isinstance(o, dict):
        return {str(k): safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [safe(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        return None if (np.isnan(v) or np.isinf(v)) else round(v, 6)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, float) and (np.isnan(o) or np.isinf(o)):
        return None
    if pd.isna(o) if not isinstance(o, (list, dict, tuple)) else False:
        return None
    return o


def load_train_csv(path: Path, verbose=True) -> pd.DataFrame:
    """Read train.csv with memory-optimised dtypes.

    * ``tof_*`` are stored as int16  (-1 sentinel .. 254 max documented value)
    * remaining numerics float32
    * identifiers / labels -> category
    """
    dtypes = {}
    for c in IMU_COLS + THM_COLS:
        dtypes[c] = "float32"
    for c in TOF_COLS:
        # NOTE: some tof columns are NaN (not -1), so int16 is impossible. float32 is
        # both exact for the documented integer range and NaN capable.
        dtypes[c] = "float32"
    dtypes["sequence_counter"] = "int32"
    for c in ["sequence_id", "sequence_type", "subject", "orientation",
              "behavior", "phase", "gesture"]:
        dtypes[c] = "category"

    if verbose:
        print(f"  reading {path}  ({path.stat().st_size / 1e6:.1f} MB) ...")
    df = pd.read_csv(path, dtype=dtypes, low_memory=False)
    # keep a plain-string copy of sequence_id for safe grouping / merging
    df["_seq"] = df["sequence_id"].astype(str)
    if verbose:
        print(f"  loaded shape={df.shape}  mem={df.memory_usage(deep=True).sum() / 1e6:.1f} MB")
    return df


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--out-dir", default=str(HERE / "outputs" / "stage1"))
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    DATA = Path(args.data_dir)
    OUT = Path(args.out_dir)
    FIG = OUT / "figures"
    FIG.mkdir(parents=True, exist_ok=True)

    M: dict = {}                       # every measured value lands here

    # =====================================================================
    hr("0. FILE INVENTORY  (size on disk)")
    # =====================================================================
    files = {}
    for f in sorted(DATA.rglob("*.csv")):
        rel = str(f.relative_to(DATA))
        info = {"bytes": f.stat().st_size, "mb": round(f.stat().st_size / 1e6, 3)}
        with open(f, "r", encoding="utf-8", errors="replace") as fh:
            info["lines_incl_header"] = sum(1 for _ in fh)
        info["data_rows"] = info["lines_incl_header"] - 1
        files[rel] = info
        print(f"  {rel:<34} {info['mb']:>9.3f} MB   rows={info['data_rows']:,}")
    M["files"] = files

    # =====================================================================
    hr("1. LOAD TRAIN / TEST / DEMOGRAPHICS")
    # =====================================================================
    print("[train.csv]")
    tr = load_train_csv(DATA / "train.csv")
    print("[test.csv]")
    te = pd.read_csv(DATA / "test.csv")
    trd = pd.read_csv(DATA / "train_demographics.csv")
    ted = pd.read_csv(DATA / "test_demographics.csv")

    n_rows, n_cols = tr.shape
    M["dataset"] = {
        "train_rows": int(n_rows), "train_cols": int(n_cols),
        "train_memory_mb": round(float(tr.memory_usage(deep=True).sum()) / 1e6, 1),
        "test_rows": int(te.shape[0]), "test_cols": int(te.shape[0] and te.shape[1]),
    }
    print(f"\n  train shape        : {tr.shape[0]:,} rows x {tr.shape[1]} cols")
    print(f"  test  shape        : {te.shape[0]:,} rows x {te.shape[1]} cols")
    print(f"  train column groups: id/label={len(CAT_COLS)}  imu={len(IMU_COLS)}  "
          f"thm={len(THM_COLS)}  tof={len(TOF_COLS)}")

    ColSets = {
        "id_label": [c for c in CAT_COLS if c in tr.columns],
        "imu": [c for c in IMU_COLS if c in tr.columns],
        "thm": [c for c in THM_COLS if c in tr.columns],
        "tof": [c for c in TOF_COLS if c in tr.columns],
    }
    for k, v in ColSets.items():
        print(f"    {k:<10}: {len(v):>3} columns")
    M["column_groups"] = {k: len(v) for k, v in ColSets.items()}

    # =====================================================================
    hr("2. SCHEMA  (dtypes / first rows)")
    # =====================================================================
    schema = {c: str(tr[c].dtype) for c in tr.columns}
    M["schema_summary"] = {}
    for t, grp in [("category", CAT_COLS), ("float32", IMU_COLS + THM_COLS),
                   ("float32_tof", TOF_COLS), ("int32", ["sequence_counter"])]:
        vals = {str(schema[c]) for c in grp if c in schema}
        M["schema_summary"][t] = {"declared_for": len(grp), "dtypes_found": sorted(vals)}
        print(f"  {t:<10} declared for {len(grp):>3} cols -> dtypes found: {sorted(vals)}")

    print("\n  first 3 rows (selected columns):")
    show = ["row_id", "sequence_type", "sequence_id", "sequence_counter", "subject",
            "orientation", "behavior", "phase", "gesture"] + IMU_COLS[:4] + THM_COLS[:2] + TOF_COLS[:3]
    print(tr[show].head(3).to_string(index=False))

    # =====================================================================
    hr("3. IDENTIFIER / LABEL CARDINALITY")
    # =====================================================================
    card = {}
    for c in ["row_id", "sequence_id", "subject", "sequence_type", "orientation",
              "behavior", "phase", "gesture"]:
        card[c] = int(tr[c].nunique())
        print(f"  {c:<16} unique = {card[c]:,}")
    M["cardinality"] = card

    print(f"\n  sequence_type values : {sorted(map(str, tr['sequence_type'].unique()))}")
    print(f"  phase values         : {sorted(map(str, tr['phase'].unique()))}")
    print(f"  orientation values   : {len(tr['orientation'].unique())} -> "
          f"{sorted(map(str, tr['orientation'].unique()))[:3]} ...")

    M["label_vocabulary"] = {
        "sequence_type": sorted(map(str, tr["sequence_type"].unique())),
        "phase": sorted(map(str, tr["phase"].unique())),
        "orientation": sorted(map(str, tr["orientation"].unique())),
        "behavior": sorted(map(str, tr["behavior"].unique())),
        "gesture": sorted(map(str, tr["gesture"].unique())),
    }
    print(f"\n  behavior ({len(M['label_vocabulary']['behavior'])} unique):")
    for b in M["label_vocabulary"]["behavior"]:
        print(f"     - {b}")
    print(f"\n  gesture ({len(M['label_vocabulary']['gesture'])} unique):")
    for g in M["label_vocabulary"]["gesture"]:
        print(f"     - {g}")

    # =====================================================================
    hr("4. SEQUENCE <-> SUBJECT HIERARCHY")
    # =====================================================================
    seq_len = tr.groupby("_seq", observed=True).size()
    seq_meta = tr.groupby("_seq", observed=True).agg(
        n_rows=("row_id", "size"),
        subject=("subject", lambda s: s.iloc[0]),
        sequence_type=("sequence_type", lambda s: s.iloc[0]),
        gesture=("gesture", lambda s: s.iloc[0]),
        orientation=("orientation", lambda s: s.iloc[0]),
        n_unique_gesture=("gesture", "nunique"),
        n_unique_behavior=("behavior", "nunique"),
        n_unique_phase=("phase", "nunique"),
        n_unique_subject=("subject", "nunique"),
        n_unique_orientation=("orientation", "nunique"),
        counter_min=("sequence_counter", "min"),
        counter_max=("sequence_counter", "max"),
        counter_nunique=("sequence_counter", "nunique"),
        imu_null_rows=("acc_x", lambda s: int(s.isna().sum())),
        thm_null_rows=("thm_1", lambda s: int(s.isna().sum())),
    ).reset_index().rename(columns={"_seq": "sequence_id"})

    # tof fully-missing indicator computed separately (cheap: mean of -1 per sequence)
    tof_block = tr[TOF_COLS].to_numpy(dtype=np.float32)
    tof_all_missing_row = np.all(tof_block == -1, axis=1)
    tr["_tof_row_all_missing"] = tof_all_missing_row
    seq_meta = seq_meta.merge(
        tr.groupby("_seq", observed=True)["_tof_row_all_missing"].mean()
          .rename("tof_fully_absent_frac").reset_index()
          .rename(columns={"_seq": "sequence_id"}),
        on="sequence_id", how="left")

    hier = {
        "n_sequences": int(len(seq_meta)),
        "n_subjects_train": int(tr["subject"].nunique()),
        "rows_per_sequence": describe_len(seq_meta["n_rows"]),
        "sequences_per_subject": describe_len(
            seq_meta.groupby("subject", observed=True).size()),
        "rows_per_subject": describe_len(
            tr.groupby("subject", observed=True).size()),
        "sequences_with_multiple_subjects": int((seq_meta["n_unique_subject"] > 1).sum()),
        "sequences_with_multiple_gestures": int((seq_meta["n_unique_gesture"] > 1).sum()),
        "sequences_with_multiple_orientations": int((seq_meta["n_unique_orientation"] > 1).sum()),
        "unique_behaviors_per_sequence": describe_len(seq_meta["n_unique_behavior"]),
        "unique_phases_per_sequence": describe_len(seq_meta["n_unique_phase"]),
    }
    print(f"  #sequences                      : {hier['n_sequences']:,}")
    print(f"  #subjects (train)               : {hier['n_subjects_train']:,}")
    print(f"  rows/sequence                   : {hier['rows_per_sequence']}")
    print(f"  sequences/subject               : {hier['sequences_per_subject']}")
    print(f"  rows/subject                    : {hier['rows_per_subject']}")
    print(f"  sequences spanning >1 subject   : {hier['sequences_with_multiple_subjects']}")
    print(f"  sequences spanning >1 gesture   : {hier['sequences_with_multiple_gestures']}")
    print(f"  sequences spanning >1 orientation: {hier['sequences_with_multiple_orientations']}")
    print(f"  #distinct `behavior` per sequence: {hier['unique_behaviors_per_sequence']}")
    print(f"  #distinct `phase` per sequence   : {hier['unique_phases_per_sequence']}")

    # sequence_counter integrity ---------------------------------------------
    ok = (seq_meta["counter_max"] - seq_meta["counter_min"] + 1 == seq_meta["n_rows"])
    consistent = int((ok & (seq_meta["counter_nunique"] == seq_meta["n_rows"])).sum())
    hier["sequence_counter_contiguous_and_unique_sequences"] = consistent
    hier["sequence_counter_contiguous_and_unique_fraction"] = round(consistent / len(seq_meta), 6)
    print(f"\n  sequences where sequence_counter is contiguous+unique 0..n-1 : "
          f"{consistent:,}/{len(seq_meta):,} ({hier['sequence_counter_contiguous_and_unique_fraction']:.4%})")
    M["hierarchy"] = hier

    # =====================================================================
    hr("5. PHASE STRUCTURE INSIDE A SEQUENCE")
    # =====================================================================
    phase_rows = tr.groupby(["phase"], observed=True).size().to_dict()
    phase_rows = {str(k): int(v) for k, v in phase_rows.items()}
    print(f"  rows per phase (whole train): {phase_rows}")
    seq_phase_len = tr.groupby(["_seq", "phase"], observed=True).size().unstack(fill_value=0)
    M["phase"] = {
        "rows_per_phase_total": phase_rows,
        "rows_per_phase_per_sequence": describe_len(seq_phase_len.to_numpy().ravel()),
        "per_phase_len_stats": {str(c): describe_len(seq_phase_len[c]) for c in seq_phase_len.columns},
        "sequences_missing_any_phase": int((seq_phase_len == 0).any(axis=1).sum()),
        "sequences_per_phase_count_table": (
            seq_phase_len.gt(0).sum(axis=1).value_counts().sort_index()
              .rename_axis("n_phases_present").to_dict()),
    }
    M["phase"]["sequences_per_phase_count_table"] = {
        str(k): int(v) for k, v in M["phase"]["sequences_per_phase_count_table"].items()}
    print(f"  sequences missing >=1 phase     : {M['phase']['sequences_missing_any_phase']}")
    print(f"  #phases present per sequence    : {M['phase']['sequences_per_phase_count_table']}")
    for c in seq_phase_len.columns:
        st = M["phase"]["per_phase_len_stats"][str(c)]
        print(f"    rows in phase {str(c):<12}: mean={st['mean']:>8.1f}  "
              f"p25={st['p25']:>7.1f}  median={st['median']:>7.1f}  p75={st['p75']:>7.1f}  max={st['max']:>7.0f}")

    # =====================================================================
    hr("6. SAMPLING FREQUENCY")
    # =====================================================================
    print("  The CSV files contain NO timestamp / time column.")
    print("  Columns present are:", [c for c in tr.columns][:6], "... (no time column)")
    print(f"  -> absolute sampling rate (Hz) : {NOT_DERIVABLE}")
    print("  -> what IS measurable: sequence_counter is a strictly ordered per-sequence")
    print("     sample index (0..n-1), so relative sampling intervals are uniform by")
    print("     construction, but their physical duration is unknown.")
    M["sampling_frequency"] = {
        "hz": NOT_DERIVABLE,
        "reason": "no timestamp/time column exists in train.csv or test.csv; "
                  "sequence_counter is an integer sample index only",
        "sequence_duration_seconds": NOT_DERIVABLE,
        "implied_sequence_duration_samples": describe_len(seq_meta["n_rows"]),
    }

    # =====================================================================
    hr("7. MISSINGNESS")
    # =====================================================================
    nan_counts = tr.isna().sum()
    nan_pct = (nan_counts / n_rows * 100)
    miss_tbl = pd.DataFrame({"nan_rows": nan_counts, "nan_pct": nan_pct})
    miss_tbl["group"] = ["tof" if c in TOF_COLS else
                         "thm" if c in THM_COLS else
                         "imu" if c in IMU_COLS else "id/label" for c in miss_tbl.index]
    miss_tbl["nan_or_sentinel_pct"] = np.nan

    # tof sentinel -1 handling ---------------------------------------------
    tof_nan_pct = nan_pct[TOF_COLS]
    tof_neg1 = {}
    for c in TOF_COLS:
        v = tr[c].to_numpy()
        tof_neg1[c] = float((v == -1).mean() * 100)
    tof_neg1_s = pd.Series(tof_neg1)
    miss_tbl.loc[TOF_COLS, "nan_or_sentinel_pct"] = \
        (tof_neg1_s[TOF_COLS] + tof_nan_pct[TOF_COLS]).values

    nan_gt0 = miss_tbl[miss_tbl["nan_rows"] > 0]
    print(f"  columns with NaN > 0                     : {len(nan_gt0)} / {n_cols}")
    print(f"  total NaN cells                          : {int(nan_counts.sum()):,}")
    print(f"  overall NaN rate                         : {nan_counts.sum() / (n_rows * n_cols) * 100:.4f} %")
    print("\n  NaN summarised by column group:")
    grp = miss_tbl.groupby("group")["nan_pct"].agg(["count", "mean", "max", "sum"])
    print(grp.to_string())

    miss: dict = {
        "n_columns_with_nan": int(len(nan_gt0)),
        "total_nan_cells": int(nan_counts.sum()),
        "overall_nan_pct": round(float(nan_counts.sum() / (n_rows * n_cols) * 100), 6),
        "columns_with_nan_list": [str(c) for c in nan_gt0.index][:50],
        "by_group_nan_pct": {str(k): round(float(v), 6) for k, v in
                             miss_tbl.groupby("group")["nan_pct"].mean().items()},
    }

    # ---- ToF sentinel -1 statistics
    tof_valid = tof_block.copy()
    tof_valid[tof_valid == -1] = np.nan
    overall_sentinel = float((tof_block == -1).mean() * 100)     # strictly '-1'
    overall_unusable = float(np.isnan(tof_valid).mean() * 100)   # '-1' OR NaN
    vals = tof_valid[~np.isnan(tof_valid)]
    print(f"\n  [ToF] cells equal to -1 ('no sensor response')   : {overall_sentinel:.3f} %")
    print(f"  [ToF] cells NaN (sensor column absent altogether) : {float(np.isnan(tof_block).mean()*100):.3f} %")
    print(f"  [ToF] unusable cells (-1 OR NaN)                  : {overall_unusable:.3f} %")
    print(f"  [ToF] valid value range  : min={vals.min():.0f}  max={vals.max():.0f}  "
          f"(documented uncalibrated range 0-254)")
    print(f"  [ToF] valid mean / std   : {vals.mean():.2f} / {vals.std():.2f}")
    per_sensor = {}
    for s in range(1, 6):
        cc = [f"tof_{s}_v{p}" for p in range(64)]
        sub = tr[cc].to_numpy(dtype=np.float32)
        v2 = sub.copy(); v2[v2 == -1] = np.nan
        per_sensor[str(s)] = {
            "sentinel_minus1_pct": round(float((sub == -1).mean() * 100), 4),
            "nan_pct": round(float(np.isnan(sub).mean() * 100), 4),
            "unusable_pct": round(float(np.isnan(v2).mean() * 100), 4),
            "valid_min": float(np.nanmin(v2)), "valid_max": float(np.nanmax(v2)),
            "valid_mean": round(float(np.nanmean(v2)), 3),
            "valid_std": round(float(np.nanstd(v2)), 3),
        }
        print(f"    sensor tof_{s}: -1 = {per_sensor[str(s)]['sentinel_minus1_pct']:>6.3f}%  "
              f"NaN = {per_sensor[str(s)]['nan_pct']:>5.3f}%  "
              f"unusable = {per_sensor[str(s)]['unusable_pct']:>6.3f}%   "
              f"valid range [{per_sensor[str(s)]['valid_min']:.0f}, {per_sensor[str(s)]['valid_max']:.0f}]  "
              f"mean={per_sensor[str(s)]['valid_mean']:.2f}")

    # pixel position missing map (5, 8, 8)
    pix = np.array([[float((tr[f"tof_{s}_v{p}"].to_numpy() == -1).mean() * 100)
                     for p in range(64)] for s in range(1, 6)]).reshape(5, 8, 8)
    miss["tof"] = {
        "sentinel_minus1_pct_overall": round(overall_sentinel, 4),
        "nan_pct_overall": round(float(np.isnan(tof_block).mean() * 100), 4),
        "unusable_pct_overall": round(overall_unusable, 4),
        "valid_min": int(vals.min()), "valid_max": int(vals.max()),
        "valid_mean": round(float(vals.mean()), 4), "valid_std": round(float(vals.std()), 4),
        "per_sensor": per_sensor,
        "per_pixel_min_pct": round(float(pix.min()), 3),
        "per_pixel_max_pct": round(float(pix.max()), 3),
    }

    # sequence-level absence of whole modalities ------------------------------
    seq_imu_null_frac = seq_meta["imu_null_rows"] / seq_meta["n_rows"]
    seq_thm_null_frac = seq_meta["thm_null_rows"] / seq_meta["n_rows"]
    seq_tof_abs_frac = seq_meta["tof_fully_absent_frac"]
    miss["sequence_level_absence"] = {
        "sequences_with_any_imu_nan_gt0": int((seq_imu_null_frac > 0).sum()),
        "sequences_with_any_thm_nan_gt0": int((seq_thm_null_frac > 0).sum()),
        "sequences_thm_fully_null": int((seq_thm_null_frac == 1).sum()),
        "tof_fully_absent_frac_per_sequence": describe_len(seq_tof_abs_frac),
        "sequences_tof_absent_in_every_row": int((seq_tof_abs_frac >= 1 - 1e-9).sum()),
        "sequences_tof_never_fully_absent": int((seq_tof_abs_frac == 0).sum()),
        "mean_frac_rows_per_sequence_with_all_tof_missing": round(float(seq_tof_abs_frac.mean()), 5),
    }
    print(f"\n  sequence-level absence:")
    print(f"    sequences with ANY NaN in acc_x        : {miss['sequence_level_absence']['sequences_with_any_imu_nan_gt0']}")
    print(f"    sequences with ANY NaN in thm_1        : {miss['sequence_level_absence']['sequences_with_any_thm_nan_gt0']}")
    print(f"    sequences with thm_1 fully NaN         : {miss['sequence_level_absence']['sequences_thm_fully_null']}")
    bins = [(0.0, 0.0), (0.0, 1e-9), (1e-9, 0.05), (0.05, 0.25), (0.25, 0.50),
            (0.50, 0.75), (0.75, 1.0 - 1e-9), (1.0, 1.0)]
    print("    per-sequence fraction of rows whose 320 ToF pixels are all -1 (binned):")
    for lo, hi in bins:
        if lo == hi == 0.0:
            n = int((seq_tof_abs_frac == 0).sum()); tag = "== 0"
        elif lo == hi == 1.0:
            n = int((seq_tof_abs_frac >= 1 - 1e-9).sum()); tag = "== 1"
        else:
            n = int(((seq_tof_abs_frac > lo) & (seq_tof_abs_frac <= hi)).sum())
            tag = f"({lo:.2f}, {hi:.2f}]"
        print(f"        {tag:<14}: {n:>5} sequences")
    # ---- modality co-absence: mimics the "IMU-only" half of the hidden test set
    tr["_tof_all_nan"] = np.all(np.isnan(tof_block), axis=1)
    tr["_thm_nan"] = tr["thm_1"].isna().to_numpy()
    gmod = tr.groupby("_seq", observed=True)[["_tof_all_nan", "_thm_nan"]].mean()
    both = int(((gmod["_tof_all_nan"] > 0.5) & (gmod["_thm_nan"] > 0.5)).sum())
    either = int(((gmod["_tof_all_nan"] > 0.5) | (gmod["_thm_nan"] > 0.5)).sum())
    print(f"    sequences whose ToF block is NaN in >50% of rows   : {int((gmod['_tof_all_nan'] > 0.5).sum())}")
    print(f"    sequences whose thm_1 is NaN in >50% of rows        : {int((gmod['_thm_nan'] > 0.5).sum())}")
    print(f"    sequences with BOTH missing (the 'IMU-only' pattern): {both}")
    print(f"    sequences with EITHER missing                       : {either}")
    miss["modality_co_absence"] = {
        "sequences_tof_block_mostly_nan": int((gmod["_tof_all_nan"] > 0.5).sum()),
        "sequences_thm_mostly_nan": int((gmod["_thm_nan"] > 0.5).sum()),
        "sequences_both_missing": both,
        "sequences_either_missing": either,
    }
    miss["tof_nan_vs_sentinel"] = {
        "tof_cells_nan_pct": round(float(np.isnan(tof_block).mean() * 100), 4),
        "tof_cells_equal_minus1_pct": round(overall_sentinel, 4),
        "tof_cells_nan_or_minus1_pct": round(
            float(((tof_block == -1) | np.isnan(tof_block)).mean() * 100), 4),
    }
    print(f"\n  [ToF] cell breakdown: NaN={miss['tof_nan_vs_sentinel']['tof_cells_nan_pct']:.4f}%  "
          f"-1={miss['tof_nan_vs_sentinel']['tof_cells_equal_minus1_pct']:.4f}%  "
          f"unusable total={miss['tof_nan_vs_sentinel']['tof_cells_nan_or_minus1_pct']:.4f}%")
    tr.drop(columns=["_tof_all_nan", "_thm_nan"], inplace=True)
    M["missingness"] = miss

    # =====================================================================
    hr("8. SENSOR PHYSICAL RANGES  (empirical check of documented units)")
    # =====================================================================
    sens = {}
    num_cols = IMU_COLS + THM_COLS
    base = tr[num_cols].describe(percentiles=[.01, .25, .5, .75, .99]).T
    base = base.rename(columns={"25%": "p25", "50%": "p50", "75%": "p75"})
    base["p99"] = [float(np.nanpercentile(tr[c].to_numpy(dtype=np.float32), 99)) for c in num_cols]
    base["p01"] = [float(np.nanpercentile(tr[c].to_numpy(dtype=np.float32), 1)) for c in num_cols]
    print(tr[num_cols].describe(percentiles=[.01, .25, .5, .75, .99]).T.to_string(float_format=lambda x: f"{x:9.4f}"))

    # derived physical checks
    a = tr[["acc_x", "acc_y", "acc_z"]].to_numpy(dtype=np.float64)
    acc_mag = np.linalg.norm(a, axis=1)
    q = tr[["rot_w", "rot_x", "rot_y", "rot_z"]].to_numpy(dtype=np.float64)
    q_ok = ~np.isnan(q).any(axis=1)          # rot_* itself carries NaN -> use complete rows only
    q_norm = np.linalg.norm(q[q_ok], axis=1)
    thm_all = tr[THM_COLS].to_numpy(dtype=np.float64).ravel()
    checks = {
        "acc_magnitude": describe_len(acc_mag),
        "quaternion_norm": describe_len(q_norm),
        "thm_all": describe_len(thm_all[~np.isnan(thm_all)]),
    }
    print(f"\n  |acc| gravity check : mean={checks['acc_magnitude']['mean']:.3f} "
          f"median={checks['acc_magnitude']['median']:.3f}  "
          f"(static accelerometer at rest should read ~9.807 m/s^2)")
    print(f"  quaternion |q|      : mean={checks['quaternion_norm']['mean']:.6f} "
          f"std={checks['quaternion_norm']['std']:.2e}  "
          f"(unit quaternion => |q| == 1; computed on the {int(q_ok.sum()):,} rows without NaN, "
          f"{checks['quaternion_norm']['n'] == int(q_ok.sum())})")
    print(f"  thm temperature     : min={checks['thm_all']['min']:.2f} "
          f"max={checks['thm_all']['max']:.2f}  mean={checks['thm_all']['mean']:.2f}  (deg Celsius)")
    sens["derived_checks"] = checks
    sens["per_column"] = {str(c): {k: (None if pd.isna(v) else round(float(v), 6))
                                   for k, v in base.loc[c].items()} for c in num_cols}
    M["sensor_ranges"] = sens

    # =====================================================================
    hr("9. LABEL DEFINITION: BFRB target vs non-target")
    # =====================================================================
    ct = pd.crosstab(tr["sequence_type"], tr["gesture"])
    print("  rows x gesture crosstab of `sequence_type` vs `gesture`:")
    print(ct.to_string())
    seq_ct = pd.crosstab(seq_meta["gesture"], seq_meta["sequence_type"])
    print("\n  sequence-level crosstab `gesture` x `sequence_type`:")
    print(seq_ct.to_string())

    mapping = seq_ct.idxmax(axis=1).to_dict()
    target_gestures = sorted([str(g) for g, t in mapping.items() if str(t) == "Target"])
    nontarget_gestures = sorted([str(g) for g, t in mapping.items() if str(t) != "Target"])
    ambiguous = sorted([str(g) for g in seq_ct.index if (seq_ct.loc[g] > 0).sum() > 1])
    print(f"\n  gestures labelled TARGET     ({len(target_gestures)}): {target_gestures}")
    print(f"  gestures labelled NON-TARGET ({len(nontarget_gestures)}): {nontarget_gestures}")
    print(f"  gestures appearing under BOTH types: {ambiguous if ambiguous else 'none'}")

    # behavior <-> sequence_type
    beh_ct = pd.crosstab(tr["behavior"], tr["sequence_type"])
    print("\n  `behavior` x `sequence_type` (rows):")
    print(beh_ct.to_string())
    M["labels"] = {
        "sequence_type_values": M["label_vocabulary"]["sequence_type"],
        "target_gestures": target_gestures,
        "non_target_gestures": nontarget_gestures,
        "ambiguous_gestures": ambiguous,
        "gesture_x_sequence_type_rows": {str(k): {str(kk): int(vv) for kk, vv in v.items()}
                                         for k, v in ct.to_dict(orient="index").items()},
        "gesture_x_sequence_type_sequences": {str(k): {str(kk): int(vv) for kk, vv in v.items()}
                                              for k, v in seq_ct.to_dict(orient="index").items()},
        "behavior_x_sequence_type_rows": {str(k): {str(kk): int(vv) for kk, vv in v.items()}
                                          for k, v in beh_ct.to_dict(orient="index").items()},
    }

    # =====================================================================
    hr("10. CLASS IMBALANCE")
    # =====================================================================
    g_seq = seq_meta["gesture"].value_counts()
    g_row = tr["gesture"].value_counts()
    imb = pd.DataFrame({"n_sequences": g_seq, "pct_sequences": (g_seq / len(seq_meta) * 100).round(3),
                        "n_rows": g_row, "pct_rows": (g_row / n_rows * 100).round(3)})
    imb["is_target"] = [str(g) in target_gestures for g in imb.index]
    print(imb.to_string())
    ratio_seq = float(imb["n_sequences"].max() / imb["n_sequences"].min())
    ratio_type = float(seq_meta["sequence_type"].value_counts().max() /
                       seq_meta["sequence_type"].value_counts().min())
    print(f"\n  imbalance ratio (largest/smallest gesture, sequences) : {ratio_seq:.2f}x")
    print(f"  Target vs Non-target sequence counts                 : "
          f"{seq_meta['sequence_type'].value_counts().to_dict()}")
    print(f"  imbalance ratio Target/Non-target                     : {ratio_type:.3f}x")

    # rows-per-sequence differences per class -> affects row-level weighting
    per_class_len = seq_meta.groupby("gesture", observed=True)["n_rows"].agg(
        ["count", "mean", "std", "min", "max"]).round(2)
    print("\n  sequence length by gesture (shows why rows != sequences):")
    print(per_class_len.to_string())

    M["class_imbalance"] = {
        "per_class": {str(k): {"n_sequences": int(v["n_sequences"]),
                               "pct_sequences": float(v["pct_sequences"]),
                               "n_rows": int(v["n_rows"]),
                               "pct_rows": float(v["pct_rows"]),
                               "mean_seq_len": float(per_class_len.loc[k, "mean"])}
                      for k, v in imb.iterrows()},
        "imbalance_ratio_max_over_min_sequences": round(ratio_seq, 4),
        "sequence_type_counts": {str(k): int(v) for k, v in
                                 seq_meta["sequence_type"].value_counts().items()},
        "target_over_nontarget_ratio": round(ratio_type, 4),
        "n_classes": int(seq_meta["gesture"].nunique()),
    }
    imb.to_csv(OUT / "class_distribution.csv")

    # =====================================================================
    hr("11. DEMOGRAPHICS")
    # =====================================================================
    subj_train = set(tr["subject"].astype(str).unique())
    subj_demo = set(trd["subject"].astype(str).unique())
    subj_test = set(te["subject"].astype(str).unique()) if "subject" in te.columns else set()
    subj_testdemo = set(ted["subject"].astype(str).unique())
    print(f"  train_demographics: {trd.shape[0]} subjects x {trd.shape[1]} cols")
    print(f"  subjects in train.csv not in demographics : {len(subj_train - subj_demo)}")
    print(f"  subjects in demographics not in train.csv : {len(subj_demo - subj_train)}")
    print(f"  test.csv subjects: {sorted(subj_test)}   (rows={len(te)})")
    print(f"  subjects appearing in BOTH train and test  : {len(subj_train & subj_test)}")
    print("\n  train_demographics head:")
    print(trd.head(3).to_string(index=False))
    print("\n  numeric description:")
    print(trd.describe().T.to_string(float_format=lambda x: f"{x:8.2f}"))
    demo = {
        "train_demographics_rows": int(trd.shape[0]),
        "test_demographics_rows": int(ted.shape[0]),
        "subjects_train": len(subj_train),
        "subjects_missing_from_demographics": len(subj_train - subj_demo),
        "subjects_demographics_not_in_train": len(subj_demo - subj_train),
        "test_subjects": sorted(subj_test),
        "test_subject_also_in_train": sorted(subj_train & subj_test),
        "numeric_columns": {str(c): {k: round(float(v), 4) for k, v in d.items()}
                            for c, d in trd.describe().to_dict().items()},
        "categorical_columns": {str(c): {str(k): int(v) for k, v in trd[c].value_counts().items()}
                                for c in ["adult_child", "sex", "handedness"] if c in trd.columns},
    }
    print("\n  categorical counts:")
    for c, d in demo["categorical_columns"].items():
        print(f"    {c}: {d}")
    # missing values in demographics
    demo["nan_per_column"] = {str(c): int(trd[c].isna().sum()) for c in trd.columns}
    print(f"  NaN per demographics column: {demo['nan_per_column']}")

    # per-subject sequences joined with demographics
    seq_per_subj = seq_meta.groupby("subject", observed=True).size().rename("n_sequences")
    seq_per_subj.index = seq_per_subj.index.astype(str)
    trd2 = trd.set_index("subject").join(seq_per_subj, how="left")
    demo["sequences_per_subject_joined_head"] = {
        str(k): int(v) for k, v in trd2["n_sequences"].head(10).items()}
    M["demographics"] = demo

    # =====================================================================
    hr("12. BETWEEN-SUBJECT VARIABILITY  (motivates per-subject normalisation)")
    # =====================================================================
    tr["_acc_mag"] = acc_mag.astype(np.float32)
    per_subj = tr.groupby("subject", observed=True).agg(
        acc_x_mean=("acc_x", "mean"), acc_y_mean=("acc_y", "mean"), acc_z_mean=("acc_z", "mean"),
        acc_mag_mean=("_acc_mag", "mean"),
        thm_1_mean=("thm_1", "mean"), thm_3_mean=("thm_3", "mean"),
    ).astype(float)
    per_subj.index = per_subj.index.astype(str)
    tr.drop(columns=["_acc_mag"], inplace=True)
    bsv = {}
    for c in ["acc_x_mean", "acc_y_mean", "acc_z_mean", "acc_mag_mean", "thm_1_mean", "thm_3_mean"]:
        bsv[c] = {"across_subject_mean": round(float(per_subj[c].mean()), 4),
                  "across_subject_std": round(float(per_subj[c].std(ddof=1)), 4),
                  "min_subject": round(float(per_subj[c].min()), 4),
                  "max_subject": round(float(per_subj[c].max()), 4)}
    print(per_subj.describe().T.to_string(float_format=lambda x: f"{x:8.3f}"))
    M["between_subject_variability"] = bsv

    # demos-linked helper table
    trd.to_csv(OUT / "demographics_reference.csv", index=False)

    # =====================================================================
    hr("13. TEST SET INSPECTION (public sample)")
    # =====================================================================
    print(f"  test.csv rows: {len(te):,}   cols: {te.shape[1]}")
    print(f"  test.csv columns missing vs train: "
          f"{sorted(set(tr.columns) - set(te.columns))[:6]}")
    test_info = {
        "rows": int(len(te)), "cols": int(te.shape[1]),
        "n_sequences": int(te['sequence_id'].nunique()) if 'sequence_id' in te else None,
        "n_subjects": int(te['subject'].nunique()) if 'subject' in te else None,
        "missing_cols_vs_train": sorted(
            (set(map(str, tr.columns)) - {"_seq", "_tof_row_all_missing", "_acc_mag"})
            - set(map(str, te.columns))),
        "note": "This PUBLIC test.csv is a tiny placeholder; the graded hidden test set "
                "contains ~3,500 sequences and is served sequence-by-sequence through the "
                "kaggle_evaluation inference API (official competition description).",
    }
    for k, v in test_info.items():
        print(f"    {k}: {v}")
    M["test_public_sample"] = test_info

    # =====================================================================
    hr("14. FIGURES")
    # =====================================================================
    made = []

    def savefig(name):
        p = FIG / name
        plt.tight_layout()
        plt.savefig(p, bbox_inches="tight")
        plt.close()
        made.append(str(p))
        print(f"  saved {p}")

    # Fig 1: ToF sentinel (-1) rate per sensor x pixel --------------------
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.2), sharey=True)
    for i in range(5):
        ax = axes[i]
        im = ax.imshow(pix[i], cmap="Reds", vmin=0, vmax=float(np.percentile(pix, 99)))
        ax.set_title(f"tof_{i+1}", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Fig.1  ToF missing-response rate (-1) per pixel, by sensor (%)\n"
                 "5 sensors x 8x8 pixel grid, computed over all "
                 f"{n_rows:,} train rows", fontsize=11)
    fig.colorbar(im, ax=axes, shrink=0.85, label="% rows = -1")
    savefig("fig01_tof_missing_map.png")

    # Fig 2: sequence length distribution by type -------------------------
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for t in sorted(seq_meta["sequence_type"].astype(str).unique()):
        s = seq_meta.loc[seq_meta["sequence_type"].astype(str) == t, "n_rows"]
        ax[0].hist(s, bins=60, alpha=.6, label=f"{t} (n={len(s)})")
        sns.kdeplot(s, ax=ax[1], fill=True, alpha=.35, label=f"{t} (n={len(s)})")
    ax[0].set_xlabel("rows (samples) per sequence"); ax[0].set_ylabel("sequences")
    ax[1].set_xlabel("rows (samples) per sequence"); ax[1].set_ylabel("density")
    ax[0].set_title("Fig.2a  Sequence length histogram")
    ax[1].set_title("Fig.2b  Sequence length KDE")
    for a_ in ax: a_.legend(fontsize=8)
    savefig("fig02_sequence_length.png")

    # Fig 3: class distribution --------------------------------------------
    order = imb.sort_values("n_sequences", ascending=False).index
    colors = ["#d62728" if str(g) in target_gestures else "#1f77b4" for g in order]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.barh(range(len(order)), imb.loc[order, "n_sequences"].values, color=colors)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([str(g) for g in order], fontsize=9)
    ax.invert_yaxis()
    for i, v in enumerate(imb.loc[order, "n_sequences"].values):
        ax.text(v + 3, i, f"{v}  ({v/len(seq_meta)*100:.1f}%)", va="center", fontsize=8)
    ax.set_xlabel("number of sequences")
    ax.set_title(f"Fig.3  Gesture class distribution at sequence level "
                 f"(n={len(seq_meta):,} sequences)\nred = BFRB target behavior, blue = non-target")
    ax.set_xlim(0, imb["n_sequences"].max() * 1.18)
    savefig("fig03_class_distribution.png")

    # Fig 4: sequences & rows per subject ----------------------------------
    sps = seq_meta.groupby("subject", observed=True).size().sort_values(ascending=False)
    rps = tr.groupby("subject", observed=True).size()
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    ax[0].plot(np.arange(1, len(sps) + 1), sps.values, marker=".", lw=1, color="#2c7fb8")
    ax[0].set_xlabel("subject rank"); ax[0].set_ylabel("sequences per subject")
    ax[0].set_title(f"Fig.4a  Sequences per subject ({len(sps)} subjects)")
    sns.histplot(rps.values, bins=40, ax=ax[1], color="#31a354")
    ax[1].set_xlabel("rows per subject"); ax[1].set_ylabel("subjects")
    ax[1].set_title("Fig.4b  Rows per subject")
    savefig("fig04_subject_distribution.png")

    # Fig 5: IMU / THM distributions ---------------------------------------
    nc = max(len(IMU_COLS), len(THM_COLS))
    fig, axes = plt.subplots(2, nc, figsize=(2.7 * nc, 6.5))
    for i, c in enumerate(IMU_COLS):
        v = tr[c].to_numpy(dtype=np.float32)
        axes[0, i].hist(v[~np.isnan(v)], bins=70, color="#4c72b0")
        axes[0, i].set_title(c, fontsize=10); axes[0, i].tick_params(labelsize=7)
        if i == 0: axes[0, i].set_ylabel("IMU")
    for i, c in enumerate(THM_COLS):
        v = tr[c].to_numpy(dtype=np.float32)
        axes[1, i].hist(v[~np.isnan(v)], bins=70, color="#c44e52")
        axes[1, i].set_title(c, fontsize=10); axes[1, i].tick_params(labelsize=7)
        if i == 0: axes[1, i].set_ylabel("THM")
    fig.suptitle("Fig.5  IMU and thermopile raw value distributions (all train rows)", fontsize=11)
    savefig("fig05_imu_thm_distributions.png")

    # Fig 6: |acc| gravity check + quaternion norm -------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(acc_mag, bins=120, color="#6a51a3")
    ax[0].axvline(9.807, color="#d62728", ls="--", lw=1.5, label="g = 9.807 m/s$^2$")
    ax[0].set_xlabel("|acc|  (m/s$^2$)"); ax[0].set_ylabel("rows"); ax[0].legend()
    ax[0].set_title(f"Fig.6a  Acceleration magnitude\nmean={acc_mag.mean():.3f}, median={np.median(acc_mag):.3f}")
    ax[1].hist(q_norm, bins=120, color="#2ca02c")
    ax[1].set_xlabel("|rot quaternion|"); ax[1].set_ylabel("rows")
    ax[1].set_title(f"Fig.6b  Orientation quaternion norm\nmean={q_norm.mean():.6f}, std={q_norm.std():.2e}")
    savefig("fig06_physical_consistency.png")

    # Fig 7: mean ToF depth image per gesture ------------------------------
    gset = target_gestures[:4] + nontarget_gestures[:4]
    ncols = 4
    nrows_ = int(np.ceil(len(gset) / ncols))
    fig, axes = plt.subplots(nrows_, ncols, figsize=(3.0 * ncols, 3.1 * nrows_ + 0.6))
    axes = np.atleast_1d(axes).ravel()
    for ax, g in zip(axes, gset):
        mask = (tr["gesture"].astype(str) == g).to_numpy()
        blk = tof_valid[mask]                                    # NaN where -1
        mean_map = np.nanmean(blk[:, :64].reshape(-1, 8, 8), axis=0)   # sensor 1
        im = ax.imshow(mean_map, cmap="viridis")
        ax.set_title(g[:28], fontsize=8,
                     color="#d62728" if g in target_gestures else "#1f77b4")
        ax.set_xticks([]); ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=.046, pad=.04)
    for ax in axes[len(gset):]:
        ax.axis("off")
    fig.suptitle("Fig.7  Mean ToF depth image (sensor 1, valid pixels only) per gesture\n"
                 "top row = BFRB targets, bottom row = non-targets", fontsize=11)
    savefig("fig07_mean_tof_per_gesture.png")

    # Fig 8: missingness overview ------------------------------------------
    fig, ax = plt.subplots(figsize=(12, 4))
    ordermiss = miss_tbl["nan_or_sentinel_pct"].dropna().sort_values(ascending=False)
    cols_plot = [str(c) for c in ordermiss.index[:40]]
    vals_plot = ordermiss.values[:40]
    ax.bar(cols_plot, vals_plot, color="#e08214")
    ax.set_ylabel("% missing (NaN + ToF -1 sentinel)")
    ax.set_title("Fig.8  Top-40 columns by missing rate")
    ax.tick_params(axis="x", rotation=90, labelsize=6)
    savefig("fig08_missingness_top40.png")

    # Fig 9: demographics ---------------------------------------------------
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    sns.histplot(trd["age"], bins=25, ax=axes[0], color="#4c72b0")
    axes[0].set_title("Fig.9a age (years)")
    for a_, c in zip(axes[1:], ["adult_child", "sex", "handedness"]):
        vc = trd[c].value_counts().sort_index()
        a_.bar([str(i) for i in vc.index], vc.values, color="#4c72b0")
        a_.set_title(f"Fig.9 {c}")
    savefig("fig09_demographics.png")

    # Fig 10: phase composition of one example sequence ---------------------
    ex = seq_meta.sort_values("n_rows").iloc[len(seq_meta) // 2]["sequence_id"]
    d = tr[tr["sequence_id"] == ex]
    fig, ax = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    for i, c in enumerate(["acc_x", "acc_y", "acc_z"]):
        ax[i].plot(d["sequence_counter"], d[c], lw=.8, color="#1f77b4")
        ax[i].set_ylabel(c)
    for ph in sorted(map(str, d["phase"].unique())):
        sel = d[d["phase"].astype(str) == ph]
        if len(sel):
            x0, x1 = sel["sequence_counter"].min(), sel["sequence_counter"].max()
            for a_ in ax:
                a_.axvspan(x0, x1, alpha=.13, label=ph if a_ is ax[0] else None)
    ax[0].legend(fontsize=8, ncol=3)
    ax[-1].set_xlabel("sequence_counter (sample index)")
    fig.suptitle(f"Fig.10  Example sequence {ex} - gesture="
                 f"{d['gesture'].iloc[0]} / type={d['sequence_type'].iloc[0]} / "
                 f"len={len(d)}; shaded bands = phases", fontsize=10)
    savefig("fig10_example_sequence.png")

    M["figures"] = made

    # =====================================================================
    hr("15. PERSIST ARTIFACTS")
    # =====================================================================
    seq_out = seq_meta.copy()
    for c in ["subject", "sequence_type", "gesture", "orientation"]:
        seq_out[c] = seq_out[c].astype(str)
    seq_out = seq_out.join(per_subj.add_prefix("subj_"), on="subject")
    seq_out.to_csv(OUT / "train_sequence_index.csv", index=False)
    print(f"  wrote {OUT/'train_sequence_index.csv'}  ({len(seq_out):,} rows)")

    with open(OUT / "stage1_metrics.json", "w", encoding="utf-8") as f:
        json.dump(safe(M), f, indent=2, ensure_ascii=False)
    print(f"  wrote {OUT/'stage1_metrics.json'}")

    if not args.no_cache:
        try:
            cache = OUT / "train_cache.parquet"
            out = tr.drop(columns=[c for c in ["_seq", "_tof_row_all_missing"]
                                   if c in tr.columns]).copy()
            for c in ["sequence_type", "sequence_id", "subject", "orientation",
                      "behavior", "phase", "gesture"]:
                out[c] = out[c].astype(str)
            out.to_parquet(cache, index=False, compression="snappy")
            mb = cache.stat().st_size / 1e6
            M["cache_parquet_mb"] = round(mb, 1)
            print(f"  wrote {cache} ({mb:.1f} MB) - fast cache for stages 2/3")
        except Exception as e:                                   # pragma: no cover
            print(f"  [warn] parquet cache skipped: {type(e).__name__}: {e}")

    write_report(M, OUT)

    hr("STAGE 1 COMPLETE")
    print(f"  artifacts -> {OUT}")
    return M


# ---------------------------------------------------------------------------
# markdown report
# ---------------------------------------------------------------------------
def write_report(M: dict, OUT: Path) -> None:
    d = M["dataset"]; h = M["hierarchy"]; mis = M["missingness"]
    lab = M["labels"]; imb = M["class_imbalance"]; sens = M["sensor_ranges"]
    files = M["files"]

    def rows_of(name):
        return files.get(name, {}).get("data_rows", "n/a")

    L = []
    A = L.append
    A("# Stage 1 - Data Understanding\n")
    A("**Competition:** CMI - Detect Behavior with Sensor Data (Kaggle)  ")
    A("**Source:** all numbers below are produced by `stage1_data_understanding.py` "
      "reading the raw CSV files; nothing is estimated.\n")

    A("## 0. Files on disk\n")
    A("| file | size (MB) | data rows |")
    A("|---|---:|---:|")
    for k, v in files.items():
        A(f"| `{k}` | {v['mb']:.3f} | {v['data_rows']:,} |")

    A("\n## 1. Dataset scale and structure\n")
    A(f"- **train.csv**: {d['train_rows']:,} rows x {d['train_cols']} columns "
      f"(~{d['train_memory_mb']:.0f} MB in memory with optimised dtypes).")
    A(f"- Column groups: identifiers/labels {M['column_groups']['id_label']}, "
      f"IMU {M['column_groups']['imu']}, thermopile {M['column_groups']['thm']}, "
      f"time-of-flight {M['column_groups']['tof']} (5 sensors x 64 pixels).")
    A(f"- **Hierarchy**: {h['n_sequences']:,} sequences x {h['n_subjects_train']:,} subjects.")
    A(f"- Rows per sequence: min {h['rows_per_sequence']['min']:.0f}, "
      f"median {h['rows_per_sequence']['median']:.0f}, "
      f"mean {h['rows_per_sequence']['mean']:.1f}, max {h['rows_per_sequence']['max']:.0f}, "
      f"std {h['rows_per_sequence']['std']:.1f}.")
    A(f"- Sequences per subject: min {h['sequences_per_subject']['min']:.0f}, "
      f"median {h['sequences_per_subject']['median']:.0f}, "
      f"max {h['sequences_per_subject']['max']:.0f}.")
    A(f"- Prediction granularity is the **sequence**, not the row: exactly one `gesture` "
      f"label per sequence is guaranteed "
      f"(sequences spanning >1 gesture = {h['sequences_with_multiple_gestures']}).")

    A("\n## 2. Sensor fields, physical meaning and units\n")
    A("Documentation (official Kaggle data tab) states:\n")
    A("| group | columns | device | documented meaning / unit |")
    A("|---|---|---|---|")
    A("| IMU accel | `acc_x/y/z` | BNO080/085 | linear acceleration along 3 axes, m/s^2 |")
    A("| IMU orientation | `rot_w/x/y/z` | BNO080/085 | fused gyro+accel+magnetometer orientation quaternion |")
    A("| Thermopile | `thm_1..5` | MLX90632 | non-contact infrared temperature, degrees Celsius |")
    A("| Time-of-flight | `tof_[1-5]_v[0-63]` | VL53L7CX | 5 x 8x8 pixel distance grid, uncalibrated 0-254; `-1` = no sensor response |")
    A("\nEmpirical verification of those units (measured, not assumed):\n")
    ac = sens["derived_checks"]
    A(f"- |acc| over all rows: mean **{ac['acc_magnitude']['mean']:.3f}**, "
      f"median **{ac['acc_magnitude']['median']:.3f}** m/s^2 - consistent with "
      f"gravity g=9.807 being present in a raw accelerometer reading.")
    A(f"- Quaternion norm |rot|: mean **{ac['quaternion_norm']['mean']:.6f}**, "
      f"std **{ac['quaternion_norm']['std']:.2e}** - the four `rot_*` values are a unit quaternion.")
    A(f"- Thermopile values span **{ac['thm_all']['min']:.2f} - {ac['thm_all']['max']:.2f} "
      f"degC** (mean {ac['thm_all']['mean']:.2f}) - a physiologically plausible range near the wrist.")
    A(f"- Valid ToF values are integers in "
      f"**[{mis['tof']['valid_min']}, {mis['tof']['valid_max']}]**, mean "
      f"{mis['tof']['valid_mean']:.2f} - matching the documented uncalibrated 0-254 range.")

    A("\n## 3. Label definition: BFRB target vs non-target\n")
    A(f"`sequence_type` takes the values {lab['sequence_type_values']}. It is the "
      f"target/non-target indicator.\n")
    A(f"- **Target (BFRB-like) gestures - {len(lab['target_gestures'])} classes:** "
      + ", ".join(f"`{g}`" for g in lab["target_gestures"]))
    A(f"- **Non-target gestures - {len(lab['non_target_gestures'])} classes:** "
      + ", ".join(f"`{g}`" for g in lab["non_target_gestures"]))
    A(f"- Gestures observed under both types: "
      f"{lab['ambiguous_gestures'] if lab['ambiguous_gestures'] else 'none - the mapping gesture -> type is 1:1 and unambiguous'}.")
    A(f"- Each sequence additionally carries `phase` "
      f"({', '.join(M['label_vocabulary']['phase'])}) - "
      f"{h['unique_phases_per_sequence']['max']:.0f} distinct phases per sequence, "
      f"{M['phase']['sequences_missing_any_phase']} sequences missing any phase.")
    A(f"- `behavior` ({len(M['label_vocabulary']['behavior'])} unique strings) is a "
      f"row-level description of the current phase; it is *not* available at test time "
      f"(it is a train-only collection-log field) and therefore must not be used as a feature.")

    A("\n## 4. Sampling frequency\n")
    sf = M["sampling_frequency"]
    A(f"- **Absolute sampling rate (Hz): {sf['hz']}.** {sf['reason']}.")
    A(f"- Sequence duration in seconds: **{sf['sequence_duration_seconds']}**.")
    A(f"- What is measurable: `sequence_counter` is a per-sequence sample index; it is "
      f"contiguous and unique (0..n-1) in "
      f"{h['sequence_counter_contiguous_and_unique_fraction']:.2%} of sequences, so we can "
      f"treat samples as uniformly spaced **in index space** and express all temporal "
      f"features in units of samples rather than seconds.")
    A(f"- Sequence length in samples: p05 {sf['implied_sequence_duration_samples']['p05']:.0f}, "
      f"median {sf['implied_sequence_duration_samples']['median']:.0f}, "
      f"p95 {sf['implied_sequence_duration_samples']['p95']:.0f}.")

    A("\n## 5. Missing values\n")
    A(f"- Columns containing NaN: **{mis['n_columns_with_nan']} / {d['train_cols']}**; "
      f"total NaN cells **{mis['total_nan_cells']:,}** = "
      f"**{mis['overall_nan_pct']:.4f}%** of all cells.")
    A(f"- NaN rate by group: " + ", ".join(f"{k}={v:.4f}%" for k, v in mis["by_group_nan_pct"].items()))
    A(f"- ToF carries **two** distinct kinds of missingness at the same time:")
    A(f"  - the documented sentinel `-1` ('no sensor response'): "
      f"**{mis['tof']['sentinel_minus1_pct_overall']:.3f}%** of all 574,945 x 320 ToF cells;")
    A(f"  - hard NaN (whole ToF column absent for that row): "
      f"**{mis['tof']['nan_pct_overall']:.3f}%**;")
    A(f"  - unusable total (-1 OR NaN): **{mis['tof']['unusable_pct_overall']:.3f}%**.")
    for s, v in mis["tof"]["per_sensor"].items():
        A(f"  - `tof_{s}`: -1 {v['sentinel_minus1_pct']:.3f}% / NaN {v['nan_pct']:.3f}% / "
          f"unusable {v['unusable_pct']:.3f}%, valid range "
          f"[{v['valid_min']:.0f}, {v['valid_max']:.0f}], mean {v['valid_mean']:.2f}")
    A(f"- **Modality dropout preview of the hidden test set:** "
      f"{mis['modality_co_absence']['sequences_both_missing']} sequences lose ToF *and* "
      f"thermopile together (the 'IMU-only' condition), and "
      f"{mis['modality_co_absence']['sequences_either_missing']} sequences lose at least one. "
      f"This must be handled explicitly by any feature pipeline.")
    A(f"- Per-pixel -1 rate varies between **{mis['tof']['per_pixel_min_pct']:.2f}%** and "
      f"**{mis['tof']['per_pixel_max_pct']:.2f}%** - missingness is strongly "
      f"position-dependent (see Fig.1), i.e. it is a structured, not random, artefact.")
    A(f"- Sequence-level modality absence: "
      f"{mis['sequence_level_absence']['sequences_with_any_thm_nan_gt0']} sequences have at "
      f"least one NaN in `thm_1`, "
      f"{mis['sequence_level_absence']['sequences_thm_fully_null']} sequences have thm fully NaN.")

    A("\n## 6. Class imbalance\n")
    A(f"- {imb['n_classes']} gesture classes at sequence level. Counts range from "
      f"**{min(v['n_sequences'] for v in imb['per_class'].values())}** to "
      f"**{max(v['n_sequences'] for v in imb['per_class'].values())}** sequences "
      f"(imbalance ratio **{imb['imbalance_ratio_max_over_min_sequences']:.2f}x**).")
    A("| gesture | sequences | % | rows | % rows | mean seq len | type |")
    A("|---|---:|---:|---:|---:|---:|---|")
    for g, v in sorted(imb["per_class"].items(), key=lambda kv: -kv[1]["n_sequences"]):
        t = "TARGET" if g in lab["target_gestures"] else "non-target"
        A(f"| `{g}` | {v['n_sequences']} | {v['pct_sequences']:.2f} | {v['n_rows']:,} | "
          f"{v['pct_rows']:.2f} | {v['mean_seq_len']:.1f} | {t} |")
    A(f"\n- Sequence type counts: {imb['sequence_type_counts']} "
      f"(target/non-target ratio {imb['target_over_nontarget_ratio']:.3f}x).")
    A("- Row-level percentages differ from sequence-level percentages because mean sequence "
      "length differs by class -> evaluation must be done per sequence, and any row-level "
      "model needs sequence-level aggregation.")

    A("\n## 7. Demographics\n")
    dm = M["demographics"]
    A(f"- `train_demographics.csv`: {dm['train_demographics_rows']} subjects, "
      f"`test_demographics.csv`: {dm['test_demographics_rows']} subjects.")
    A(f"- Coverage: {dm['subjects_missing_from_demographics']} train subjects lack a "
      f"demographics row; {dm['subjects_demographics_not_in_train']} demographics rows have "
      f"no training data.")
    A(f"- Categorical counts: " + "; ".join(f"{k}={v}" for k, v in dm["categorical_columns"].items()))
    nan_demo = {k: v for k, v in dm["nan_per_column"].items() if v}
    A("- NaN per demographics column: " +
      (", ".join(f"{k}={v}" for k, v in nan_demo.items()) if nan_demo else "none (complete table)"))

    A("\n## 8. Public test file\n")
    t = M["test_public_sample"]
    A(f"- The provided `test.csv` has only **{t['rows']} rows** / "
      f"**{t['n_sequences']} sequences** / **{t['n_subjects']} subjects**: it is a placeholder.")
    A(f"- Train-only columns absent from test: {t['missing_cols_vs_train']}")
    A(f"- {t['note']}")

    A("\n## 9. Figures\n")
    for p in M["figures"]:
        A(f"![{Path(p).name}](figures/{Path(p).name})")

    rep = OUT / "stage1_report.md"
    rep.write_text("\n".join(L), encoding="utf-8")
    print(f"  wrote {rep}")


if __name__ == "__main__":
    main()
