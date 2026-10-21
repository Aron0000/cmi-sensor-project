# -*- coding: utf-8 -*-
"""
Stage 6a - orientation (posture) prediction.

Why this matters
----------------
The released train.csv carries an `orientation` column that the released test
file does not, and the winning solutions exploited it. Its structure is very
strong: every (subject, gesture, orientation) cell holds exactly 2 sequences.
Decoding inside orientation buckets is worth far more than a gesture-level
quota, but it needs orientation to be *predicted* accurately, so the accuracy
of this model is the bottleneck of the whole pipeline.

Posture is essentially determined by the direction of gravity in the device
frame, so the key features are the accelerometer vector rotated into the world
frame via the orientation quaternion.

Run:  ./.venv/Scripts/python.exe stage6a_orientation.py
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path("E:/cmi-detect")
CACHE = ROOT / "outputs/stage1/train_cache.parquet"
OUT = ROOT / "outputs/stage6"
OUT.mkdir(parents=True, exist_ok=True)
BAD = ["SUBJ_045235", "SUBJ_019262"]
SEED = 42


def quat_rotate(q, v):
    """Rotate vectors v (N,3) by quaternions q (N,4) = (w,x,y,z)."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    t = 2.0 * np.cross(np.stack([x, y, z], 1), v)
    return v + w[:, None] * t + np.cross(np.stack([x, y, z], 1), t)


def build_sequence_features(df):
    """Per-sequence features for posture classification."""
    acc = df[["acc_x", "acc_y", "acc_z"]].to_numpy(np.float32)
    quat = df[["rot_w", "rot_x", "rot_y", "rot_z"]].to_numpy(np.float32)
    # normalise the quaternion (guard against numerical drift)
    nq = np.linalg.norm(quat, axis=1, keepdims=True)
    quat = quat / np.maximum(nq, 1e-8)

    g = quat_rotate(quat, acc)                      # gravity in the WORLD frame
    gdev = quat_rotate(np.stack([quat[:, 0], -quat[:, 1], -quat[:, 2],
                                 -quat[:, 3]], 1), acc)   # inverse rotation

    thm = df[[f"thm_{i}" for i in range(1, 6)]].to_numpy(np.float32)
    tofcols = [c for c in df.columns if c.startswith("tof_")]

    parts = {}
    for tag, M in [("acc", acc), ("quat", quat), ("grav", g), ("gdev", gdev),
                   ("thm", thm)]:
        parts[f"{tag}_mean"] = M.mean(0) if False else None
    # (aggregate with pandas groupby instead, cheaper and aligned)
    frame = pd.DataFrame({
        "sequence_id": df["sequence_id"].to_numpy(),
        "subject": df["subject"].astype(str).to_numpy(),
        "orientation": df["orientation"].to_numpy(),
        "gesture": df["gesture"].to_numpy(),
    })
    for i, nm in enumerate(["x", "y", "z"]):
        frame[f"acc_{nm}"] = acc[:, i]
        frame[f"grav_{nm}"] = g[:, i]
        frame[f"gdev_{nm}"] = gdev[:, i]
    for i, nm in enumerate(["w", "x", "y", "z"]):
        frame[f"q_{nm}"] = quat[:, i]
    for i in range(5):
        frame[f"thm_{i+1}"] = thm[:, i]
    frame["acc_mag"] = np.linalg.norm(acc, axis=1)
    frame["grav_mag"] = np.linalg.norm(g, axis=1)
    # ToF response rate is informative about posture (hand near / away from body)
    tof = df[tofcols].to_numpy(np.float32)
    frame["tof_missing"] = (tof == -1).mean(1)
    frame["tof_mean"] = np.where(tof == -1, np.nan, tof).mean(1) if tof.size else 0.0

    g = frame.groupby("sequence_id", observed=True)
    agg = g.agg(
        subject=("subject", "first"),
        orientation=("orientation", "first"),
        gesture=("gesture", "first"),
        n_rows=("acc_x", "size"),
        **{f"{c}_mean": (c, "mean") for c in
           ["acc_x", "acc_y", "acc_z", "grav_x", "grav_y", "grav_z",
            "gdev_x", "gdev_y", "gdev_z", "q_w", "q_x", "q_y", "q_z",
            "acc_mag", "grav_mag", "tof_missing", "tof_mean"] +
           [f"thm_{i}" for i in range(1, 6)]},
        **{f"{c}_std": (c, "std") for c in
           ["grav_x", "grav_y", "grav_z", "gdev_x", "gdev_y", "gdev_z",
            "acc_x", "acc_y", "acc_z", "acc_mag"]},
        **{f"{c}_first": (c, "first") for c in ["grav_x", "grav_y", "grav_z"]},
        **{f"{c}_last": (c, "last") for c in ["grav_x", "grav_y", "grav_z"]},
        **{f"{c}_med": (c, "median") for c in ["grav_x", "grav_y", "grav_z"]},
    )
    # posture is mostly static: the median gravity direction is the cleanest cue
    for a, b in [("grav_x", "grav_y"), ("grav_y", "grav_z"), ("grav_x", "grav_z")]:
        agg[f"ang_{a}_{b}"] = np.degrees(np.arctan2(agg[f"{a}_med"], agg[f"{b}_med"]))
    agg["grav_mag_med"] = np.sqrt(agg["grav_x_med"] ** 2 + agg["grav_y_med"] ** 2
                                  + agg["grav_z_med"] ** 2)
    return agg.reset_index()


def main():
    t0 = time.time()
    df = pd.read_parquet(CACHE)
    df = df[~df["subject"].astype(str).isin(BAD)]
    print(f"[data] rows={len(df)} subjects={df['subject'].nunique()}")

    agg = build_sequence_features(df)
    print(f"[features] sequences={len(agg)} n_features={agg.shape[1] - 4}"
          f"  ({time.time() - t0:.0f}s)")

    y = agg["orientation"].astype("category")
    groups = agg["subject"].astype(str).to_numpy()
    drop = ["sequence_id", "subject", "orientation", "gesture"]
    X = agg.drop(columns=drop).astype(np.float32)
    print(f"[classes] {list(y.cat.categories)}")

    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    yc = y.cat.codes.to_numpy()
    oof = np.zeros((len(X), len(y.cat.categories)), dtype=np.float32)
    fold_acc = []
    for f, (tr, va) in enumerate(skf.split(X, yc, groups=groups)):
        m = lgb.LGBMClassifier(
            objective="multiclass", num_class=len(y.cat.categories),
            n_estimators=1500, learning_rate=0.04, num_leaves=63,
            min_child_samples=20, subsample=0.85, subsample_freq=1,
            colsample_bytree=0.8, reg_lambda=1.0,
            verbose=-1, random_state=SEED, n_jobs=-1)
        m.fit(X.iloc[tr], yc[tr],
              eval_set=[(X.iloc[va], yc[va])],
              callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[va] = m.predict_proba(X.iloc[va])
        fold_acc.append(accuracy_score(yc[va], oof[va].argmax(1)))
        print(f"  fold {f}: acc={fold_acc[-1]:.4f}  best_iter={m.best_iteration_}")

    pred = oof.argmax(1)
    acc = accuracy_score(yc, pred)
    print(f"\n[orientation OOF accuracy] {acc:.4f}  "
          f"(folds {[round(a, 4) for a in fold_acc]})  "
          f"mean_fold={np.mean(fold_acc):.4f}  sd={np.std(fold_acc, ddof=1):.4f}")
    print("\n[confusion] rows=true, cols=pred")
    print(pd.DataFrame(confusion_matrix(yc, pred),
                       index=list(y.cat.categories),
                       columns=list(y.cat.categories)).to_string())

    np.save(OUT / "orientation_oof_proba.npy", oof)
    np.save(OUT / "orientation_oof_pred.npy", pred)
    json.dump({"classes": list(y.cat.categories),
               "seq_ids": list(agg["sequence_id"]),
               "subjects": list(groups),
               "oof_accuracy": float(acc),
               "fold_acc": [float(a) for a in fold_acc],
               "n_features": int(X.shape[1])},
              open(OUT / "orientation_meta.json", "w"), indent=2)
    print(f"[saved] {OUT}")


if __name__ == "__main__":
    main()
