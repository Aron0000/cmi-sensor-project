# -*- coding: utf-8 -*-
"""
Stage 7c - Champion-inspired posterior rebuild.

Adopts the 1st-place CMI solution's most effective, GPU-feasible tricks:

  * remove_gravity_from_acc -> "dynamic" IMU signal (the ***2 features)
  * jerk, angular velocity, rotation-angle derived channels
  * handedness mirroring (left-handed: flip acc_x, flip rot y/z)
  * pad/crop to ~120 (94th-pct) sequence length
  * multi-branch CNN (independent first layers per feature group)
  * a CNN-GRU member for decorrelation
  * AdamW lr=4e-4, CosineAnnealingWarmRestarts, ~120 epochs
  * group-by-subject 5-fold OOF

Run:  ./.venv/Scripts/python.exe src/stage7c_champion_posterior.py
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score
from lightgbm import LGBMClassifier

ROOT = Path("E:/cmi-detect")
CACHE = ROOT / "outputs/stage1/train_cache.parquet"
DEMO = ROOT / "cmi-detect-behavior-with-sensor-data/train_demographics.csv"
OUT = ROOT / "outputs/stage7c"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
BAD = ["SUBJ_045235", "SUBJ_019262"]
TARGET = ["Above ear - pull hair", "Cheek - pinch skin", "Eyebrow - pull hair",
          "Eyelash - pull hair", "Forehead - pull hairline", "Forehead - scratch",
          "Neck - pinch skin", "Neck - scratch"]

ACC = ["acc_x", "acc_y", "acc_z"]
Q = ["rot_w", "rot_x", "rot_y", "rot_z"]
THM = [f"thm_{i}" for i in range(1, 6)]
MAXLEN = 120


def quat_rotate(q, v):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    t = 2.0 * np.cross(np.stack([x, y, z], 1), v)
    return v + w[:, None] * t + np.cross(np.stack([x, y, z], 1), t)


def build_series(df, handed):
    """Champion-style per-sequence tensor.

    Channels (C):
      acc(3) + acc_dyn(3, gravity removed) + jerk(3) + acc_mag(1)
      + rot(4) + ang_vel(3) + ang_mag(1)
      + thm(5)
    => 23 channels.
    """
    Xs, ids, subj, gest, ori = [], [], [], [], []
    for sid, g in df.groupby("sequence_id", observed=True):
        acc = g[ACC].to_numpy(np.float32)
        q = g[Q].to_numpy(np.float32)
        nq = np.linalg.norm(q, axis=1, keepdims=True)
        q = q / np.maximum(nq, 1e-8)
        gw = quat_rotate(q, acc)                 # world-frame gravity
        acc_dyn = acc - gw                         # remove_gravity_from_acc
        # jerk = temporal diff of acceleration
        jerk = np.vstack([np.zeros((1, 3), np.float32),
                          np.diff(acc, axis=0)])
        # angular velocity from quaternion diff
        ang = np.vstack([np.zeros((1, 3), np.float32),
                         np.diff(q[:, 1:], axis=0)])
        acc_mag = np.linalg.norm(acc, axis=1, keepdims=True)
        ang_mag = np.linalg.norm(ang, axis=1, keepdims=True)
        thm = g[THM].to_numpy(np.float32)
        ch = np.concatenate([acc, acc_dyn, jerk, acc_mag,
                             q, ang, ang_mag, thm], axis=1)
        # handedness mirror
        s = g["subject"].iloc[0]
        if handed.get(s, 1) == 0:   # left-handed -> mirror
            ch[:, 0] = -ch[:, 0]     # flip acc_x
            ch[:, 6] = -ch[:, 6]     # flip jerk_x
            ch[:, 11] = -ch[:, 12]  # flip rot y (index 12), rot z (13)
            ch[:, 12] = -ch[:, 13]
        ch = np.nan_to_num(ch, nan=0.0, posinf=0.0, neginf=0.0)
        if len(ch) >= MAXLEN:
            ch = ch[-MAXLEN:]
        else:
            pad = np.tile(ch[:1], (MAXLEN - len(ch), 1))
            ch = np.concatenate([pad, ch], axis=0)
        Xs.append(ch)
        ids.append(sid)
        subj.append(s)
        gest.append(g["gesture"].iloc[0])
        ori.append(g["orientation"].iloc[0])
    return (np.stack(Xs).astype(np.float32), np.array(ids),
            np.array(subj), np.array(gest), np.array(ori))


def build_stat(df):
    rows = []
    for sid, g in df.groupby("sequence_id", observed=True):
        acc = g[ACC].to_numpy(np.float32)
        q = g[Q].to_numpy(np.float32)
        nq = np.linalg.norm(q, axis=1, keepdims=True)
        q = q / np.maximum(nq, 1e-8)
        gw = quat_rotate(q, acc)
        dyn = acc - gw
        f = {}
        for name, arr in [("acc", acc), ("dyn", dyn), ("thm", g[THM].to_numpy(np.float32))]:
            for c in range(arr.shape[1]):
                v = arr[:, c]
                f[f"{name}{c}_mean"] = np.nanmean(v)
                f[f"{name}{c}_std"] = np.nanstd(v)
                f[f"{name}{c}_max"] = np.nanmax(v)
                f[f"{name}{c}_min"] = np.nanmin(v)
                f[f"{name}{c}_rms"] = np.sqrt(np.nanmean(v ** 2))
        f["seq_len"] = len(g)
        f["subject"] = g["subject"].iloc[0]
        f["gesture"] = g["gesture"].iloc[0]
        f["orientation"] = g["orientation"].iloc[0]
        rows.append((sid, f))
    feats = pd.DataFrame({sid: f for sid, f in rows}).T
    feats.index.name = "sequence_id"
    return feats


def main():
    t0 = time.time()
    print("[load] ...")
    df = pd.read_parquet(CACHE)
    df = df[~df["subject"].astype(str).isin(BAD)]
    demo = pd.read_csv(DEMO).set_index("subject")
    handed = demo["handedness"].to_dict()
    print(f"[load] {df.shape}  ({time.time()-t0:.1f}s)")

    classes = sorted(df["gesture"].unique())
    c2i = {c: i for i, c in enumerate(classes)}

    # ---- LightGBM member (champion-style stats, incl. dynamic acc) -----
    print("[stat] building features ...")
    feats = build_stat(df)
    feat_cols = [c for c in feats.columns
                 if c not in ("subject", "gesture", "orientation")]
    y = feats["gesture"].map(c2i).to_numpy().astype(int)
    groups = feats["subject"].to_numpy().astype(str)
    seq_ids = feats.index.to_numpy()
    Xstat = np.nan_to_num(feats[feat_cols].to_numpy(np.float32).copy())

    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True,
                                      random_state=SEED).split(
                                          np.arange(len(y)), y, groups=groups))

    print("[member A] LightGBM ...")
    Pa = np.zeros((len(y), len(classes)), np.float32)
    for f, (tr, va) in enumerate(folds):
        clf = LGBMClassifier(n_estimators=600, learning_rate=0.05,
                             num_leaves=63, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.6, reg_lambda=1.0,
                             random_state=SEED, n_jobs=-1, verbose=-1)
        clf.fit(Xstat[tr], y[tr])
        Pa[va] = clf.predict_proba(Xstat[va])
        print(f"   fold {f} ({time.time()-t0:.0f}s)")
    print(f"[member A] acc={accuracy_score(y, Pa.argmax(1)):.4f}")

    # ---- Deep members ---------------------------------------------------
    print("[series] building champion tensor ...")
    X, ids2, subj2, gest2, ori2 = build_series(df, handed)
    pos = {s: i for i, s in enumerate(seq_ids)}
    order = np.argsort([pos[i] for i in ids2])
    X = X[order]
    # keep y/groups/Pa aligned with the (now reordered) tensor rows
    y = y[order]; groups = groups[order]; Pa = Pa[order]
    # recompute folds on the reordered labels (same seed -> same group split)
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True,
                                      random_state=SEED).split(
                                          np.arange(len(y)), y, groups=groups))

    import torch
    from champion_models import train_cnn_oof, train_grunet_oof
    print("[member B] multi-branch CNN ...")
    Pb = train_cnn_oof(X, y, groups, folds, len(classes), epochs=60, seed=SEED)
    print(f"[member B] CNN acc={accuracy_score(y, Pb.argmax(1)):.4f}")

    print("[member C] CNN-GRU ...")
    Pc = train_grunet_oof(X, y, groups, folds, len(classes), epochs=50, seed=SEED)
    print(f"[member C] GRU acc={accuracy_score(y, Pc.argmax(1)):.4f}")

    # ---- ensemble (logit-style weighted average) ------------------------
    P = (0.3 * Pa + 0.4 * Pb + 0.3 * Pc)
    print(f"[ensemble] argmax acc={accuracy_score(y, P.argmax(1)):.4f}")

    # ---- orientation (reuse stage6) -------------------------------------
    ometa_src = ROOT / "outputs/stage6/orientation_meta.json"
    opro_src = ROOT / "outputs/stage6/orientation_oof_proba.npy"
    if ometa_src.exists():
        ometa = json.load(open(ometa_src))
        Po_full = np.load(opro_src)
        op = {s: i for i, s in enumerate(ometa["seq_ids"])}
        Po = Po_full[[op[i] for i in seq_ids]]
        ori_classes = ometa["classes"]
        print(f"[ori] reused posture acc="
              f"{np.mean(Po.argmax(1)==np.array([ori_classes.index(o) for o in feats['orientation']])):.4f}")
    else:
        ori_classes = sorted(feats["orientation"].unique())
        o2i = {c: i for i, c in enumerate(ori_classes)}
        yo = feats["orientation"].map(o2i).to_numpy().astype(int)
        Po = np.zeros((len(y), len(ori_classes)), np.float32)
        for f, (tr, va) in enumerate(folds):
            clf = LGBMClassifier(n_estimators=800, learning_rate=0.04,
                                 num_leaves=63, random_state=SEED,
                                 n_jobs=-1, verbose=-1)
            clf.fit(Xstat[tr], yo[tr]); Po[va] = clf.predict_proba(Xstat[va])

    np.save(OUT / "P_ens.npy", P)
    np.save(OUT / "Pa_lgbm.npy", Pa)
    np.save(OUT / "Pb_cnn.npy", Pb)
    np.save(OUT / "Pc_gru.npy", Pc)
    np.save(OUT / "Po.npy", Po)
    np.save(OUT / "y.npy", y)
    np.save(OUT / "groups.npy", groups)
    np.save(OUT / "seq_ids.npy", seq_ids)
    feats[["subject", "gesture", "orientation"]].to_csv(OUT / "meta.csv")
    json.dump(dict(classes=classes, ori_classes=ori_classes, target=TARGET),
              open(OUT / "meta.json", "w"), indent=2)
    print(f"[done] {OUT}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
