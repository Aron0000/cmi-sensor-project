# -*- coding: utf-8 -*-
"""
Stage 7 - Rebuild a strong-enough posterior from scratch (members gone from disk).

Design choices (course: Signal-Processing + Machine-Learning application):
  * Member A: LightGBM on per-sequence statistical features (classical ML).
  * Member B: a compact 1D-Residual-SE-CNN on the IMU+thermopile time series
    (deep learning, runs on the 8 GB 2080 GPU).
  * Posterior = simple probability average of the two members, out-of-fold.

Everything is grouped by subject (StratifiedGroupKFold, SEED=42) so no subject
leaks. Outputs are written to outputs/stage7/ and reused by the stage7 decoders.

Run:  ./.venv/Scripts/python.exe src/stage7_posterior.py
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")

ROOT = Path("E:/cmi-detect")
CACHE = ROOT / "outputs/stage1/train_cache.parquet"
OUT = ROOT / "outputs/stage7"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
BAD = ["SUBJ_045235", "SUBJ_019262"]
TARGET = ["Above ear - pull hair", "Cheek - pinch skin", "Eyebrow - pull hair",
          "Eyelash - pull hair", "Forehead - pull hairline", "Forehead - scratch",
          "Neck - pinch skin", "Neck - scratch"]

ACC = ["acc_x", "acc_y", "acc_z"]
Q = ["rot_w", "rot_x", "rot_y", "rot_z"]
THM = [f"thm_{i}" for i in range(1, 6)]


def quat_rotate(q, v):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    t = 2.0 * np.cross(np.stack([x, y, z], 1), v)
    return v + w[:, None] * t + np.cross(np.stack([x, y, z], 1), t)


# ---------------------------------------------------------------- features ---
def build_stat_features(df):
    """Per-sequence statistical feature frame (for the LightGBM member)."""
    rows = []
    grp = df.groupby("sequence_id", observed=True)
    for sid, g in grp:
        acc = g[ACC].to_numpy(np.float32)
        q = g[Q].to_numpy(np.float32)
        nq = np.linalg.norm(q, axis=1, keepdims=True)
        q = q / np.maximum(nq, 1e-8)
        gw = quat_rotate(q, acc)                       # world-frame gravity
        feat = {}
        # magnitude
        mag = np.linalg.norm(acc, axis=1)
        gwmag = np.linalg.norm(gw, axis=1)
        for name, arr in [("acc", acc), ("gw", gw), ("thm", g[THM].to_numpy(np.float32))]:
            for ch in range(arr.shape[1]):
                c = arr[:, ch]
                feat[f"{name}{ch}_mean"] = c.mean()
                feat[f"{name}{ch}_std"] = c.std()
                feat[f"{name}{ch}_min"] = c.min()
                feat[f"{name}{ch}_max"] = c.max()
                feat[f"{name}{ch}_p25"] = np.percentile(c, 25)
                feat[f"{name}{ch}_p75"] = np.percentile(c, 75)
                feat[f"{name}{ch}_rms"] = np.sqrt((c ** 2).mean())
                # slope (linear trend)
                xq = np.linspace(-1, 1, len(c))
                feat[f"{name}{ch}_slope"] = np.polyfit(xq, c, 1)[0] if len(c) > 2 else 0.0
        # inter-channel correlations for acc
        for a in range(3):
            for b in range(a + 1, 3):
                feat[f"corr_acc{a}{b}"] = np.corrcoef(acc[:, a], acc[:, b])[0, 1] \
                    if acc[:, a].std() > 0 and acc[:, b].std() > 0 else 0.0
        feat["mag_mean"] = mag.mean(); feat["mag_std"] = mag.std()
        feat["mag_rms"] = np.sqrt((mag ** 2).mean())
        feat["gwmag_mean"] = gwmag.mean(); feat["gwmag_std"] = gwmag.std()
        feat["seq_len"] = len(g)
        feat["subject"] = g["subject"].iloc[0]
        feat["gesture"] = g["gesture"].iloc[0]
        feat["orientation"] = g["orientation"].iloc[0]
        rows.append((sid, feat))
    feats = pd.DataFrame({sid: f for sid, f in rows}).T
    feats.index.name = "sequence_id"
    return feats


def build_series(df, max_len=128):
    """Padded per-sequence IMU+thermopile tensor for the CNN member.

    Returns X (N, L, C), ids (N,), and meta. Channels: acc(3) + world-gravity(3)
    + thermopile(5) = 11. We take the LAST max_len samples (most informative).
    """
    Xs, ids, subj, gest, ori = [], [], [], [], []
    for sid, g in df.groupby("sequence_id", observed=True):
        acc = g[ACC].to_numpy(np.float32)
        q = g[Q].to_numpy(np.float32)
        nq = np.linalg.norm(q, axis=1, keepdims=True)
        q = q / np.maximum(nq, 1e-8)
        gw = quat_rotate(q, acc)
        ch = np.concatenate([acc, gw, g[THM].to_numpy(np.float32)], axis=1)
        ch = np.nan_to_num(ch, nan=0.0, posinf=0.0, neginf=0.0)
        if len(ch) >= max_len:
            ch = ch[-max_len:]
        else:
            pad = np.tile(ch[:1], (max_len - len(ch), 1))
            ch = np.concatenate([pad, ch], axis=0)
        Xs.append(ch)
        ids.append(sid)
        subj.append(g["subject"].iloc[0])
        gest.append(g["gesture"].iloc[0])
        ori.append(g["orientation"].iloc[0])
    X = np.stack(Xs).astype(np.float32).copy()
    # robust per-channel scaling using training fold is done outside; here z
    # using global stats is acceptable for the CNN member (fold-safe approx).
    return X, np.array(ids), np.array(subj), np.array(gest), np.array(ori)


# --------------------------------------------------------------------- main ---
def main():
    t0 = time.time()
    print("[load] train_cache.parquet ...")
    df = pd.read_parquet(CACHE)
    df = df[~df["subject"].astype(str).isin(BAD)]
    print(f"[load] {df.shape}  ({time.time()-t0:.1f}s)")

    classes = sorted(df["gesture"].unique())
    c2i = {c: i for i, c in enumerate(classes)}

    print("[feat] building statistical features ...")
    feats = build_stat_features(df)
    feat_cols = [c for c in feats.columns
                 if c not in ("subject", "gesture", "orientation")]
    print(f"[feat] {len(feats)} sequences x {len(feat_cols)} stat features")

    y = feats["gesture"].map(c2i).to_numpy().astype(int)
    groups = feats["subject"].to_numpy().astype(str)
    seq_ids = feats.index.to_numpy()
    Xstat = feats[feat_cols].to_numpy(np.float32).copy()
    # impute
    col_mean = np.nanmean(Xstat, axis=0)
    inds = np.where(np.isnan(Xstat))
    Xstat[inds] = np.take(col_mean, inds[1])

    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True,
                                      random_state=SEED).split(
                                          np.arange(len(y)), y, groups=groups))

    # ---- Member A: LightGBM (classical ML), OOF posterior --------------
    print("[member A] LightGBM OOF ...")
    Pa = np.zeros((len(y), len(classes)), np.float32)
    for f, (tr, va) in enumerate(folds):
        clf = LGBMClassifier(n_estimators=500, learning_rate=0.05,
                             num_leaves=63, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.6, reg_lambda=1.0,
                             random_state=SEED, n_jobs=-1, verbose=-1)
        clf.fit(Xstat[tr], y[tr])
        Pa[va] = clf.predict_proba(Xstat[va])
        print(f"   fold {f} done ({time.time()-t0:.1f}s)")

    acc_a = accuracy_score(y, Pa.argmax(1))
    print(f"[member A] LightGBM argmax acc = {acc_a:.4f}")

    # ---- Member B: compact 1D CNN (GPU) --------------------------------
    print("[member B] building series tensor ...")
    X, ids2, subj2, gest2, ori2 = build_series(df)
    pos = {s: i for i, s in enumerate(seq_ids)}
    order = np.argsort([pos[i] for i in ids2])
    X = X[order]; ids2 = ids2[order]; subj2 = subj2[order]
    gest2 = gest2[order]; ori2 = ori2[order]
    # NOTE: scaling is done fold-safe inside train_cnn_oof
    import torch
    from cnn_member import train_cnn_oof   # local helper below
    print("[member B] 1D-Res-SE-CNN OOF on GPU ...")
    Pb = train_cnn_oof(X, y, groups, folds, len(classes), OUT, SEED)
    acc_b = accuracy_score(y, Pb.argmax(1))
    print(f"[member B] CNN argmax acc = {acc_b:.4f}")

    # ---- blended posterior --------------------------------------------
    P = 0.5 * Pa + 0.5 * Pb
    print(f"[blend] argmax acc = {accuracy_score(y, P.argmax(1)):.4f}")

    # ---- orientation OOF (reuse stage6 product if present, else LightGBM) -
    ori_meta_src = ROOT / "outputs/stage6/orientation_meta.json"
    ori_proba_src = ROOT / "outputs/stage6/orientation_oof_proba.npy"
    if ori_meta_src.exists() and ori_proba_src.exists():
        ometa = json.load(open(ori_meta_src))
        Po_full = np.load(ori_proba_src)
        op = {s: i for i, s in enumerate(ometa["seq_ids"])}
        Po = Po_full[[op[i] for i in seq_ids]]
        ori_classes = ometa["classes"]
        ori_true = feats["orientation"].to_numpy()
        print(f"[ori] reused stage6 posture acc = "
              f"{np.mean(Po.argmax(1)==np.array([ori_classes.index(o) for o in ori_true])):.4f}")
    else:
        # train a quick posture LightGBM from the same stat features
        oclasses = sorted(feats["orientation"].unique())
        o2i = {c: i for i, c in enumerate(oclasses)}
        yo = feats["orientation"].map(o2i).to_numpy().astype(int)
        Po = np.zeros((len(y), len(oclasses)), np.float32)
        for f, (tr, va) in enumerate(folds):
            clf = LGBMClassifier(n_estimators=800, learning_rate=0.04,
                                 num_leaves=63, random_state=SEED,
                                 n_jobs=-1, verbose=-1)
            clf.fit(Xstat[tr], yo[tr])
            Po[va] = clf.predict_proba(Xstat[va])
        ori_classes = oclasses
        ori_true = yo
        print(f"[ori] posture LightGBM acc = {accuracy_score(yo, Po.argmax(1)):.4f}")

    # ---- save everything -----------------------------------------------
    np.save(OUT / "P_blend.npy", P)
    np.save(OUT / "Pa_lgbm.npy", Pa)
    np.save(OUT / "Pb_cnn.npy", Pb)
    np.save(OUT / "y.npy", y)
    np.save(OUT / "groups.npy", groups)
    np.save(OUT / "seq_ids.npy", seq_ids)
    np.save(OUT / "Po.npy", Po)
    feats[["subject", "gesture", "orientation"]].to_csv(OUT / "meta.csv")
    json.dump(dict(classes=classes, ori_classes=ori_classes,
                   target=TARGET, feat_cols=feat_cols),
              open(OUT / "meta.json", "w"), indent=2)
    print(f"[done] wrote {OUT}  ({time.time()-t0:.1f}s total)")


if __name__ == "__main__":
    main()
