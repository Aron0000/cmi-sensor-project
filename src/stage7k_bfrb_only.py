# -*- coding: utf-8 -*-
"""
Stage 7k - Train ONLY on the 8 BFRB classes (paper's actual task).

The paper's H-F1 = macro-F1 over the 8 BFRB gestures only. Our previous
runs trained on all 18 gestures, diluting the BFRB classes with 10
distractor actions. This script filters to BFRB-only sequences and
re-trains the ensemble on the true task.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score

import sys
sys.path.insert(0, str(Path(__file__).parent))
from champion_models import MultiBranchCNN, _train

ROOT = Path("E:/cmi-detect")
CACHE = ROOT / "outputs/stage1/train_cache.parquet"
DEMO = ROOT / "cmi-detect-behavior-with-sensor-data/train_demographics.csv"
OUT = ROOT / "outputs/stage7k"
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
    Xs, ids, subj, gest, ori = [], [], [], [], []
    for sid, g in df.groupby("sequence_id", observed=True):
        acc = g[ACC].to_numpy(np.float32)
        q = g[Q].to_numpy(np.float32)
        nq = np.linalg.norm(q, axis=1, keepdims=True)
        q = q / np.maximum(nq, 1e-8)
        gw = quat_rotate(q, acc)
        dyn = acc - gw
        jerk = np.vstack([np.zeros((1, 3), np.float32), np.diff(acc, axis=0)])
        ang = np.vstack([np.zeros((1, 3), np.float32), np.diff(q[:, 1:], axis=0)])
        acc_mag = np.linalg.norm(acc, axis=1, keepdims=True)
        ang_mag = np.linalg.norm(ang, axis=1, keepdims=True)
        thm = g[THM].to_numpy(np.float32)
        ch = np.concatenate([acc, dyn, jerk, acc_mag, q, ang, ang_mag, thm], 1)
        s = g["subject"].iloc[0]
        if handed.get(s, 1) == 0:
            ch[:, 0] = -ch[:, 0]; ch[:, 6] = -ch[:, 6]
            ch[:, 12] = -ch[:, 13]
        ch = np.nan_to_num(ch, nan=0.0, posinf=0.0, neginf=0.0)
        ch = ch[-MAXLEN:] if len(ch) >= MAXLEN else np.concatenate(
            [np.tile(ch[:1], (MAXLEN - len(ch), 1)), ch], 0)
        Xs.append(ch); ids.append(sid); subj.append(s)
        gest.append(g["gesture"].iloc[0]); ori.append(g["orientation"].iloc[0])
    return (np.stack(Xs).astype(np.float32), np.array(ids),
            np.array(subj), np.array(gest), np.array(ori))


def main():
    t0 = time.time()
    print("[load] ...")
    df = pd.read_parquet(CACHE)
    df = df[~df["subject"].astype(str).isin(BAD)]
    # FILTER to BFRB-only
    df = df[df["gesture"].isin(TARGET)]
    demo = pd.read_csv(DEMO).set_index("subject")
    handed = demo["handedness"].to_dict()
    classes = sorted(df["gesture"].unique())
    c2i = {c: i for i, c in enumerate(classes)}
    print(f"[load] BFRB-only {df.shape}, {len(classes)} classes ({time.time()-t0:.0f}s)")

    print("[series] ...")
    X, ids2, subj2, gest2, ori2 = build_series(df, handed)
    y = np.array([c2i[g] for g in gest2])
    print(f"[series] X={X.shape} ({time.time()-t0:.0f}s)")

    folds = list(StratifiedGroupKFold(5, shuffle=True,
                                      random_state=SEED).split(
                                          np.arange(len(y)), y, groups=subj2))

    N, L, C = X.shape
    K = len(classes)
    members = []
    for seed in (42, 43, 44):
        print(f"[mbcnn seed={seed}] ...")
        P = _train(MultiBranchCNN, X, y, folds, K,
                   epochs=120, bs=64, lr=4e-4, seed=seed)
        members.append(P)
        np.save(OUT / f"mbcnn_{seed}.npy", P)
        print(f"  seed={seed} done ({time.time()-t0:.0f}s)")

    P_ens = np.mean(members, axis=0)
    np.save(OUT / "P_ens.npy", P_ens)
    np.save(OUT / "y.npy", y)
    np.save(OUT / "groups.npy", subj2)
    json.dump(dict(classes=classes, target=TARGET,
                   ori_classes=sorted(df["orientation"].unique())),
              open(OUT / "meta.json", "w"), indent=2)

    hf1 = f1_score(y, P_ens.argmax(1), average="macro")
    print(f"[BFRB-ENSEMBLE] argmax H-F1(8类) = {hf1:.4f}")
    print(f"[done] {OUT} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
