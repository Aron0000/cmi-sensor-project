# -*- coding: utf-8 -*-
"""
Stage 7g - End-to-end differentiable constrained decoding.

The key novelty vs OriOT: instead of training the model with plain
cross-entropy and then post-processing with Hungarian assignment, we add a
GROUP-LEVEL OT ASSIGNMENT LOSS during training. Each batch is grouped by
subject, and for each subject we run a differentiable Sinkhorn assignment
over the protocol slot multiset, back-propagating the assignment cost into
the model.

Loss = CE(row) + alpha * OT(group)

Run:  ./.venv/Scripts/python.exe src/stage7g_e2e.py
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score

import sys
sys.path.insert(0, str(Path(__file__).parent))
from champion_models import MultiBranchCNN, _fold_scale
from sinkhorn_layer import sinkhorn

ROOT = Path("E:/cmi-detect")
CACHE = ROOT / "outputs/stage1/train_cache.parquet"
DEMO = ROOT / "cmi-detect-behavior-with-sensor-data/train_demographics.csv"
OUT = ROOT / "outputs/stage7g"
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


def build_slot_multiset(y_subject, classes):
    """Protocol slot multiset for one subject: each gesture appears its
    protocol count times (we use the ground-truth counts here, which is the
    supervised setting for training)."""
    counts = np.bincount(y_subject, minlength=len(classes))
    slots = np.repeat(np.arange(len(classes)), counts)
    return slots


def ot_group_loss(logits, y_subj, classes, alpha=0.5, eps=0.1):
    """Group OT loss for one subject's logits."""
    n = len(y_subj)
    slots = build_slot_multiset(y_subj, classes)
    m = len(slots)
    logp = torch.log_softmax(logits, dim=1)
    slot_logp = logp[:, slots]
    cost = -slot_logp
    row_marg = torch.ones(n, device=logits.device)
    col_marg = torch.ones(m, device=logits.device)
    P = sinkhorn(cost, row_marg, col_marg, eps=eps, iters=15)
    return (P * cost).sum() / n


def main():
    t0 = time.time()
    print("[load] ...")
    df = pd.read_parquet(CACHE)
    df = df[~df["subject"].astype(str).isin(BAD)]
    demo = pd.read_csv(DEMO).set_index("subject")
    handed = demo["handedness"].to_dict()
    classes = sorted(df["gesture"].unique())
    c2i = {c: i for i, c in enumerate(classes)}
    print(f"[load] {df.shape} ({time.time()-t0:.0f}s)")

    print("[series] ...")
    X, ids2, subj2, gest2, ori2 = build_series(df, handed)
    y = np.array([c2i[g] for g in gest2])

    folds = list(StratifiedGroupKFold(5, shuffle=True,
                                      random_state=SEED).split(
                                          np.arange(len(y)), y, groups=subj2))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[dev] {dev}")

    P_ens = np.zeros((len(y), len(classes)), np.float32)
    EPOCHS = 25
    ALPHA = 0.5   # OT loss weight
    OT_EVERY = 5  # add group OT loss every N epochs (cost control)

    for f, (tr, va) in enumerate(folds):
        mu = np.nanmean(X[tr].reshape(-1, X.shape[-1]), 0)
        sd = np.nanstd(X[tr].reshape(-1, X.shape[-1]), 0) + 1e-6
        Xtr = np.nan_to_num((X[tr] - mu) / sd)
        Xva = np.nan_to_num((X[va] - mu) / sd)
        Xtr_t = torch.tensor(Xtr); ytr_t = torch.tensor(y[tr]).long()
        Xva_t = torch.tensor(Xva)
        model = MultiBranchCNN(X.shape[-1], len(classes)).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=3e-4)
        ce = nn.CrossEntropyLoss(label_smoothing=0.05)

        # group training indices by subject for OT loss
        tr_groups = subj2[tr]
        unique_subj = np.unique(tr_groups)

        for ep in range(EPOCHS):
            model.train()
            perm = np.random.RandomState(SEED + ep).permutation(len(tr))
            # plain CE over all rows
            for i in range(0, len(perm), 128):
                b = perm[i:i + 128]
                xb = Xtr_t[b].to(dev); yb = ytr_t[b].to(dev)
                opt.zero_grad()
                out = model(xb)
                loss_ce = ce(out, yb)
                loss = loss_ce
                # group OT loss only every OT_EVERY epochs, and only on a
                # small subset of subjects (keeps the differentiable signal
                # while bounding the runtime)
                if ep % OT_EVERY == 0:
                    loss_ot = torch.tensor(0.0, device=dev)
                    for s in unique_subj[:2]:
                        sidx = tr[tr_groups == s]
                        if len(sidx) < 2:
                            continue
                        sb = sidx[np.random.RandomState(0).permutation(len(sidx))[:24]]
                        xb_s = torch.tensor(np.nan_to_num((X[sb] - mu) / sd))
                        logits_s = model(xb_s.to(dev))
                        loss_ot = loss_ot + ot_group_loss(
                            logits_s, y[sb], classes, alpha=ALPHA)
                    loss = loss + ALPHA * loss_ot / 2.0
                loss.backward(); opt.step()
            if ep % 10 == 0 or ep == EPOCHS - 1:
                model.eval()
                with torch.no_grad():
                    pv = []
                    for i in range(0, len(Xva), 256):
                        pv.append(torch.softmax(
                            model(Xva_t[i:i+256].to(dev)), 1).cpu().numpy())
                    pv = np.concatenate(pv)
                    acc = accuracy_score(y[va], pv.argmax(1))
                    print(f"  fold{f} ep{ep} acc={acc:.4f} ({time.time()-t0:.0f}s)")
        model.eval()
        with torch.no_grad():
            pv = []
            for i in range(0, len(Xva), 256):
                pv.append(torch.softmax(
                    model(Xva_t[i:i+256].to(dev)), 1).cpu().numpy())
            P_ens[va] = np.concatenate(pv)
        print(f"fold{f} done acc={accuracy_score(y[va], P_ens[va].argmax(1)):.4f}")

    acc_all = accuracy_score(y, P_ens.argmax(1))
    print(f"[E2E] overall argmax acc = {acc_all:.4f}")

    np.save(OUT / "P_e2e.npy", P_ens)
    np.save(OUT / "y.npy", y)
    np.save(OUT / "groups.npy", subj2)
    pd.DataFrame({"gesture": [classes[i] for i in y],
                  "orientation": ori2}).to_csv(OUT / "meta.csv")
    json.dump(dict(classes=classes, target=TARGET,
                   ori_classes=sorted(df["orientation"].unique())),
              open(OUT / "meta.json", "w"), indent=2)
    print(f"[done] {OUT} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
