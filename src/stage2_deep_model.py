# -*- coding: utf-8 -*-
"""
Stage 2 (extension) - Deep sequence model baseline for CMI Detect.

Complements the LightGBM baseline (stage2_modeling.py) with a neural sequence
model, following the *preprocessing ideas* of the reference notebook
(quaternion -> gravity-removed linear acceleration, angular velocity, jerk):
  * 1D-CNN front-end over the time axis
  * BiLSTM temporal encoder
  * linear head -> 18 gesture classes

Same validation protocol as the GBT baseline: GroupKFold(n_splits=5) grouped by
`subject` (no leakage). Uses the RTX 2080 via CUDA when available.
All numbers come from running this script on the real train.csv.

Dependencies: torch (CUDA), numpy, pandas, scipy, scikit-learn, matplotlib
Run:  cd /e/cmi-detect && ./.venv/Scripts/python.exe stage2_deep_model.py
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore")

DATA = Path("E:/cmi-detect/cmi-detect-behavior-with-sensor-data")
CACHE = Path("E:/cmi-detect/outputs/stage1/train_cache.parquet")
STAGE2 = Path("E:/cmi-detect/outputs/stage2")
OUT = Path("E:/cmi-detect/outputs/stage2_deep")
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(parents=True, exist_ok=True)

IMU = ["acc_x", "acc_y", "acc_z", "rot_w", "rot_x", "rot_y", "rot_z"]
THM = [f"thm_{i}" for i in range(1, 6)]
TOF_SENSORS = list(range(1, 6))
TOF = [f"tof_{s}_v{p}" for s in TOF_SENSORS for p in range(64)]

SEED = 42
N_SPLITS = 5
T_MAX = 250          # truncate/pad sequences to this length
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(SEED)
np.random.seed(SEED)


# ----------------------------------------------------------------------------
# Preprocessing (notebook-inspired): quaternion -> linear accel, ang. velocity, jerk
# ----------------------------------------------------------------------------
def quat_to_rotmat(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.zeros((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - z * w)
    R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w)
    R[:, 2, 1] = 2 * (y * z + x * w)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def qconj(q):
    c = q.copy()
    c[:, 1:] *= -1
    return c


def qmult(a, b):
    w = a[:, 0] * b[:, 0] - a[:, 1] * b[:, 1] - a[:, 2] * b[:, 2] - a[:, 3] * b[:, 3]
    x = a[:, 0] * b[:, 1] + a[:, 1] * b[:, 0] + a[:, 2] * b[:, 3] - a[:, 3] * b[:, 2]
    y = a[:, 0] * b[:, 2] - a[:, 1] * b[:, 3] + a[:, 2] * b[:, 0] + a[:, 3] * b[:, 1]
    z = a[:, 0] * b[:, 3] + a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1] + a[:, 3] * b[:, 0]
    return np.stack([w, x, y, z], axis=1)


def build_seq_tensor(g):
    """Return a (C, T_MAX) numpy array of engineered channels for one sequence."""
    acc = g[["acc_x", "acc_y", "acc_z"]].to_numpy(dtype=np.float64)   # (N,3)
    q = g[["rot_w", "rot_x", "rot_y", "rot_z"]].to_numpy(dtype=np.float64)
    N = len(g)

    # gravity-removed linear acceleration
    la = acc.copy()
    qv = q.copy()
    valid_q = ~np.isnan(q).any(axis=1)
    if valid_q.sum() > 3:
        R = quat_to_rotmat(qv[valid_q])
        g_body = 9.81 * R[:, 2, :]                       # third row of R
        la[valid_q] = acc[valid_q] - g_body

    # angular velocity from quaternion derivative (dt treated as 1 sample)
    ang = np.zeros((N, 3))
    if valid_q.sum() > 3:
        qv2 = qv[valid_q]
        q_prev = qv2[:-1]
        dq = np.diff(qv2, axis=0)
        omega = 2.0 * qmult(qconj(q_prev), dq)[:, 1:4]
        sub = ang[valid_q].copy()
        sub[1:] = omega
        ang[valid_q] = sub

    # jerk = derivative of linear acceleration
    jerk = np.zeros((N, 3))
    jerk[1:] = np.diff(la, axis=0)

    # thermopile (5) and ToF per-sensor mean (5)
    thm = g[THM].to_numpy(dtype=np.float64)              # (N,5)
    thm_mask = 1.0 if np.isfinite(thm).any() else 0.0
    thm = np.nan_to_num(thm, nan=0.0)

    tof = g[TOF].to_numpy(dtype=np.float64)              # (N,320)
    tof = np.where(tof == -1, np.nan, tof)
    tof = np.nan_to_num(tof, nan=0.0)
    tof_mean = tof.reshape(N, 5, 64).mean(axis=2)        # (N,5)
    tof_mask = 1.0 if np.abs(tof_mean).sum() > 0 else 0.0

    # assemble channels: 3+3+3 + 3(acc raw) + 5(thm) + 5(tof) + 2 masks = 24
    chans = np.concatenate([
        la,                                   # 3
        ang,                                  # 3
        jerk,                                 # 3
        acc,                                  # 3
        thm,                                  # 5
        tof_mean,                             # 5
        np.full((N, 1), thm_mask),            # 1
        np.full((N, 1), tof_mask),            # 1
    ], axis=1).T                              # (C, N)

    # truncate / pad to T_MAX
    C, T = chans.shape
    out = np.zeros((C, T_MAX), dtype=np.float32)
    if T >= T_MAX:
        out = chans[:, :T_MAX].astype(np.float32)
    else:
        out[:, :T] = chans.astype(np.float32)
    return out


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
class SeqDataset(Dataset):
    def __init__(self, tensors, labels):
        self.tensors = tensors          # list of (C, T) numpy
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return torch.from_numpy(self.tensors[i].copy()), int(self.labels[i])


def collate(batch):
    xs, ys = zip(*batch)
    xs = [x.T for x in xs]   # (T, C) so pad_sequence pads the time axis
    xpad = torch.nn.utils.rnn.pad_sequence(xs, batch_first=True, padding_value=0.0)
    xpad = xpad.transpose(1, 2).contiguous()   # (B, C, T)
    return xpad, torch.tensor(ys, dtype=torch.long)


# ----------------------------------------------------------------------------
# Model: 1D-CNN + BiLSTM
# ----------------------------------------------------------------------------
class CMISeqNet(nn.Module):
    def __init__(self, C, n_classes):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(C, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(128, 64, batch_first=True, bidirectional=True, num_layers=1)
        self.head = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, n_classes))

    def forward(self, x):
        z = self.conv(x)                  # (B,128,T')
        z = z.transpose(1, 2)            # (B,T',128)
        out, _ = self.lstm(z)            # (B,T',128)
        out = out.mean(dim=1)            # (B,128)
        return self.head(out)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    t0 = time.time()
    print(f"[device] {DEVICE}"
          + (f" ({torch.cuda.get_device_name(0)})" if DEVICE == "cuda" else ""))

    # load
    if CACHE.exists():
        df = pd.read_parquet(CACHE)
    else:
        df = pd.read_csv(DATA / "train.csv", low_memory=False)
    df[TOF] = df[TOF].replace(-1, np.nan)

    # class mapping must match GBT (alphabetical LabelEncoder order)
    classes = json.load(open(STAGE2 / "label_classes.json", encoding="utf-8"))
    n_classes = len(classes)
    g2i = {c: i for i, c in enumerate(classes)}

    # build per-sequence tensors in groupby(sort=False) order (matches GBT OOF order)
    seqs, labels, groups = [], [], []
    for sid, g in df.groupby("sequence_id", sort=False, observed=True):
        seqs.append(build_seq_tensor(g))
        labels.append(g2i[g["gesture"].iloc[0]])
        groups.append(g["subject"].iloc[0])
    labels = np.array(labels)
    groups = np.array(groups)
    C = seqs[0].shape[0]
    print(f"[data] sequences={len(seqs)}  channels={C}  classes={n_classes}  subjects={len(set(groups))}")

    # optional cache of tensors
    torch.save({"seqs": seqs, "labels": labels, "groups": groups, "classes": classes},
               OUT / "seq_tensors.pt")
    print(f"[data] cached tensors -> {OUT/'seq_tensors.pt'}")

    gkf = GroupKFold(n_splits=N_SPLITS)
    oof = np.zeros((len(labels), n_classes))
    fold_macro, fold_sizes = [], []
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(seqs, labels, groups=groups)):
        tr_idx, va_idx = np.array(tr_idx), np.array(va_idx)
        ytr = labels[tr_idx]
        # per-CLASS balanced weights (length n_classes) for CrossEntropyLoss.weight
        present = np.unique(ytr)
        cw_present = compute_class_weight("balanced", classes=present, y=ytr)
        w_full = np.ones(n_classes, dtype=np.float32)
        for c, wv in zip(present, cw_present):
            w_full[c] = wv
        w = torch.tensor(w_full, dtype=torch.float32, device=DEVICE)

        ds_tr = SeqDataset([seqs[i] for i in tr_idx], ytr)
        ds_va = SeqDataset([seqs[i] for i in va_idx], labels[va_idx])
        dl_tr = DataLoader(ds_tr, batch_size=64, shuffle=True, collate_fn=collate)
        dl_va = DataLoader(ds_va, batch_size=128, shuffle=False, collate_fn=collate)

        model = CMISeqNet(C, n_classes).to(DEVICE)
        crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40)

        best_macro, best_state, patience = 0.0, None, 8
        for epoch in range(40):
            model.train()
            for xb, yb in dl_tr:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                opt.zero_grad()
                loss = crit(model(xb), yb)
                loss.backward()
                opt.step()
            sched.step()
            # val macro-F1 (no grad)
            model.eval()
            all_p, all_y = [], []
            with torch.no_grad():
                for xb, yb in dl_va:
                    xb = xb.to(DEVICE)
                    p = model(xb).argmax(1).cpu().numpy()
                    all_p.append(p); all_y.append(yb.numpy())
            macro = f1_score(np.concatenate(all_y), np.concatenate(all_p), average="macro")
            if macro > best_macro:
                best_macro, best_state, patience = macro, {k: v.detach().cpu() for k, v in model.state_dict().items()}, 8
            else:
                patience -= 1
                if patience == 0:
                    break
        # restore best and compute OOF
        model.load_state_dict(best_state)
        model.eval()
        all_p, all_pb = [], []
        with torch.no_grad():
            for xb, yb in dl_va:
                xb = xb.to(DEVICE)
                pb = torch.softmax(model(xb), 1).cpu().numpy()
                all_pb.append(pb); all_p.append(pb.argmax(1))
        oof[va_idx] = np.concatenate(all_pb)
        pred = np.concatenate(all_p)
        macro = f1_score(labels[va_idx], pred, average="macro")
        fold_macro.append(macro)
        fold_sizes.append((len(tr_idx), len(va_idx)))
        print(f"[fold {fold}] val_seq={len(va_idx)}  best_val_macro-F1={macro:.4f}  ({time.time()-t0:.0f}s)")

    oof_pred = oof.argmax(1)
    macro_oof = f1_score(labels, oof_pred, average="macro")
    print(f"[OOF] overall macro-F1 = {macro_oof:.4f}  "
          f"(mean fold {np.mean(fold_macro):.4f} +/- {np.std(fold_macro):.4f})")

    per_class_f1 = f1_score(labels, oof_pred, average=None, labels=range(n_classes))

    # compare with GBT baseline
    gbt = json.load(open(STAGE2 / "stage2_metrics.json", encoding="utf-8"))
    print(f"[compare] GBT OOF macro-F1 = {gbt['lgbm_oof_macro_f1']}  |  Deep OOF macro-F1 = {macro_oof:.4f}")

    # save artifacts
    np.save(OUT / "oof_pred.npy", oof_pred)
    np.save(OUT / "oof_proba.npy", oof)
    np.save(OUT / "y_true.npy", labels)
    np.save(OUT / "groups_subject.npy", groups.astype(str))
    metrics = {
        "model": "1D-CNN + BiLSTM (PyTorch, CUDA)" if DEVICE == "cuda" else "1D-CNN + BiLSTM (PyTorch, CPU)",
        "device": DEVICE,
        "channels": C,
        "t_max": T_MAX,
        "preprocessing": "quaternion gravity removal -> linear accel; angular velocity; jerk; thm; tof-mean; masks",
        "validation": "GroupKFold(n_splits=5) grouped by subject (identical folds as GBT)",
        "metric": "macro F1",
        "deep_oof_macro_f1": round(float(macro_oof), 4),
        "gbt_oof_macro_f1": gbt["lgbm_oof_macro_f1"],
        "deep_fold_macro_f1": [round(float(v), 4) for v in fold_macro],
        "deep_fold_mean": round(float(np.mean(fold_macro)), 4),
        "deep_fold_std": round(float(np.std(fold_macro)), 4),
        "fold_sizes": [list(map(int, s)) for s in fold_sizes],
        "per_class_f1": {classes[i]: round(float(per_class_f1[i]), 4) for i in range(n_classes)},
        "gbt_per_class_f1": gbt["per_class_f1"],
        "runtime_sec": round(time.time() - t0, 1),
    }
    with open(OUT / "stage2_deep_metrics.json", "w") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # confusion matrix (row-normalized)
    cm = confusion_matrix(labels, oof_pred, labels=range(n_classes))
    cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n_classes)); ax.set_yticks(range(n_classes))
    ax.set_xticklabels(classes, rotation=90, fontsize=7)
    ax.set_yticklabels(classes, fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Deep model confusion matrix (row-norm) — macro-F1={macro_oof:.3f}")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(OUT / "figures" / "fig01_confusion_matrix.png", dpi=130); plt.close(fig)

    # per-class F1: GBT vs Deep grouped bars
    order = np.argsort(per_class_f1)
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(order)); w = 0.4
    gbt_pc = np.array([gbt["per_class_f1"][classes[i]] for i in order])
    deep_pc = per_class_f1[order]
    ax.barh(x - w/2, gbt_pc, height=w, label="LightGBM", color="#2c7fb8")
    ax.barh(x + w/2, deep_pc, height=w, label="CNN+BiLSTM", color="#d95f0e")
    ax.set_yticks(x); ax.set_yticklabels([classes[i] for i in order], fontsize=7)
    ax.set_xlabel("Per-class F1 (OOF, GroupKFold by subject)")
    ax.set_title("Per-class F1: LightGBM vs CNN+BiLSTM baseline")
    ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "figures" / "fig02_gbt_vs_deep_f1.png", dpi=130); plt.close(fig)

    print(f"[done] total runtime {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
