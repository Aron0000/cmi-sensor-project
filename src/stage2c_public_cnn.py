# -*- coding: utf-8 -*-
"""
Stage 2c - Public-benchmark-aligned multi-branch 1D-CNN for CMI Detect.

WHY THIS SCRIPT EXISTS
----------------------
Our earlier models scored macro-F1(18) 0.6887 / H-F1 0.8110 (LightGBM) and
macro-F1(18) 0.5108 / H-F1 0.6887 (CNN+BiLSTM).  Public single-model
references report OOF *hierarchical* F1 of 0.8785-0.8813 (full sensors) and
0.8336 (IMU only).  The gap is therefore ~0.07 H-F1, and it is concentrated
entirely in the 8-way BFRB discrimination (our binary Target/Non-Target F1 is
already 0.972 - saturated).

This script re-implements the *public reference recipe* (see REFERENCES below)
so that the comparison is apples-to-apples, then adds two of our own
improvements on top.

REFERENCES (public, retrieved 2026-10-05)
-----------------------------------------
[1] chronoscop/kaggle-CMI-solution, script/cmi-1d-cnn_I2nfinit3y.py
    - 39 input channels (IMU 14 + THM 5 + ToF 20), seq_len=100, 'pre' pad/truncate
    - ResidualSECNNBlock branches + ToF gate; AdamW lr1e-3 wd3e-3; 160 epochs;
      cosine + 20-epoch warmup; EMA 0.99; jitter/scale/drift/TimeStretch/TimeShift/
      sensor-dropout; MixUp+CutMix alpha=0.4; channel-masking p=0.25
    - reported OOF 0.8800 / Public LB 0.861 / Private LB 0.836
    - IMU-only variant OOF 0.8336
[2] Yamato-Arai/kaggle-cmi-detect-behavior-2nd-place-solution (metric.py + utils.py)
    - official metric: H-F1 = 0.5*F1_binary(Target vs Non-Target)
                            + 0.5*macroF1(8 BFRB + collapsed "non_target")
    - features: rot_6d, angular_vel (time_delta=1/200), linear_acc
[3] l1ghtsource (gold) README: ToF -1 -> 255 then /255; NO per-sequence
    normalisation; seq_len=120; sliding-window statistics / euler / 6d-quat /
    filtering were all reported as *unsuccessful*
[4] Kaggle overview page: half of the hidden test set is IMU-only.

DIFFERENCES FROM THE PUBLIC RECIPE (our own changes, all ablations logged)
-------------------------------------------------------------------------
(D1) Per-fold StandardScaler instead of global  -> removes any cross-fold
     statistics leakage (public fits on all timesteps).
(D2) Optional auxiliary head for sequence_type (Target/Non-Target) with the
     official H-F1 used as the early-stopping criterion (public used H-F1 too,
     but our earlier runs optimised plain macro-F1 - that was the wrong target).
(D3) Evaluation of BOTH full-sensor and IMU-only from ONE model (ToF/THM
     channels zeroed), so the hidden-test IMU-only condition is measured
     cleanly rather than "half-masked" as in [1].

Dependencies: torch (CUDA), numpy, pandas, scipy, scikit-learn, matplotlib
Run (smoke):  ./.venv/Scripts/python.exe stage2c_public_cnn.py --epochs 2 --folds 1
Run (full):   ./.venv/Scripts/python.exe stage2c_public_cnn.py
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
from scipy.interpolate import interp1d
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "cmi-detect-behavior-with-sensor-data"
CACHE = ROOT / "outputs/stage1/train_cache.parquet"
OUT = ROOT / "outputs/stage2c"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(parents=True, exist_ok=True)

THM = [f"thm_{i}" for i in range(1, 6)]
TOF_SENSORS = list(range(1, 6))

# subjects whose device was worn upside-down (independently detected in
# investigate_stage2b.py, and also removed by the public reference [1])
BAD_SUBJECTS = ["SUBJ_045235", "SUBJ_019262"]

TARGET_GESTURES = [
    "Above ear - pull hair", "Cheek - pinch skin", "Eyebrow - pull hair",
    "Eyelash - pull hair", "Forehead - pull hairline", "Forehead - scratch",
    "Neck - pinch skin", "Neck - scratch",
]

SEED = 42
IMU_DIM = 14
TOF_DIM = 25
N_CH = IMU_DIM + TOF_DIM          # 39
SEQ_LEN = 100


# ---------------------------------------------------------------------------
# Metric (official, from [2])
# ---------------------------------------------------------------------------
def hierarchical_f1(y_true_names, y_pred_names):
    tb = np.array([g in TARGET_GESTURES for g in y_true_names])
    pb = np.array([g in TARGET_GESTURES for g in y_pred_names])
    f_bin = f1_score(tb, pb, pos_label=True, zero_division=0)
    ct = [g if g in TARGET_GESTURES else "non_target" for g in y_true_names]
    cp = [g if g in TARGET_GESTURES else "non_target" for g in y_pred_names]
    f_mac = f1_score(ct, cp, average="macro", labels=sorted(set(ct) | set(cp)),
                     zero_division=0)
    return 0.5 * f_bin + 0.5 * f_mac, f_bin, f_mac


# ---------------------------------------------------------------------------
# Feature engineering -> (T, 39)
# ---------------------------------------------------------------------------
def quat_to_rotmat(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.zeros((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - z * w); R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w); R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w); R[:, 2, 1] = 2 * (y * z + x * w); R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def _safe_rot(q):
    """quaternion -> scipy-free rotation; returns None rows as nan."""
    return q


def build_channels(g, handedness=None):
    """Build the (T, 39) channel matrix for one sequence.

    Channel order (must match IMU_DIM/TOF_DIM split used by the model):
      0:3   acc_x/y/z
      3     rot_w
      4:7   rot_x/y/z        (treated as a gyro-like 3D signal, as in [1])
      7:10  linear_acc_x/y/z (gravity removed)
      10:13 angular_vel_x/y/z
      13    angular_distance
      14:19 thm_1..5
      19:39 tof_{1..5}_{mean,std,min,max}
    """
    acc = g[["acc_x", "acc_y", "acc_z"]].to_numpy(dtype=np.float64)
    q = g[["rot_w", "rot_x", "rot_y", "rot_z"]].to_numpy(dtype=np.float64)
    N = len(g)

    # -- handedness normalisation (from [1]) ---------------------------------
    if handedness == 0:                      # left-handed -> mirror to right
        acc = acc.copy()
        acc[:, 0] *= -1
        q = q.copy()
        q[:, 2] *= -1                        # rot_y
        q[:, 3] *= -1                        # rot_z

    # -- gravity-removed linear acceleration ---------------------------------
    # Verified on real data: R maps body->world (R @ acc has |z| ~= 9.94 ~= g),
    # so gravity expressed in the sensor frame is 9.81 * R[:, 2, :] (3rd ROW),
    # which is exactly R^T @ [0,0,9.81] as used by [1]/[2].
    lin = np.full_like(acc, np.nan)
    valid = ~np.isnan(q).any(axis=1) & ~np.isnan(acc).any(axis=1)
    if valid.sum() > 0:
        R = quat_to_rotmat(q[valid])
        grav = 9.81 * R[:, 2, :]
        lin[valid] = acc[valid] - grav

    # -- angular velocity & angular distance ---------------------------------
    ang = np.zeros((N, 3))
    ang_dist = np.zeros(N)
    if valid.sum() > 1:
        idx = np.where(valid)[0]
        qq = q[idx]
        # only strictly time-adjacent pairs (index difference == 1)
        adj = np.diff(idx) == 1
        if adj.any():
            q0 = qq[:-1][adj]
            q1 = qq[1:][adj]
            dot = np.clip(np.einsum("ij,ij->i", q0, q1), -1.0, 1.0)
            theta = 2.0 * np.arccos(np.abs(dot))          # (n,)
            # rotation axis of q0^-1 * q1 (world frame), small-angle-safe
            w0, x0, y0, z0 = q0[:, 0], q0[:, 1], q0[:, 2], q0[:, 3]
            w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
            dw = w0 * w1 + x0 * x1 + y0 * y1 + z0 * z1
            dx = w0 * x1 - x0 * w1 - y0 * z1 + z0 * y1
            dy = w0 * y1 + x0 * z1 - y0 * w1 - z0 * x1
            dz = w0 * z1 - x0 * y1 + y0 * x1 - z0 * w1
            norm = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12
            ax = np.stack([dx, dy, dz], axis=1) / norm[:, None]
            omega = ax * theta[:, None] * 200.0           # time_delta = 1/200 (as in [1]/[2])
            tgt = idx[1:][adj]
            ang[tgt] = omega
            ang_dist[tgt] = theta

    imu = np.concatenate([acc, q, lin, ang, ang_dist[:, None]], axis=1)   # (N,14)

    # -- thermopiles ---------------------------------------------------------
    thm = g[THM].to_numpy(dtype=np.float64)                               # (N,5)

    # -- ToF: -1 -> NaN, then per-sensor mean/std/min/max --------------------
    tof_parts = []
    for s in TOF_SENSORS:
        cols = [f"tof_{s}_v{p}" for p in range(64)]
        sub = g[cols].to_numpy(dtype=np.float64)
        sub = np.where(sub == -1, np.nan, sub)
        with np.errstate(all="ignore"):
            tof_parts.append(np.nanmean(sub, axis=1))
            tof_parts.append(np.nanstd(sub, axis=1))
            tof_parts.append(np.nanmin(sub, axis=1))
            tof_parts.append(np.nanmax(sub, axis=1))
    tof = np.stack(tof_parts, axis=1)                                     # (N,20)

    X = np.concatenate([imu, thm, tof], axis=1).astype(np.float32)        # (N,39)

    # left-handed sensor swap (tof_3/thm_3 <-> tof_5/thm_5), as in [1]
    if handedness == 0:
        X = X.copy()
        X[:, [14, 16]] = X[:, [16, 14]]                    # thm_3 <-> thm_5
        for st in range(4):
            a = 19 + 2 * 4 + st                            # tof_3_*  (sensor 3 -> block 2)
            b = 19 + 4 * 4 + st                            # tof_5_*  (sensor 5 -> block 4)
            X[:, [a, b]] = X[:, [b, a]]

    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def pad_pre(X, L=SEQ_LEN):
    T = X.shape[0]
    out = np.zeros((L, X.shape[1]), dtype=np.float32)
    if T >= L:
        out[:] = X[T - L:]           # keep the LAST L steps (gesture is at the end)
    else:
        out[L - T:] = X              # left-pad
    return out


# ---------------------------------------------------------------------------
# Dataset + augmentation
# ---------------------------------------------------------------------------
class Augment:
    def __init__(self, p_jitter=0.98, sigma=0.033, scale_range=(0.754, 1.163),
                 p_dropout=0.418, p_moda=0.391, drift_std=0.004,
                 drift_max=0.393, p_stretch=0.5, p_shift=0.5):
        self.p_jitter, self.sigma = p_jitter, sigma
        self.scale_range = scale_range
        self.p_dropout, self.p_moda = p_dropout, p_moda
        self.drift_std, self.drift_max = drift_std, drift_max
        self.p_stretch, self.p_shift = p_stretch, p_shift

    def __call__(self, x):
        T = x.shape[0]
        if T < 2:
            return x
        # jitter + per-channel scaling
        if np.random.rand() < self.p_jitter:
            x = x + np.random.normal(0, self.sigma, x.shape).astype(np.float32)
            sc = np.random.uniform(*self.scale_range, size=(1, x.shape[1])).astype(np.float32)
            x = x * sc
        # motion drift on IMU channels
        if np.random.rand() < self.p_moda:
            drift = np.cumsum(np.random.normal(0, self.drift_std, T)).astype(np.float32)
            drift = np.clip(drift, -self.drift_max, self.drift_max)
            x[:, :IMU_DIM] += drift[:, None]
        # time stretch
        if np.random.rand() < self.p_stretch:
            rate = np.random.uniform(0.5, 1.5)
            new_T = int(max(2, round(T * rate)))
            src = np.linspace(0, T - 1, T)
            dst = np.linspace(0, T - 1, new_T)
            x = interp1d(src, x, axis=0, kind="linear", copy=False)(dst).astype(np.float32)
            T = new_T
        # time shift (circular roll)
        if np.random.rand() < self.p_shift:
            sh = np.random.randint(-max(1, T // 4), max(1, T // 4) + 1)
            x = np.roll(x, sh, axis=0)
        # sensor dropout: zero all ToF/THM channels
        if np.random.rand() < self.p_dropout:
            x = x.copy()
            x[:, IMU_DIM:] = 0.0
        return x


class SeqDS(Dataset):
    def __init__(self, seqs, labels, train=False):
        self.seqs, self.labels, self.train = seqs, labels, train
        self.aug = Augment() if train else None

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = self.seqs[i]
        if self.train:
            x = self.aug(x)
        return torch.from_numpy(pad_pre(x).copy()), int(self.labels[i])


def collate(batch, alpha=0.4, masking_prob=0.25, n_classes=18):
    xs, ys = zip(*batch)
    X = torch.stack(xs)                                   # (B,L,39)
    y = F.one_hot(torch.tensor(ys), n_classes).float()
    gt = torch.ones(len(ys))                              # gate target: ToF available

    # channel masking (ToF/THM zeroed for a random subset)
    if masking_prob > 0:
        m = torch.rand(len(ys)) < masking_prob
        if m.any():
            X = X.clone()
            X[m, :, IMU_DIM:] = 0.0
            gt[m] = 0.0

    # MixUp or CutMix
    if alpha > 0:
        lam = float(np.random.beta(alpha, alpha))
        perm = torch.randperm(len(ys))
        if np.random.rand() < 0.5:
            X = lam * X + (1 - lam) * X[perm]
            y = lam * y + (1 - lam) * y[perm]
            gt = lam * gt + (1 - lam) * gt[perm]
        else:
            cut_len = int(SEQ_LEN * np.sqrt(1 - lam))
            if 0 < cut_len < SEQ_LEN:
                start = np.random.randint(0, SEQ_LEN - cut_len)
                X = X.clone()
                X[:, start:start + cut_len] = X[perm, start:start + cut_len]
                lam2 = 1 - cut_len / SEQ_LEN
                y = lam2 * y + (1 - lam2) * y[perm]
                gt = lam2 * gt + (1 - lam2) * gt[perm]
    return X, y, gt


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def conv_bn(cin, cout, k, p):
    return nn.Sequential(nn.Conv1d(cin, cout, k, padding=p, bias=False),
                         nn.BatchNorm1d(cout))


class SEBlock(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        h = max(1, c // r)
        self.net = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                                 nn.Linear(c, h), nn.SiLU(),
                                 nn.Linear(h, c), nn.Sigmoid())

    def forward(self, x):
        return x * self.net(x).unsqueeze(-1)


class ResidualSECNNBlock(nn.Module):
    def __init__(self, cin, cout, k, pool_size=1, dropout=0.3):
        super().__init__()
        self.c1 = nn.Sequential(conv_bn(cin, cout, k, k // 2), nn.SiLU(), nn.Dropout(dropout))
        self.c2 = conv_bn(cout, cout, k, k // 2)
        self.se = SEBlock(cout)
        self.res = conv_bn(cin, cout, 1, 0) if cin != cout else nn.Identity()
        self.pool = nn.MaxPool1d(pool_size) if pool_size > 1 else nn.Identity()
        self.do = nn.Dropout(dropout)

    def forward(self, x):
        out = self.se(self.c2(self.c1(x)))
        out = F.silu(out + self.res(x))
        return self.do(self.pool(out))


class ImuFeatureExtractor(nn.Module):
    """(B,14,T) -> (B,45,T): 21 acc-side channels + 24 rotation-side channels."""

    def __init__(self, k=15):
        super().__init__()
        self.acc_lpf = nn.Conv1d(3, 3, k, padding=k // 2, groups=3, bias=False)
        self.gyr_lpf = nn.Conv1d(3, 3, k, padding=k // 2, groups=3, bias=False)
        nn.init.constant_(self.acc_lpf.weight, 1.0 / k)
        nn.init.constant_(self.gyr_lpf.weight, 1.0 / k)

    @staticmethod
    def _d(x):
        return torch.cat([torch.zeros_like(x[..., :1]), x[..., 1:] - x[..., :-1]], dim=-1)

    @staticmethod
    def _mag(x):
        return torch.sqrt((x * x).sum(1, keepdim=True) + 1e-8)

    def forward(self, imu):
        acc = imu[:, 0:3]
        rot_w = imu[:, 3:4]
        gyr = imu[:, 4:7]
        lin = imu[:, 7:10]
        ang = imu[:, 10:13]
        adist = imu[:, 13:14]

        lpf = self.acc_lpf(acc)
        acc_f = torch.cat([
            acc,                                   # 3
            self._mag(acc),                        # 1
            self._d(acc),                          # 3
            acc.pow(2),                            # 3
            lpf,                                   # 3
            acc - lpf,                             # 3
            lin,                                   # 3
            self._mag(lin),                        # 1
            self._d(self._mag(lin)),               # 1
        ], dim=1)                                  # -> 21

        glpf = self.gyr_lpf(gyr)
        rot_angle = 2 * torch.acos(rot_w.clamp(-1, 1))
        rot_f = torch.cat([
            gyr,                                   # 3
            self._mag(gyr),                        # 1
            self._d(gyr),                          # 3
            gyr.pow(2),                            # 3
            glpf,                                  # 3
            gyr - glpf,                            # 3
            ang,                                   # 3
            self._mag(ang),                        # 1
            self._d(self._mag(ang)),               # 1
            adist,                                 # 1
            rot_angle,                             # 1
            self._d(rot_angle),                    # 1
        ], dim=1)                                  # -> 24
        return torch.cat([acc_f, rot_f], dim=1)


class TwoBranchNet(nn.Module):
    def __init__(self, T=SEQ_LEN, n_classes=18, aux_type=False):
        super().__init__()
        d = [0.3, 0.3, 0.3, 0.3, 0.4, 0.5, 0.3]
        self.ie = ImuFeatureExtractor()
        self.b11 = ResidualSECNNBlock(21, 64, 3, 1, d[0])
        self.b12 = ResidualSECNNBlock(64, 128, 5, 1, d[1])
        self.b21 = ResidualSECNNBlock(24, 64, 3, 1, d[2])
        self.b22 = ResidualSECNNBlock(64, 128, 5, 1, d[3])
        self.t1 = ResidualSECNNBlock(TOF_DIM, 64, 3, 1, d[0])
        self.t2 = ResidualSECNNBlock(64, 128, 3, 1, d[1])

        self.gpool = nn.AdaptiveAvgPool1d(1)
        self.g1 = nn.Linear(T, 16)
        self.g2 = nn.Linear(16, 1)

        self.bb1 = nn.Sequential(nn.Conv1d(384, 256, 7, padding=3, bias=False),
                                 nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(d[4]))
        self.bb2 = nn.Sequential(nn.Conv1d(256, 512, 5, padding=2, bias=False),
                                 nn.BatchNorm1d(512), nn.SiLU(), nn.Dropout(d[5]))
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.d1 = nn.Sequential(nn.Linear(512, 256, bias=False), nn.BatchNorm1d(256),
                                nn.SiLU(), nn.Dropout(d[5]))
        self.d2 = nn.Sequential(nn.Linear(256, 128, bias=False), nn.BatchNorm1d(128),
                                nn.SiLU(), nn.Dropout(d[6]))
        self.cls = nn.Linear(128, n_classes)
        self.aux_type = aux_type
        if aux_type:
            self.aux = nn.Linear(128, 1)

    def forward(self, x):
        imu = x[:, :, :IMU_DIM].transpose(1, 2)
        tof = x[:, :, IMU_DIM:].transpose(1, 2)

        f = self.ie(imu)
        x1 = torch.cat([self.b12(self.b11(f[:, :21])),
                        self.b22(self.b21(f[:, 21:]))], dim=1)     # (B,256,T)
        x2 = self.t2(self.t1(tof))                                  # (B,128,T)

        g = self.gpool(tof.transpose(1, 2)).squeeze(-1)             # (B,T)
        gate_logit = self.g2(F.silu(self.g1(g))).squeeze(-1)        # (B,)
        x2 = x2 * torch.sigmoid(gate_logit)[:, None, None]

        z = self.bb2(self.bb1(torch.cat([x1, x2], dim=1)))
        e = self.gap(z).flatten(1)
        h = self.d2(self.d1(e))
        out = self.cls(h)
        if self.aux_type:
            return out, gate_logit, self.aux(h).squeeze(-1)
        return out, gate_logit


# ---------------------------------------------------------------------------
# EMA
# ---------------------------------------------------------------------------
class EMA:
    def __init__(self, model, decay=0.99):
        self.decay = decay
        self.module = type(model)(model.T if hasattr(model, "T") else SEQ_LEN,
                                  model.cls.out_features,
                                  getattr(model, "aux_type", False)).to(
            next(model.parameters()).device)
        self.module.load_state_dict(model.state_dict())
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def set(self, model):
        self.module.load_state_dict(model.state_dict())

    @torch.no_grad()
    def update(self, model):
        msd, esd = model.state_dict(), self.module.state_dict()
        for k in esd:
            if esd[k].dtype.is_floating_point:
                esd[k].mul_(self.decay).add_(msd[k], alpha=1 - self.decay)
            else:
                esd[k].copy_(msd[k])


# ---------------------------------------------------------------------------
# Train / eval
# ---------------------------------------------------------------------------
def evaluate(model, loader, device, class_names, imu_only=False):
    model.eval()
    probs, gates = [], []
    with torch.no_grad():
        for item in loader:
            X = item[0].to(device)
            if imu_only:
                X = X.clone()
                X[:, :, IMU_DIM:] = 0.0
            out = model(X)
            logits = out[0]
            gates.append(out[1].cpu().numpy())
            probs.append(torch.softmax(logits.float(), 1).cpu().numpy())
    return np.concatenate(probs), np.concatenate(gates)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--keep-bad", action="store_true",
                    help="do NOT drop the two upside-down subjects")
    ap.add_argument("--seed", type=int, default=42,
                    help="init seed (fold split stays seed=42 so runs are comparable)")
    ap.add_argument("--aux-type", action="store_true",
                    help="add auxiliary Target/Non-Target head")
    ap.add_argument("--hier-loss", type=float, default=0.0,
                    help="weight of the metric-aligned hierarchical loss "
                         "(our own contribution I11): 0.5*CE_binary + 0.5*CE_collapsed9")
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--tag", type=str, default="public_cnn")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[device] {device}")

    t0 = time.time()
    df = pd.read_parquet(CACHE)
    demo = pd.read_csv(DATA / "train_demographics.csv")
    hand = dict(zip(demo["subject"], demo["handedness"]))

    seq_ids = sorted(df["sequence_id"].unique())
    meta = df.groupby("sequence_id", observed=True).agg(
        subject=("subject", "first"), gesture=("gesture", "first"))
    meta = meta.loc[seq_ids]

    drop = [] if args.keep_bad else BAD_SUBJECTS
    keep = ~meta["subject"].isin(drop)
    seq_ids = [s for s, k in zip(seq_ids, keep.values) if k]
    meta = meta.loc[seq_ids]
    print(f"[data] sequences={len(seq_ids)}  subjects={meta['subject'].nunique()}  "
          f"dropped_subjects={drop}")

    cache_f = OUT / f"chan_{'all' if args.keep_bad else 'clean'}.npz"
    if cache_f.exists():
        z = np.load(cache_f, allow_pickle=True)
        seqs = list(z["seqs"]); cached_ids = list(z["ids"])
        if cached_ids != seq_ids:
            seqs, cached_ids = None, None
    else:
        seqs, cached_ids = None, None
    if seqs is None:
        seqs = []
        for i, sid in enumerate(seq_ids):
            g = df[df["sequence_id"] == sid]
            seqs.append(build_channels(g, hand.get(meta['subject'].iloc[i], 1)))
            if i % 1000 == 0:
                print(f"  built {i}/{len(seq_ids)}")
        np.savez(cache_f, seqs=np.array(seqs, dtype=object), ids=np.array(seq_ids))
    print(f"[data] channels built ({time.time()-t0:.0f}s): "
          f"shape[0]={seqs[0].shape[1]}, len p50={np.median([len(s) for s in seqs]):.0f}")

    classes = sorted(meta["gesture"].unique())
    g2i = {c: i for i, c in enumerate(classes)}
    y = np.array([g2i[v] for v in meta["gesture"]])
    groups = meta["subject"].astype(str).to_numpy()
    strat = np.array([1 if c in TARGET_GESTURES else 0 for c in meta["gesture"]])
    K = len(classes)
    print(f"[data] classes={K}")

    G8 = torch.tensor([g2i[c] for c in TARGET_GESTURES], device=device)
    GNT = torch.tensor([g2i[c] for c in classes if c not in TARGET_GESTURES],
                       device=device)
    hier_lam = float(args.hier_loss)
    if hier_lam > 0:
        print(f"[loss] metric-aligned hierarchical loss enabled (lambda={hier_lam})")

    scaler_f = OUT / "scaler_meta.json"
    n_splits = args.folds
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)

    oof_full = np.zeros((len(y), K))
    oof_imu = np.zeros((len(y), K))
    fold_rows = []

    for fold, (tr, va) in enumerate(sgkf.split(np.arange(len(y)), strat, groups=groups)):
        ffull = OUT / f"{args.tag}_oof_fold{fold}_full.npy"
        fimu = OUT / f"{args.tag}_oof_fold{fold}_imu.npy"
        fmet = OUT / f"{args.tag}_fold{fold}_meta.json"
        if ffull.exists() and fimu.exists() and fmet.exists():
            pf, pi = np.load(ffull), np.load(fimu)
            if pf.shape != (len(va), K) or pi.shape != (len(va), K):
                raise RuntimeError(f"cached fold {fold} has invalid shape: {pf.shape}, {pi.shape}")
            oof_full[va], oof_imu[va] = pf, pi
            fold_rows.append(json.load(open(fmet)))
            print(f"[fold {fold}] cached -> H-F1={fold_rows[-1]['h_f1_full']:.4f} (skipped)")
            continue
        tf = time.time()
        # ---- per-fold scaler (D1) ------------------------------------------
        all_tr = np.concatenate([seqs[i] for i in tr], axis=0).astype(np.float64)
        mu, sd = all_tr.mean(0), all_tr.std(0) + 1e-8
        seqs_tr = [(seqs[i] - mu) / sd for i in tr]
        seqs_va = [(seqs[i] - mu) / sd for i in va]

        ds_tr = SeqDS(seqs_tr, y[tr], train=True)
        ds_va = SeqDS(seqs_va, y[va], train=False)
        dl_tr = DataLoader(ds_tr, batch_size=args.batch, shuffle=True, drop_last=True,
                           num_workers=0,
                           collate_fn=lambda b: collate(b, n_classes=K))
        dl_va = DataLoader(ds_va, batch_size=256, shuffle=False, num_workers=0,
                           collate_fn=lambda b: collate(b, alpha=0.0, masking_prob=0.0,
                                                        n_classes=K))
        va_y = np.array([int(t[1]) for t in SeqDS(seqs_va, y[va])])

        model = TwoBranchNet(SEQ_LEN, K, aux_type=args.aux_type).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3e-3)
        steps = args.epochs * len(dl_tr)
        warm = min(20, max(1, args.epochs // 6)) * len(dl_tr)

        def lr_lambda(s):
            if s < warm:
                return 1e-4 + (1 - 1e-4) * s / max(1, warm)
            p = (s - warm) / max(1, steps - warm)
            return 1e-6 + (1 - 1e-6) * 0.5 * (1 + np.cos(np.pi * min(1.0, p)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        ema = EMA(model, 0.99)
        scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device == "cuda")

        best_h, best_state, bad, best_ep = -1.0, None, 0, 0
        for ep in range(args.epochs):
            model.train()
            for X, yb, gt in dl_tr:
                X, yb, gt = X.to(device), yb.to(device), gt.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=args.amp and device == "cuda"):
                    out = model(X)
                    logits, gate = out[0], out[1]
                    ce = -(F.log_softmax(logits, 1) * yb).sum(1).mean()
                    gl = 0.2 * F.binary_cross_entropy_with_logits(gate, gt)
                    loss = ce + gl
                    if hier_lam > 0:
                        # ---- metric-aligned hierarchical loss (I11) --------
                        # The official metric averages (a) binary Target /
                        # Non-Target F1 and (b) macro F1 over the 8 BFRB classes
                        # plus all non-targets collapsed into one class.  Both
                        # terms are differentiable functions of the 18-way
                        # softmax, so we add the corresponding cross-entropies
                        # (via logsumexp) to steer capacity towards the part of
                        # the label space that actually earns score.
                        lp = F.log_softmax(logits, 1)
                        l_t = torch.logsumexp(lp[:, G8], dim=1)
                        l_n = torch.logsumexp(lp[:, GNT], dim=1)
                        ce2 = -(torch.stack([l_t, l_n], 1) *
                                torch.stack([yb[:, G8].sum(1), yb[:, GNT].sum(1)], 1)).sum(1).mean()
                        lc = torch.cat([lp[:, G8], l_n[:, None]], 1)
                        yc = torch.cat([yb[:, G8], yb[:, GNT].sum(1)[:, None]], 1)
                        ce9 = -(lc * yc).sum(1).mean()
                        loss = loss + hier_lam * (0.5 * ce2 + 0.5 * ce9)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()

            if ep >= 9:
                ema.update(model) if ep > 9 else ema.set(model)
            # ---- validation on the OFFICIAL metric (D2) -------------------
            ema.module.eval()
            P, _ = evaluate(ema.module, dl_va, device, classes)
            names_t = [classes[i] for i in va_y]
            names_p = [classes[i] for i in P.argmax(1)]
            h, b, m = hierarchical_f1(names_t, names_p)
            if h > best_h:
                best_h, bad, best_ep = h, 0, ep + 1
                best_state = {k: v.detach().cpu().clone()
                              for k, v in ema.module.state_dict().items()}
            else:
                bad += 1
            if bad >= args.patience:
                break
        if best_state is not None:
            torch.save(best_state, OUT / f"{args.tag}_fold{fold}.pt")

        model = TwoBranchNet(SEQ_LEN, K, aux_type=args.aux_type).to(device)
        model.load_state_dict(best_state)
        model.eval()
        Pf, _ = evaluate(model, dl_va, device, classes)
        Pi, _ = evaluate(model, dl_va, device, classes, imu_only=True)
        oof_full[va] = Pf
        oof_imu[va] = Pi
        nt = [classes[i] for i in va_y]
        h_full, b_full, m_full = hierarchical_f1(nt, [classes[i] for i in Pf.argmax(1)])
        h_imu, b_imu, m_imu = hierarchical_f1(nt, [classes[i] for i in Pi.argmax(1)])
        fold_rows.append(dict(fold=fold, n_val=len(va), epochs_ran=ep + 1,
                              best_epoch=best_ep,
                              h_f1_full=round(h_full, 4), h_f1_imu=round(h_imu, 4),
                              bin_f1_full=round(b_full, 4), macro9_full=round(m_full, 4)))
        np.save(ffull, Pf); np.save(fimu, Pi)
        json.dump(fold_rows[-1], open(fmet, "w"), indent=2)
        print(f"[fold {fold}] n={len(va)} best_H-F1={best_h:.4f} "
              f"| full H-F1={h_full:.4f} | IMU-only H-F1={h_imu:.4f} "
              f"({time.time()-tf:.0f}s)")

    # ---- overall -----------------------------------------------------------
    yt_names = [classes[i] for i in y]
    res = {}
    for tag, P in [("full", oof_full), ("imu_only", oof_imu)]:
        h, b, m = hierarchical_f1(yt_names, [classes[i] for i in P.argmax(1)])
        m18 = f1_score(y, P.argmax(1), average="macro")
        acc = accuracy_score(y, P.argmax(1))
        res[tag] = dict(h_f1=round(float(h), 4), binary_f1=round(float(b), 4),
                        macro_f1_9class=round(float(m), 4),
                        macro_f1_18class=round(float(m18), 4),
                        accuracy=round(float(acc), 4))
        print(f"[OOF {tag}] H-F1={h:.4f} (bin={b:.4f}, macro9={m:.4f}) "
              f"macro18={m18:.4f} acc={acc:.4f}")

    json.dump(dict(args=vars(args), classes=classes, folds=fold_rows,
                   overall=res),
              open(OUT / f"{args.tag}_metrics.json", "w"), indent=2)
    np.save(OUT / f"{args.tag}_oof_full.npy", oof_full)
    np.save(OUT / f"{args.tag}_oof_imu.npy", oof_imu)
    np.save(OUT / f"{args.tag}_y.npy", y)
    np.save(OUT / f"{args.tag}_groups.npy", groups)
    json.dump(classes, open(OUT / f"{args.tag}_classes.json", "w"))

    # ---- per-class F1 figure ----------------------------------------------
    from sklearn.metrics import f1_score as _f1
    per = _f1(y, oof_full.argmax(1), average=None)
    order = np.argsort(per)
    fig, ax = plt.subplots(figsize=(9, 7))
    cols = ["#c0392b" if classes[i] in TARGET_GESTURES else "#2980b9" for i in order]
    ax.barh([classes[i][:34] for i in order], per[order], color=cols)
    ax.set_xlabel("OOF F1"); ax.set_title(
        f"Per-class OOF F1 ({args.tag})  H-F1={res['full']['h_f1']:.4f}")
    ax.set_xlim(0, 1)
    plt.tight_layout(); plt.savefig(OUT / "figures" / "fig01_per_class_f1.png", dpi=130)
    plt.close()
    print(f"[done] {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
