# -*- coding: utf-8 -*-
"""Champion-inspired models: multi-branch CNN + CNN-GRU (OOF, GPU)."""
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score

# channel groups for independent first layers (champion trick)
# order in build_series: acc(0:3) dyn(3:6) jerk(6:9) acc_mag(9:10)
#                        rot(10:14) ang(14:17) ang_mag(17:18) thm(18:23)
GROUPS = [(0, 3), (3, 6), (6, 10), (10, 14), (14, 18), (18, 23)]


class Branch(nn.Module):
    def __init__(self, in_ch, out_ch=32, k=7):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, k, padding=k // 2),
            nn.BatchNorm1d(out_ch), nn.ReLU(), nn.MaxPool1d(2))

    def forward(self, x):
        return self.conv(x)


class MultiBranchCNN(nn.Module):
    def __init__(self, in_ch, n_cls, ch=64):
        super().__init__()
        self.branches = nn.ModuleList([
            Branch(e - s, ch // 2) for s, e in GROUPS if e <= in_ch])
        merged = ch // 2 * len(self.branches)
        self.reduced = nn.Sequential(
            nn.Conv1d(merged, ch, 1), nn.BatchNorm1d(ch), nn.ReLU())
        self.res1 = nn.Sequential(
            nn.Conv1d(ch, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, 5, padding=2), nn.BatchNorm1d(ch))
        self.res2 = nn.Sequential(
            nn.Conv1d(ch, ch, 9, padding=4), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, 9, padding=4), nn.BatchNorm1d(ch))
        self.drop = nn.Dropout(0.3)
        self.head = nn.Linear(ch, n_cls)

    def forward(self, x):  # x: (B, L, C)
        x = x.transpose(1, 2)
        feats = []
        ptr = 0
        for i, (s, e) in enumerate(GROUPS):
            if e > x.shape[1]:
                break
            feats.append(self.branches[i](x[:, s:e]))
        h = torch.cat(feats, dim=1)
        h = self.reduced(h)
        h = torch.relu(h + self.res1(h))
        h = torch.relu(h + self.res2(h))
        h = h.mean(dim=2)
        return self.head(self.drop(h))


class CNNGRU(nn.Module):
    def __init__(self, in_ch, n_cls, ch=48):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, ch, 7, padding=3), nn.BatchNorm1d(ch),
            nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(ch, ch, 5, padding=2), nn.BatchNorm1d(ch),
            nn.ReLU(), nn.MaxPool1d(2))
        self.gru = nn.GRU(ch, ch, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.3)
        self.head = nn.Linear(ch * 2, n_cls)

    def forward(self, x):
        x = x.transpose(1, 2)
        h = self.conv(x).transpose(1, 2)
        out, _ = self.gru(h)
        out = out.mean(dim=1)
        return self.head(self.drop(out))


def _fold_scale(X, tr, C):
    mu = np.nanmean(X[tr].reshape(-1, C), axis=0)
    sd = np.nanstd(X[tr].reshape(-1, C), axis=0) + 1e-6
    return (np.nan_to_num((X[tr] - mu) / sd),
            np.nan_to_num((X - mu) / sd))


def train_cnn_oof(X, y, groups, folds, n_cls, epochs=120, bs=64,
                  lr=4e-4, seed=42):
    return _train(MultiBranchCNN, X, y, folds, n_cls, epochs, bs, lr, seed)


def train_grunet_oof(X, y, groups, folds, n_cls, epochs=100, bs=64,
                     lr=4e-4, seed=42):
    return _train(CNNGRU, X, y, folds, n_cls, epochs, bs, lr, seed)


def _train(Model, X, y, folds, n_cls, epochs, bs, lr, seed):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    N, L, C = X.shape
    P = np.zeros((N, n_cls), np.float32)
    yt = torch.tensor(y).long()
    for f, (tr, va) in enumerate(folds):
        Xtr, Xall = _fold_scale(X, tr, C)
        Xtr_t = torch.tensor(Xtr)
        Xall_t = torch.tensor(Xall)
        model = Model(C, n_cls).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            opt, T_0=30, T_mult=2)
        lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
        best_acc, bestP = 0.0, None
        for ep in range(epochs):
            model.train()
            perm = rng.permutation(len(tr))
            for i in range(0, len(perm), bs):
                b = perm[i:i + bs]
                xb = Xtr_t[b].to(dev); yb = yt[tr[b]].to(dev)
                opt.zero_grad()
                loss = lossf(model(xb), yb)
                loss.backward(); opt.step()
            sched.step()
            if ep % 10 == 0 or ep == epochs - 1:
                model.eval()
                with torch.no_grad():
                    pv = []
                    for i in range(0, len(va), 256):
                        vidx = va[i:i + 256]
                        xb = Xall_t[vidx].to(dev)
                        pv.append(torch.softmax(model(xb), 1).cpu().numpy())
                    pv = np.concatenate(pv)
                    acc = accuracy_score(y[va], pv.argmax(1))
                    if acc >= best_acc:
                        best_acc, bestP = acc, pv
        P[va] = bestP
        print(f"   {Model.__name__} fold {f} best acc={best_acc:.4f}")
    return P
