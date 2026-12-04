# -*- coding: utf-8 -*-
"""Compact 1D Residual-SE-CNN for CMI gesture classification (OOF, GPU)."""
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score


class SEBlock(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        self.fc1 = nn.Linear(ch, ch // r)
        self.fc2 = nn.Linear(ch // r, ch)

    def forward(self, x):  # x: (B, C, L)
        s = x.mean(dim=2)
        s = torch.relu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s)).unsqueeze(2)
        return x * s


class ResSEBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.conv1 = nn.Conv1d(ch, ch, k, padding=k // 2)
        self.bn1 = nn.BatchNorm1d(ch)
        self.conv2 = nn.Conv1d(ch, ch, k, padding=k // 2)
        self.bn2 = nn.BatchNorm1d(ch)
        self.se = SEBlock(ch)

    def forward(self, x):
        r = x
        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x = self.se(x)
        return torch.relu(x + r)


class CNN(nn.Module):
    def __init__(self, in_ch, n_cls, ch=64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, ch, 7, padding=3), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.MaxPool1d(2))
        self.stages = nn.Sequential(
            ResSEBlock(ch), nn.MaxPool1d(2),
            ResSEBlock(ch), nn.MaxPool1d(2),
            ResSEBlock(ch), nn.MaxPool1d(2),
            ResSEBlock(ch))
        self.drop = nn.Dropout(0.3)
        self.head = nn.Linear(ch, n_cls)

    def forward(self, x):  # x: (B, L, C)
        x = x.transpose(1, 2)
        x = self.stem(x)
        x = self.stages(x)
        x = x.mean(dim=2)
        x = self.drop(x)
        return self.head(x)


def train_cnn_oof(X, y, groups, folds, n_cls, out_dir, seed=42,
                  epochs=50, bs=64, lr=1e-3):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    N, L, C = X.shape
    P = np.zeros((N, n_cls), np.float32)
    yt = torch.tensor(y)
    for f, (tr, va) in enumerate(folds):
        # fold-safe robust scaling (fit on train only)
        mu = np.nanmean(X[tr].reshape(-1, C), axis=0)
        sd = np.nanstd(X[tr].reshape(-1, C), axis=0) + 1e-6
        Xtr = np.nan_to_num((X[tr] - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)
        Xva = np.nan_to_num((X[va] - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)
        Xtr_t = torch.tensor(Xtr); Xva_t = torch.tensor(Xva)
        model = CNN(C, n_cls).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
        for ep in range(epochs):
            model.train()
            perm = rng.permutation(len(tr))
            for i in range(0, len(perm), bs):
                bidx = perm[i:i + bs]
                xb = Xtr_t[bidx].to(dev); yb = yt[tr[bidx]].to(dev)
                opt.zero_grad()
                out = model(xb)
                loss = lossf(out, yb)
                loss.backward(); opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            preds = []
            for i in range(0, len(Xva), 256):
                xb = Xva_t[i:i + 256].to(dev)
                preds.append(torch.softmax(model(xb), 1).cpu().numpy())
            P[va] = np.concatenate(preds)
        print(f"   cnn fold {f} acc={accuracy_score(y[va], P[va].argmax(1)):.4f}")
    return P
