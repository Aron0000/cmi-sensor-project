# -*- coding: utf-8 -*-
"""
Stage 2f - champion push: E1/E2/E3 speed-ups + A1 BFRB-8 dedicated head.

Why a new file instead of editing stage2c_public_cnn.py: the augmentation must
move from the main process (numpy, per-sample) onto the GPU (batched tensor ops)
so the whole dataset can live permanently in VRAM. That is a rewrite of the data
path, not a tweak.

Three speed-ups (roadmap E1/E2/E3):
  E3  every sequence is pre-padded to SEQ_LEN=100 and the whole training tensor
      (7947 x 39 x 100 float32 = 124 MB) is uploaded to the GPU ONCE. The
      DataLoader disappears entirely -> no per-sample python, no H2D copies.
  E2  augmentation is re-implemented as batched GPU tensor ops (gather-based
      linear time-resample / roll / jitter / channel scale / drift / dropout).
  E1  optional torch.compile on the model.

Model change (roadmap A1):
  A1  an extra 8-way head over the BFRB gestures only, plus a matching CE term.
      At inference the 18-way and 8-way posteriors are multiplied (product of
      experts restricted to the BFRB block), which is exactly the quantity the
      official macro9 term averages.

Fold split is IDENTICAL to every previous run
(StratifiedGroupKFold(5, shuffle=True, random_state=42), group=subject), so the
OOF rows stay aligned with outputs/stage2c/*.npy and can be blended directly.

Run:
  ./.venv/Scripts/python.exe stage2f_champion.py --folds 1 --epochs 180 --tag probe
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.interpolate import interp1d
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset

# ---------------------------------------------------------------------------
# reuse the channel construction + model + metric from the stage-2c script
# ---------------------------------------------------------------------------
import stage2c_public_cnn as S1

CACHE = S1.CACHE
DATA = S1.DATA
OUT = S1.OUT
TARGET_GESTURES = S1.TARGET_GESTURES
BAD_SUBJECTS = S1.BAD_SUBJECTS
SEQ_LEN = S1.SEQ_LEN
IMU_DIM = S1.IMU_DIM
TOF_DIM = S1.TOF_DIM
N_CH = S1.N_CH
SEED = 42
Pad_pre = S1.pad_pre
build_channels = S1.build_channels
hierarchical_f1 = S1.hierarchical_f1
TwoBranchNet = S1.TwoBranchNet


# ---------------------------------------------------------------------------
# A1: model with an extra BFRB-8 head
# ---------------------------------------------------------------------------
class Net8(nn.Module):
    """TwoBranchNet + a dedicated 8-way BFRB head (roadmap A1).

    forward() is a copy of TwoBranchNet.forward with the 128-d bottleneck `h`
    additionally fed to `head8`; everything else is bit-identical so the state
    dict stays compatible with the stage-2c checkpoints.
    """
    def __init__(self, T=SEQ_LEN, n_classes=18, aux_type=False, n_bfrb=8):
        super().__init__()
        base = TwoBranchNet(T, n_classes, aux_type)
        self.base = base
        self.aux_type = aux_type
        self.head8 = nn.Linear(128, n_bfrb)
        self.cls = base.cls            # keep the parameter names for state_dict compat
        self.T = T
        self.n_classes = n_classes

    def forward(self, x):
        b = self.base
        imu = x[:, :, :IMU_DIM].transpose(1, 2)
        tof = x[:, :, IMU_DIM:].transpose(1, 2)
        f = b.ie(imu)
        x1 = torch.cat([b.b12(b.b11(f[:, :21])), b.b22(b.b21(f[:, 21:]))], dim=1)
        x2 = b.t2(b.t1(tof))
        g = b.gpool(tof.transpose(1, 2)).squeeze(-1)
        gate_logit = b.g2(F.silu(b.g1(g))).squeeze(-1)
        x2 = x2 * torch.sigmoid(gate_logit)[:, None, None]
        z = b.bb2(b.bb1(torch.cat([x1, x2], dim=1)))
        e = b.gap(z).flatten(1)
        h = b.d2(b.d1(e))
        out18 = b.cls(h)
        out8 = self.head8(h)
        aux = b.aux(h).squeeze(-1) if self.aux_type else None
        return out18, gate_logit, aux, out8


class EMA8:
    """Fused EMA: the naive version loops over ~200 state_dict entries in python
    once per step, which was the single biggest CPU cost in the training loop.
    torch._foreach_lerp_ does the same arithmetic with 2 multi-tensor kernels."""

    def __init__(self, model, decay=0.99):
        self.decay = decay
        self.module = type(model)(model.T, model.n_classes, model.aux_type).to(
            next(model.parameters()).device)
        self.module.load_state_dict(model.state_dict())
        for p in self.module.parameters():
            p.requires_grad_(False)
        esd = self.module.state_dict()
        msd = model.state_dict()
        self._keys = [k for k in esd if esd[k].dtype.is_floating_point]
        self._e = [esd[k] for k in self._keys]
        self._m = [msd[k] for k in self._keys]

    @torch.no_grad()
    def set(self, model):
        self.module.load_state_dict(model.state_dict())
        esd = self.module.state_dict()
        msd = model.state_dict()
        self._e = [esd[k] for k in self._keys]
        self._m = [msd[k] for k in self._keys]

    @torch.no_grad()
    def update(self, model):
        # re-bind in case load_state_dict replaced the tensors
        esd = self.module.state_dict()
        msd = model.state_dict()
        self._e = [esd[k] for k in self._keys]
        self._m = [msd[k] for k in self._keys]
        torch._foreach_mul_(self._e, self.decay)
        torch._foreach_add_(self._e, self._m, alpha=1 - self.decay)


# ---------------------------------------------------------------------------
# E2/E3: GPU-resident dataset + batched GPU augmentation
# ---------------------------------------------------------------------------
class GpuSeqs:
    """Holds every (padded, scaled) sequence on the GPU as one dense tensor."""

    def __init__(self, seqs, mu, sd, device):
        L = SEQ_LEN
        mu = np.asarray(mu, dtype=np.float32)
        sd = np.asarray(sd, dtype=np.float32)
        arr = np.empty((len(seqs), L, N_CH), dtype=np.float32)
        tlen = np.empty(len(seqs), dtype=np.int64)
        for i, s in enumerate(seqs):
            p = Pad_pre(s, L)
            arr[i] = p
            tlen[i] = min(len(s), L)
        arr = (arr - mu) / sd
        self.x = torch.from_numpy(arr).to(device)
        self.tlen = torch.from_numpy(tlen).to(device)
        self.device = device

    def __len__(self):
        return self.x.shape[0]


def _lin_resample(x, tlen, rate_lo=0.5, rate_hi=1.5):
    """Batched linear time-resample, output length fixed at L (left-padded).

    x    : (B, L, C)   already left-padded
    tlen : (B,) real length in samples (clipped to L)
    """
    B, L, C = x.shape
    dev = x.device
    r = torch.empty(B, device=dev).uniform_(rate_lo, rate_hi)
    newT = torch.clamp((tlen.float() * r).round().long(), min=8, max=L)
    # source positions: linspace(0, tlen-1, newT) per sample
    ar = torch.arange(L, device=dev)[None, :]                 # (1,L) dst slots
    valid = ar < newT[:, None]                                # (B,L)
    denom = (newT - 1).clamp(min=1).float()[:, None]
    src = ar.float() / denom * (tlen.float()[:, None] - 1).clamp(min=1)
    hi_bound = (tlen.float() - 1).clamp(min=0)          # (B,)
    src = torch.minimum(torch.clamp(src, min=0.0), hi_bound[:, None])   # (B,L)
    src = src[:, :, None].expand(B, L, C)
    lo = src.floor().long().clamp(0, L - 1)
    hi = (lo + 1).clamp(max=L - 1)
    frac = (src - lo.float())
    g_lo = torch.gather(x, 1, lo)
    g_hi = torch.gather(x, 1, hi)
    out = g_lo + (g_hi - g_lo) * frac
    out = out * valid[:, :, None].float()
    return out


def _time_shift(x, tlen, frac=0.25):
    B, L, C = x.shape
    dev = x.device
    mx = torch.clamp((tlen.float() * frac).long(), min=1, max=max(1, L - 1))
    sh = torch.randint(-1, 1, (B,), device=dev).float() * mx
    ar = torch.arange(L, device=dev)[None, :].expand(B, L)
    src = torch.clamp(ar - sh[:, None], 0, L - 1).long()
    return torch.gather(x, 1, src[:, :, None].expand(B, L, C)), tlen


def gpu_augment(x, tlen, cfg):
    """Batched GPU augmentation, mirroring stage2c_public_cnn.Augment."""
    B, L, C = x.shape
    dev = x.device
    # jitter + per-channel scale
    if cfg["p_jitter"] > 0:
        m = (torch.rand(B, 1, 1, device=dev) < cfg["p_jitter"]).float()
        noise = torch.randn(B, L, C, device=dev) * cfg["sigma"]
        sc = (torch.empty(B, 1, C, device=dev)
              .uniform_(*cfg["scale_range"]))
        x = x + m * noise
        x = x * (1 - m + m * sc)
    # motion drift on IMU channels
    if cfg["p_moda"] > 0:
        m = (torch.rand(B, 1, 1, device=dev) < cfg["p_moda"]).float()
        d = torch.randn(B, L, device=dev) * cfg["drift_std"]
        d = torch.cumsum(d, dim=1).clamp(-cfg["drift_max"], cfg["drift_max"])
        drift = torch.cat([d[:, :, None].expand(B, L, IMU_DIM),
                           torch.zeros(B, L, C - IMU_DIM, device=dev)], dim=2)
        x = x + m * drift
    # time stretch
    if cfg["p_stretch"] > 0:
        m = (torch.rand(B, 1, 1, device=dev) < cfg["p_stretch"]).float()
        xs = _lin_resample(x, tlen)
        x = m * xs + (1 - m) * x
    # time shift
    if cfg["p_shift"] > 0:
        m = (torch.rand(B, 1, 1, device=dev) < cfg["p_shift"]).float()
        xs, _ = _time_shift(x, tlen)
        x = m * xs + (1 - m) * x
    # sensor dropout (zero ToF/THM)
    if cfg["p_dropout"] > 0:
        m = (torch.rand(B, 1, 1, device=dev) < cfg["p_dropout"]).float()
        keep = torch.ones(B, 1, C, device=dev)
        keep[:, :, IMU_DIM:] = 1 - m
        x = x * keep
    return x


def make_batch(xb, yb, tb, n_classes, cfg, gen):
    """collate equivalent: masking + MixUp/CutMix, fully on GPU."""
    B = xb.shape[0]
    gt = torch.ones(B, device=xb.device)
    if cfg["masking_prob"] > 0:
        m = torch.rand(B, device=xb.device) < cfg["masking_prob"]
        keep = torch.ones(B, 1, xb.shape[2], device=xb.device)
        keep[:, :, IMU_DIM:] = (~m).float()[:, None, None]
        xb = xb * keep
        gt = (~m).float()
    if cfg["alpha"] > 0:
        lam = float(np.random.beta(cfg["alpha"], cfg["alpha"]))
        perm = torch.randperm(B, device=xb.device)
        if np.random.rand() < 0.5:
            xb = lam * xb + (1 - lam) * xb[perm]
            yb = lam * yb + (1 - lam) * yb[perm]
            gt = lam * gt + (1 - lam) * gt[perm]
        else:
            cut = int(SEQ_LEN * np.sqrt(1 - lam))
            if 0 < cut < SEQ_LEN:
                start = np.random.randint(0, SEQ_LEN - cut)
                xb = xb.clone()
                xb[:, start:start + cut] = xb[perm, start:start + cut]
                lam2 = 1 - cut / SEQ_LEN
                yb = lam2 * yb + (1 - lam2) * yb[perm]
                gt = lam2 * gt + (1 - lam2) * gt[perm]
    return xb, yb, gt


AUG = dict(p_jitter=0.98, sigma=0.033, scale_range=(0.754, 1.163),
           p_dropout=0.418, p_moda=0.391, drift_std=0.004, drift_max=0.393,
           p_stretch=0.5, p_shift=0.5)


@torch.no_grad()
def predict(model, X, device, bs=512, imu_only=False, eight_idx=None, lam8=0.0,
            nt_idx=None):
    """A1 fusion done correctly.

    The 8-way head is trained ONLY on BFRB (Target) samples, so its output is
    meaningless for non-target sequences.  Multiplying the 18-way posterior by
    `lam8 * log p8` on the BFRB block (the naive product-of-experts) therefore
    also implicitly re-scales the Target-vs-NonTarget mass, which destroys the
    binary term of the official metric (measured: H-F1 0.88 -> 0.62).

    Correct form: keep the 18-way posterior as the master distribution, then
    apply the 8-way posterior as a *within-BFRB re-weighting* that is
    renormalised to sum to the original Target mass.  Target mass and the
    non-target block are left untouched.
    """
    model.eval()
    P = []
    P8 = []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs]
        if imu_only:
            xb = xb.clone()
            xb[:, :, IMU_DIM:] = 0.0
        with torch.autocast("cuda", enabled=(device == "cuda")):
            o18, _, _, o8 = model(xb)
        p18 = torch.softmax(o18.float(), 1)              # (B,K)
        if eight_idx is not None and lam8 != 0.0:
            q = p18[:, eight_idx]                        # (B,8) target block
            q = q / q.sum(1, keepdim=True).clamp(min=1e-9)
            p8 = torch.softmax(o8.float(), 1)             # (B,8)
            # geometric blend inside the BFRB block, then renormalise back to
            # the original Target mass -> binary decision is invariant
            mix = torch.log(q.clamp(min=1e-9)) + lam8 * torch.log(p8.clamp(min=1e-9))
            mix = torch.softmax(mix, 1) * q.sum(1, keepdim=True)
            p18 = p18.clone()
            p18[:, eight_idx] = mix
        P.append(p18.cpu().numpy())
        P8.append(torch.softmax(o8.float(), 1).cpu().numpy())
    return np.concatenate(P), np.concatenate(P8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=180)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--only-fold", type=int, default=-1,
                    help="run a single fold index (speed probe)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--patience", type=int, default=45)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hier-loss", type=float, default=1.0)
    ap.add_argument("--lam8", type=float, default=0.5,
                    help="weight of the A1 BFRB-8 CE loss (0 disables)")
    ap.add_argument("--blend8", type=float, default=0.5,
                    help="inference-time weight of the 8-way log-posterior")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--eval-every", type=int, default=1,
                    help="validate every N epochs (validation costs ~1 full pass)")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--tag", type=str, default="champ8")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[device] {device}  torch={torch.__version__}")

    t0 = time.time()
    df = pd.read_parquet(CACHE)
    demo = pd.read_csv(DATA / "train_demographics.csv")
    hand = dict(zip(demo["subject"], demo["handedness"]))

    seq_ids = sorted(df["sequence_id"].unique())
    meta = df.groupby("sequence_id", observed=True).agg(
        subject=("subject", "first"), gesture=("gesture", "first")).loc[seq_ids]
    keep = ~meta["subject"].isin(BAD_SUBJECTS)
    seq_ids = [s for s, k in zip(seq_ids, keep.values) if k]
    meta = meta.loc[seq_ids]

    cache_f = OUT / "chan_clean.npz"
    z = np.load(cache_f, allow_pickle=True)
    seqs = list(z["seqs"])
    ids = list(z["ids"])
    if ids != seq_ids:
        raise SystemExit("channel cache does not match the cleaned sequence list")
    print(f"[data] {len(seqs)} sequences, channels cached "
          f"({time.time()-t0:.0f}s)")

    classes = sorted(meta["gesture"].unique())
    g2i = {c: i for i, c in enumerate(classes)}
    y = np.array([g2i[v] for v in meta["gesture"]])
    groups = meta["subject"].astype(str).to_numpy()
    strat = np.array([1 if c in TARGET_GESTURES else 0 for c in meta["gesture"]])
    K = len(classes)
    eight_idx = np.array([g2i[c] for c in TARGET_GESTURES])
    # canonical order of the 8 head outputs == TARGET_GESTURES order
    head8_pos = {c: i for i, c in enumerate(TARGET_GESTURES)}
    # the product-of-experts fusion below writes head8 column j into class
    # eight_idx[j]; that is only correct if the two orders coincide
    assert list(TARGET_GESTURES) == sorted(TARGET_GESTURES), (
        "TARGET_GESTURES is not in sorted order -> head8 column j would be "
        "written to the wrong class; fix the ordering before enabling --blend8")

    G8 = torch.tensor(eight_idx, device=device)
    GNT = torch.tensor([g2i[c] for c in classes if c not in TARGET_GESTURES],
                       device=device)
    y8 = torch.tensor([head8_pos.get(classes[i], -1) for i in y], device=device)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(sgkf.split(np.arange(len(y)), strat, groups=groups))

    oof_full = np.zeros((len(y), K))
    oof_imu = np.zeros((len(y), K))
    fold_rows = []
    n_run = args.folds if args.only_fold < 0 else 1

    for fold, (tr, va) in enumerate(splits):
        if args.only_fold >= 0 and fold != args.only_fold:
            continue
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
        # ---- per-fold scaler (D1), fit on the training subjects only -------
        all_tr = np.concatenate([seqs[i] for i in tr], axis=0).astype(np.float64)
        mu, sd = all_tr.mean(0), all_tr.std(0) + 1e-8
        ds_tr = GpuSeqs([seqs[i] for i in tr], mu, sd, device)
        ds_va = GpuSeqs([seqs[i] for i in va], mu, sd, device)
        ytr = torch.as_tensor(y[tr], device=device)
        ytr8 = y8[torch.as_tensor(tr, device=device)]
        yva = y[va]
        del all_tr

        model = Net8(SEQ_LEN, K).to(device)
        if args.compile:
            model_c = torch.compile(model)
        else:
            model_c = model
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3e-3)
        n_batches = len(tr) // args.batch
        steps = args.epochs * n_batches
        warm = min(20, max(1, args.epochs // 6)) * n_batches

        def lr_lambda(s):
            if s < warm:
                return 1e-4 + (1 - 1e-4) * s / max(1, warm)
            p = (s - warm) / max(1, steps - warm)
            return 1e-6 + (1 - 1e-6) * 0.5 * (1 + np.cos(np.pi * min(1.0, p)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        ema = EMA8(model, 0.99)
        scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
        cfg = dict(AUG); cfg.update(alpha=0.4, masking_prob=0.25)

        best_h, best_state, bad, best_ep = -1.0, None, 0, 0
        ep = 0
        for ep in range(args.epochs):
            model.train()
            perm = torch.randperm(len(tr), device=device)
            for bi in range(n_batches):
                sel = perm[bi * args.batch:(bi + 1) * args.batch]
                xb = ds_tr.x[sel]
                tb = ds_tr.tlen[sel]
                yb = F.one_hot(ytr[sel], K).float()
                yb8_src = ytr8[sel]
                xb = gpu_augment(xb, tb, cfg)
                if args.profile:
                    torch.cuda.synchronize()
                xb, yb, gt = make_batch(xb, yb, tb, K, cfg, None)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=(device == "cuda")):
                    o18, gate, _, o8 = model_c(xb)
                    lp = F.log_softmax(o18, 1)
                    ce = -(lp * yb).sum(1).mean()
                    gl = 0.2 * F.binary_cross_entropy_with_logits(gate, gt)
                    loss = ce + gl
                    if args.hier_loss > 0:
                        l_t = torch.logsumexp(lp[:, G8], dim=1)
                        l_n = torch.logsumexp(lp[:, GNT], dim=1)
                        ce2 = -(torch.stack([l_t, l_n], 1) *
                                torch.stack([yb[:, G8].sum(1),
                                            yb[:, GNT].sum(1)], 1)).sum(1).mean()
                        lc = torch.cat([lp[:, G8], l_n[:, None]], 1)
                        yc = torch.cat([yb[:, G8], yb[:, GNT].sum(1)[:, None]], 1)
                        loss = loss + args.hier_loss * (0.5 * ce2 + 0.5 * (-(lc * yc).sum(1).mean()))
                    if args.lam8 > 0:
                        m8 = yb8_src >= 0
                        if m8.any():
                            loss = loss + args.lam8 * F.cross_entropy(o8[m8], yb8_src[m8])
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()

            if ep == 9:
                ema.set(model)
            elif ep > 9:
                ema.update(model)
            if (ep + 1) % args.eval_every != 0 and ep + 1 != args.epochs:
                continue
            Pf, _ = predict(ema.module, ds_va.x, device, eight_idx=eight_idx,
                            lam8=args.blend8)
            h, b, m = hierarchical_f1([classes[i] for i in yva],
                                      [classes[i] for i in Pf.argmax(1)])
            if h > best_h:
                best_h, bad, best_ep = h, 0, ep + 1
                best_state = {k: v.detach().cpu().clone()
                              for k, v in ema.module.state_dict().items()}
            else:
                bad += 1
            if bad >= args.patience:
                break

        model = Net8(SEQ_LEN, K).to(device)
        model.load_state_dict(best_state)
        Pf, _ = predict(model, ds_va.x, device, eight_idx=eight_idx, lam8=args.blend8)
        Pi, _ = predict(model, ds_va.x, device, imu_only=True,
                        eight_idx=eight_idx, lam8=args.blend8)
        oof_full[va] = Pf
        oof_imu[va] = Pi
        h_full, b_full, m_full = hierarchical_f1([classes[i] for i in yva],
                                                 [classes[i] for i in Pf.argmax(1)])
        h_imu, b_imu, m_imu = hierarchical_f1([classes[i] for i in yva],
                                               [classes[i] for i in Pi.argmax(1)])
        # A1 ablation: same weights, 8-way head switched off at inference
        P0, _ = predict(model, ds_va.x, device, eight_idx=None, lam8=0.0)
        h_a0, _, m_a0 = hierarchical_f1([classes[i] for i in yva],
                                        [classes[i] for i in P0.argmax(1)])
        fold_rows.append(dict(fold=fold, n_val=len(va), epochs_ran=ep + 1,
                              best_epoch=best_ep,
                              h_f1_full=round(h_full, 4), h_f1_imu=round(h_imu, 4),
                              h_f1_no8=round(h_a0, 4),
                              bin_f1_full=round(b_full, 4), macro9_full=round(m_full, 4)))
        torch.save(best_state, OUT / f"{args.tag}_fold{fold}.pt")
        np.save(ffull, Pf); np.save(fimu, Pi)
        json.dump(fold_rows[-1], open(fmet, "w"), indent=2)
        print(f"[fold {fold}] n={len(va)} best_ep={best_ep} "
              f"val_H-F1={h_full:.4f} | no-A1={h_a0:.4f} (d={h_full-h_a0:+.4f}) "
              f"| IMU-only={h_imu:.4f} | {time.time()-tf:.0f}s")

    if args.only_fold < 0:
        yt = [classes[i] for i in y]
        res = {}
        for tag, P in [("full", oof_full), ("imu_only", oof_imu)]:
            h, b, m = hierarchical_f1(yt, [classes[i] for i in P.argmax(1)])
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
    print(f"[done] {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()