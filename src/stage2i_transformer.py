# -*- coding: utf-8 -*-
"""
Stage 2i - architecturally heterogeneous ensemble member: a temporal Transformer.

Why this file exists
--------------------
stage2g measured that the three stage-2f CNN seeds agree with each other on
87.7-88.4% of the validation rows (i.e. they are near-duplicates), while two CNNs
that differ in loss and epoch budget (cnn_hier vs public_cnn) agree on 87.1% and
m42 vs cnn_hier only on 85.6%.  Seed diversity therefore buys almost nothing.
The only way to raise the ensemble ceiling is a member whose ERRORS are
decorrelated, which means a different architecture, not a different seed.

Design (deliberately disjoint from stage2c's SE-CNN):
  * no 1-D convolution anywhere; global self-attention over the 100 timesteps
  * learned positional embedding, pre-norm TransformerEncoder blocks
  * cls-token pooling + mean pooling concatenated
  * the IMU branch is NOT split into acc/rot sub-branches; instead a per-channel
    learned embedding projects all 39 channels into the model dimension, so the
    model must discover channel groupings itself
  * a modality embedding (IMU / THM / ToF) is added so the attention can learn
    cross-sensor dependencies explicitly
Reuses stage2f_champion's GPU-resident data path and batched GPU augmentation
(E2/E3), so a full 5-fold run takes ~1/3 of the CNN wall clock.

Fold split is identical to every other member: StratifiedGroupKFold(5,
shuffle=True, random_state=42) grouped by subject -> OOF rows align.

Run:  ./.venv/Scripts/python.exe stage2i_transformer.py --tag tf42
"""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

import stage2f_champion as CF

CACHE = CF.CACHE
DATA = CF.DATA
OUT = CF.OUT
TARGET_GESTURES = CF.TARGET_GESTURES
BAD_SUBJECTS = CF.BAD_SUBJECTS
SEQ_LEN = CF.SEQ_LEN
IMU_DIM = CF.IMU_DIM
N_CH = CF.N_CH
SEED = 42
GpuSeqs = CF.GpuSeqs
gpu_augment = CF.gpu_augment
hierarchical_f1 = CF.hierarchical_f1


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
class TemporalTransformer(nn.Module):
    """Architecturally disjoint from the SE-CNN: no 1-D convolution anywhere.

    Compute budget (measured on the RTX 2080, 8 GB):
      * flattening the whole (L=100, C=39) grid -> 3,900 tokens: OOM and ~10 s
        per step. Self-attention is O(N^2), so token count dominates.
      * one Transformer over L*8 tokens per group -> 41.6 s/epoch, still far
        too slow (the CNN baseline needs 2.24 s/epoch).

    Final design: pool each sensor group's channels down to a small fixed
    number of "summary" features per timestep, then attend over TIME only
    (L + 1 tokens per group). Tokens drop from 3,900 to ~101 per group while
    attention still runs globally across timesteps -- which is the property the
    SE-CNN cannot offer, since its receptive field is bounded by its kernel
    stack. A light cross-modality encoder mixes the three group CLS tokens.
    """

    GROUPS = [("imu", list(range(0, 14))), ("thm", list(range(14, 19))),
              ("tof", list(range(19, 39)))]
    N_SUMMARY = 4          # summary features per timestep, per group

    def __init__(self, n_ch=N_CH, d_model=192, nhead=8, layers=4,
                 ff=384, dropout=0.3, n_classes=18, tlen=SEQ_LEN):
        super().__init__()
        self.d_model, self.tlen, self.n_ch = d_model, tlen, n_ch
        S = self.N_SUMMARY
        # channel -> summary projection (Linear over the channel dim)
        self.grp_ch = nn.ModuleList([nn.Linear(len(idx), S * d_model)
                                     for _, idx in self.GROUPS])
        self.grp_slot = nn.ParameterList(
            [nn.Parameter(torch.randn(1, 1, S, d_model) * 0.02) for _ in self.GROUPS])
        self.pos_t = nn.ParameterList(
            [nn.Parameter(torch.randn(1, tlen, 1, d_model) * 0.02)
             for _ in self.GROUPS])
        self.in_norm = nn.ModuleList([nn.LayerNorm(d_model) for _ in self.GROUPS])
        self.cls = nn.ParameterList(
            [nn.Parameter(torch.randn(1, 1, d_model) * 0.02) for _ in self.GROUPS])

        def blk():
            return nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=ff, dropout=dropout,
                activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.ModuleList([nn.TransformerEncoder(
            blk(), num_layers=layers, enable_nested_tensor=False)
            for _ in self.GROUPS])
        self.out_norm = nn.ModuleList([nn.LayerNorm(d_model) for _ in self.GROUPS])
        self.cross = nn.TransformerEncoder(
            blk(), num_layers=2, enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.Linear(4 * d_model, 384, bias=False), nn.BatchNorm1d(384),
            nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(384, 192, bias=False), nn.BatchNorm1d(192), nn.SiLU(),
            nn.Dropout(dropout))
        self.cls_out = nn.Linear(192, n_classes)
        self.mid_out = nn.Linear(192, 3)

    def forward(self, x):
        B, L, C = x.shape
        S = self.N_SUMMARY
        toks = []
        for gi, (_, idx) in enumerate(self.GROUPS):
            g = x[:, :, idx]                                    # (B,L,Cg)
            v = self.grp_ch[gi](g)                             # (B,L,S*d)
            v = v.reshape(B, L, S, self.d_model)               # (B,L,S,d)
            h = v + self.grp_slot[gi] + self.pos_t[gi][:, :L]  # (B,L,S,d)
            # fold the S summary features into the d axis -> L tokens
            z = self.in_norm[gi](h).mean(2)                    # (B,L,d)
            z = torch.cat([self.cls[gi].expand(B, -1, -1), z], dim=1)
            z = self.out_norm[gi](self.enc[gi](z))
            toks.append(z)                                     # (B,L+1,d)
        # cross-modality encoder over the concatenated group tokens
        cat = torch.cat(toks, dim=1)                           # (B,3(L+1),d)
        cat = self.cross(cat)
        cls3 = torch.stack([t[:, 0] for t in cat.split(L + 1, dim=1)], dim=1)
        pooled = torch.stack([t[:, 1:].mean(1) for t in cat.split(L + 1, dim=1)], dim=1)
        feat = self.head(torch.cat([cls3.mean(1), pooled.mean(1),
                                     cls3[:, 0], pooled[:, 2]], dim=1))
        return self.cls_out(feat), self.mid_out(feat)


class EMA_T:
    def __init__(self, model, decay=0.99):
        self.decay = decay
        self.module = type(model)(n_ch=N_CH, n_classes=model.cls_out.out_features,
                                  tlen=model.tlen).to(next(model.parameters()).device)
        self.module.load_state_dict(model.state_dict())
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def set(self, model):
        self.module.load_state_dict(model.state_dict())

    @torch.no_grad()
    def update(self, model):
        esd = self.module.state_dict(); msd = model.state_dict()
        keys = [k for k in esd if esd[k].dtype.is_floating_point]
        torch._foreach_mul_([esd[k] for k in keys], self.decay)
        torch._foreach_add_([esd[k] for k in keys], [msd[k] for k in keys],
                            alpha=1 - self.decay)


@torch.no_grad()
def predict(model, X, device, bs=256, imu_only=False, amp_on=True):
    model.eval()
    P = []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs]
        if imu_only:
            xb = xb.clone()
            xb[:, :, IMU_DIM:] = 0.0
        with torch.autocast("cuda", enabled=(amp_on and device == "cuda")):
            logits, _ = model(xb)
        P.append(torch.softmax(logits.float(), 1).cpu().numpy())
    return np.concatenate(P), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=180)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--patience", type=int, default=45)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--wd", type=float, default=3e-3)
    ap.add_argument("--eval-every", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hier-loss", type=float, default=1.0)
    ap.add_argument("--aux-mid", type=float, default=0.2)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--head", type=int, default=8)
    ap.add_argument("--tag", type=str, default="tf42")
    ap.add_argument("--folds", type=str, default="0,1,2,3,4",
                    help="subset of folds to TRAIN (folds whose per-fold OOF "
                         "already exists are always skipped, so a crash only "
                         "costs the fold in progress)")
    ap.add_argument("--no-amp", action="store_true",
                    help="disable autocast; fp16 matmuls in the attention "
                         "stack are the prime suspect for the illegal memory "
                         "access seen on fold 2")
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
    z = np.load(OUT / "chan_clean.npz", allow_pickle=True)
    seqs = list(z["seqs"])
    assert list(z["ids"]) == seq_ids, "channel cache does not match sequence list"

    classes = sorted(meta["gesture"].unique())
    g2i = {c: i for i, c in enumerate(classes)}
    y = np.array([g2i[v] for v in meta["gesture"]])
    groups = meta["subject"].astype(str).to_numpy()
    strat = np.array([1 if c in TARGET_GESTURES else 0 for c in meta["gesture"]])
    K = len(classes)
    G8 = torch.tensor([g2i[c] for c in TARGET_GESTURES], device=device)
    GNT = torch.tensor([g2i[c] for c in classes if c not in TARGET_GESTURES],
                       device=device)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(sgkf.split(np.arange(len(y)), strat, groups=groups))

    oof_full = np.zeros((len(y), K))
    oof_imu = np.zeros((len(y), K))
    fold_rows = []

    want = [int(v) for v in args.folds.split(",") if v != ""]
    for fold, (tr, va) in enumerate(splits):
        # --- resume: reuse a fold whose OOF is already on disk -------------
        ffull = OUT / f"{args.tag}_oof_fold{fold}_full.npy"
        fimu = OUT / f"{args.tag}_oof_fold{fold}_imu.npy"
        fmet = OUT / f"{args.tag}_fold{fold}_meta.json"
        if ffull.exists() and fimu.exists() and fmet.exists():
            oof_full[va] = np.load(ffull)
            oof_imu[va] = np.load(fimu)
            fold_rows.append(json.load(open(fmet)))
            print(f"[fold {fold}] cached -> H-F1="
                  f"{fold_rows[-1]['h_f1_full']:.4f} (skipped)")
            continue
        if fold not in want:
            # A .pt from an earlier crashed run exists but the OOF was never
            # written: rebuild it by re-running the checkpoint forward pass
            # instead of paying for training again.
            ck = OUT / f"{args.tag}_fold{fold}.pt"
            if ck.exists():
                all_tr = np.concatenate([seqs[i] for i in tr],
                                        axis=0).astype(np.float64)
                mu, sd = all_tr.mean(0), all_tr.std(0) + 1e-8
                ds_va = GpuSeqs([seqs[i] for i in va], mu, sd, device)
                del all_tr
                mdl = TemporalTransformer(d_model=args.d_model,
                                          layers=args.layers,
                                          nhead=args.head, n_classes=K).to(device)
                mdl.load_state_dict(torch.load(ck, map_location=device))
                Pf, _ = predict(mdl, ds_va.x, device)
                Pi, _ = predict(mdl, ds_va.x, device, imu_only=True)
                oof_full[va], oof_imu[va] = Pf, Pi
                yva = y[va]
                hf, _, mf = hierarchical_f1([classes[i] for i in yva],
                                            [classes[i] for i in Pf.argmax(1)])
                hi, _, _ = hierarchical_f1([classes[i] for i in yva],
                                           [classes[i] for i in Pi.argmax(1)])
                fold_rows.append(dict(fold=fold, best_epoch=-1,
                                      h_f1_full=round(hf, 4),
                                      h_f1_imu=round(hi, 4), macro9=round(mf, 4)))
                np.save(ffull, Pf); np.save(fimu, Pi)
                json.dump(fold_rows[-1], open(fmet, "w"), indent=2)
                print(f"[fold {fold}] replayed from ckpt -> H-F1={hf:.4f}")
                del mdl, ds_va
                gc.collect(); torch.cuda.empty_cache()
                continue
            print(f"[fold {fold}] not in --folds, skipped")
            continue
        tf = time.time()
        all_tr = np.concatenate([seqs[i] for i in tr], axis=0).astype(np.float64)
        mu, sd = all_tr.mean(0), all_tr.std(0) + 1e-8
        ds_tr = GpuSeqs([seqs[i] for i in tr], mu, sd, device)
        ds_va = GpuSeqs([seqs[i] for i in va], mu, sd, device)
        ytr = torch.as_tensor(y[tr], device=device)
        yva = y[va]
        del all_tr

        model = TemporalTransformer(d_model=args.d_model, layers=args.layers,
                                    nhead=args.head, n_classes=K).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                weight_decay=args.wd)
        nb = len(tr) // args.batch
        steps = args.epochs * nb
        warm = min(20, max(1, args.epochs // 6)) * nb

        def lr_lambda(s):
            if s < warm:
                return 1e-4 + (1 - 1e-4) * s / max(1, warm)
            p = (s - warm) / max(1, steps - warm)
            return 1e-6 + (1 - 1e-6) * 0.5 * (1 + np.cos(np.pi * min(1.0, p)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        ema = EMA_T(model, 0.99)
        amp_on = (device == "cuda") and not args.no_amp
        scaler = torch.amp.GradScaler("cuda", enabled=amp_on)
        cfg = dict(CF.AUG); cfg.update(alpha=0.4, masking_prob=0.25)

        best_h, best_state, bad, best_ep = -1.0, None, 0, 0
        ep = 0
        for ep in range(args.epochs):
            model.train()
            perm = torch.randperm(len(tr), device=device)
            for bi in range(nb):
                sel = perm[bi * args.batch:(bi + 1) * args.batch]
                xb = gpu_augment(ds_tr.x[sel], ds_tr.tlen[sel], cfg)
                yb = F.one_hot(ytr[sel], K).float()
                xb, yb, _ = CF.make_batch(xb, yb, ds_tr.tlen[sel], K, cfg, None)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=amp_on):
                    logits, mid = model(xb)
                    lp = F.log_softmax(logits, 1)
                    loss = -(lp * yb).sum(1).mean()
                    if args.hier_loss > 0:
                        l_t = torch.logsumexp(lp[:, G8], dim=1)
                        l_n = torch.logsumexp(lp[:, GNT], dim=1)
                        ce2 = -(torch.stack([l_t, l_n], 1) *
                                torch.stack([yb[:, G8].sum(1),
                                            yb[:, GNT].sum(1)], 1)).sum(1).mean()
                        lc = torch.cat([lp[:, G8], l_n[:, None]], 1)
                        yc = torch.cat([yb[:, G8], yb[:, GNT].sum(1)[:, None]], 1)
                        loss = loss + args.hier_loss * (
                            0.5 * ce2 + 0.5 * (-(lc * yc).sum(1).mean()))
                    if args.aux_mid > 0:
                        # modality present/absent per row, from the mask that
                        # make_batch / gpu_augment may have zeroed
                        present = (xb[:, :, IMU_DIM:].abs().sum(1).sum(1) > 0)
                        tgt = torch.where(present,
                                          torch.full_like(present, 2, dtype=torch.long),
                                          torch.full_like(present, 1, dtype=torch.long))
                        loss = loss + args.aux_mid * F.cross_entropy(mid, tgt)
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
            P, _ = predict(ema.module, ds_va.x, device, amp_on=amp_on)
            h, b, m = hierarchical_f1([classes[i] for i in yva],
                                      [classes[i] for i in P.argmax(1)])
            if h > best_h:
                best_h, bad, best_ep = h, 0, ep + 1
                best_state = {k: v.detach().cpu().clone()
                              for k, v in ema.module.state_dict().items()}
            else:
                bad += 1
            if bad >= args.patience:
                break

        model = TemporalTransformer(d_model=args.d_model, layers=args.layers,
                                    nhead=args.head, n_classes=K).to(device)
        model.load_state_dict(best_state)
        Pf, _ = predict(model, ds_va.x, device, amp_on=amp_on)
        Pi, _ = predict(model, ds_va.x, device, imu_only=True, amp_on=amp_on)
        oof_full[va] = Pf
        oof_imu[va] = Pi
        hf, bf, mf = hierarchical_f1([classes[i] for i in yva],
                                    [classes[i] for i in Pf.argmax(1)])
        hi, bi, mi = hierarchical_f1([classes[i] for i in yva],
                                     [classes[i] for i in Pi.argmax(1)])
        fold_rows.append(dict(fold=fold, best_epoch=best_ep, h_f1_full=round(hf, 4),
                              h_f1_imu=round(hi, 4), macro9=round(mf, 4)))
        torch.save(best_state, OUT / f"{args.tag}_fold{fold}.pt")
        # persist per-fold OOF immediately: a crash in a later fold must not
        # discard the hours already spent on the earlier ones
        np.save(ffull, oof_full[va])
        np.save(fimu, oof_imu[va])
        json.dump(fold_rows[-1], open(fmet, "w"), indent=2)
        print(f"[fold {fold}] best_ep={best_ep} H-F1={hf:.4f} "
              f"| IMU-only={hi:.4f} | {time.time()-tf:.0f}s")

        # free everything this fold held on the GPU; otherwise ds_tr/ds_va
        # stay resident and fold N carries the memory of all folds < N
        del model, ema, opt, sched, scaler, ds_tr, ds_va, ytr
        gc.collect()
        torch.cuda.empty_cache()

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

    # --- diversity report against the existing CNN members ------------------
    print("\n=== prediction agreement with existing members ===")
    others = {}
    for t, p in [("cnn_hier", "cnn_hier_oof_full.npy"),
                 ("cnn_public", "public_cnn_oof_full.npy"),
                 ("m42", "m42_oof_full.npy"), ("m43", "m43_oof_full.npy"),
                 ("m44", "m44_oof_full.npy")]:
        f = OUT / p
        if f.exists():
            others[t] = np.load(f).argmax(1)
    mine = oof_full.argmax(1)
    for t, pr in others.items():
        print(f"  tf vs {t:12s} agree={(mine == pr).mean():.4f}")
    agree = np.mean([(mine == pr).mean() for pr in others.values()])
    print(f"  mean agreement with the CNN family = {agree:.4f} "
          f"(the 3 CNN seeds agree among themselves at ~0.880)")

    json.dump(dict(args=vars(args), classes=classes, folds=fold_rows, overall=res),
              open(OUT / f"{args.tag}_metrics.json", "w"), indent=2)
    np.save(OUT / f"{args.tag}_oof_full.npy", oof_full)
    np.save(OUT / f"{args.tag}_oof_imu.npy", oof_imu)
    np.save(OUT / f"{args.tag}_y.npy", y)
    np.save(OUT / f"{args.tag}_groups.npy", groups)
    json.dump(classes, open(OUT / f"{args.tag}_classes.json", "w"))
    print(f"[done] {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()