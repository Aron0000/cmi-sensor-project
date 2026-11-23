# -*- coding: utf-8 -*-
"""
Stage 2c (TTA) - test-time augmentation for the run-#2 fold models.

The five fold checkpoints saved by `stage2c_public_cnn.py --tag cnn_hier` are
re-loaded, and each validation fold is scored with the *average of 1 clean +
K augmented forward passes* (stretch / shift / jitter only - no sensor dropout
at test time).  This is a standard, cheap ensemble-over-perturbations trick.

Fold reconstruction must be bit-identical to training:
  * channel cache  chan_clean.npz (built once, deterministic)
  * fold split     StratifiedGroupKFold(5, shuffle=True, random_state=42)
                   stratified on Target/Non-Target, grouped by subject
  * per-fold scaler fit on the training fold only

Run:  ./.venv/Scripts/python.exe stage2c_tta.py --passes 8
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, accuracy_score

from stage2c_public_cnn import (TwoBranchNet, SeqDS, pad_pre, Augment, SEQ_LEN,
                                IMU_DIM, TARGET_GESTURES, BAD_SUBJECTS, OUT)
from stage2c_ensemble import make_fast_hf1

ROOT = Path("E:/cmi-detect")
S1 = ROOT / "outputs/stage1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", type=int, default=8)
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    classes = json.load(open(OUT / "public_cnn_classes.json", encoding="utf-8"))
    K = len(classes)
    hf1 = make_fast_hf1(classes)

    z = np.load(OUT / "chan_clean.npz", allow_pickle=True)
    seqs, ids = list(z["seqs"]), list(z["ids"])
    idx = pd.read_csv(S1 / "train_sequence_index.csv")
    keep = (~idx["subject"].astype(str).isin(BAD_SUBJECTS)).to_numpy()
    sub = idx.loc[keep, "subject"].astype(str).to_numpy()
    gest = idx.loc[keep, "gesture"].to_numpy()
    assert ids == sorted(idx.loc[keep, "sequence_id"].tolist()), "cache/order mismatch"

    y = np.array([classes.index(g) for g in gest])
    groups = sub
    strat = np.array([1 if c in TARGET_GESTURES else 0 for c in gest])
    N = len(y)

    aug = Augment(p_dropout=0.0)          # TTA: keep sensors, perturb time only
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros((N, K))

    t0 = time.time()
    for fold, (tr, va) in enumerate(sgkf.split(np.arange(N), strat, groups=groups)):
        all_tr = np.concatenate([seqs[i] for i in tr], axis=0).astype(np.float64)
        mu, sd = all_tr.mean(0), all_tr.std(0) + 1e-8
        va_x = [(seqs[i] - mu) / sd for i in va]

        model = TwoBranchNet(SEQ_LEN, K).to(device)
        model.load_state_dict(torch.load(OUT / f"cnn_hier_fold{fold}.pt",
                                         map_location=device))
        model.eval()

        acc_p = np.zeros((len(va), K))
        with torch.no_grad():
            for p in range(args.passes + 1):
                ds = SeqDS(va_x, y[va], train=(p > 0))     # p==0 -> clean pass
                dl = torch.utils.data.DataLoader(ds, batch_size=args.batch,
                                                 shuffle=False, num_workers=0,
                                                 collate_fn=collate_eval)
                pos = 0
                for X, _ in dl:
                    X = X.to(device)
                    pr = torch.softmax(model(X)[0].float(), 1).cpu().numpy()
                    acc_p[pos:pos + len(pr)] += pr
                    pos += len(pr)
        acc_p /= (args.passes + 1)
        oof[va] = acc_p
        h, b, m, b8 = hf1(y[va], acc_p.argmax(1))
        print(f"[fold {fold}] n={len(va)} TTA H-F1={h:.4f}  ({time.time()-t0:.0f}s)")

    h, b, m, b8 = hf1(y, oof.argmax(1))
    m18 = f1_score(y, oof.argmax(1), average="macro")
    acc = accuracy_score(y, oof.argmax(1))
    print(f"\n[OOF TTA] H-F1={h:.4f} (bin={b:.4f}, macro9={m:.4f}) "
          f"macro18={m18:.4f} bfrb8={b8:.4f} acc={acc:.4f}")

    np.save(OUT / "cnn_hier_oof_full_tta.npy", oof)
    json.dump(dict(passes=args.passes, h_f1=round(float(h), 4),
                   binary_f1=round(float(b), 4), macro_f1_9class=round(float(m), 4),
                   macro_f1_18class=round(float(m18), 4),
                   bfrb8_macro_f1=round(float(b8), 4), accuracy=round(float(acc), 4)),
              open(OUT / "tta_metrics.json", "w"), indent=2)
    print("saved -> outputs/stage2c/cnn_hier_oof_full_tta.npy, tta_metrics.json")


def collate_eval(batch):
    xs, ys = zip(*batch)
    return torch.stack(xs), torch.tensor(ys)


if __name__ == "__main__":
    main()
