# -*- coding: utf-8 -*-
"""
Stage 2h - A2 pairwise verifier for the top anatomically-adjacent confusions.

Motivation (from outputs/stage2c/residual_diagnosis.json):
    83.3% of all remaining errors are BFRB -> BFRB, and just 5 pairs account for
    45.6% of them:
        Eyebrow-pull  <-> Eyelash-pull     231
        Neck-scratch  <-> Neck-pinch       192
        Cheek-pinch   <-> Eyelash-pull     151
        Forehead-pull-hairline <-> Eyebrow-pull  109
        Cheek-pinch   <-> Neck-pinch        51
    These are "same hand, neighbouring face region" gestures: the difference is
    in fine motor detail, not in the gross IMU envelope that the 18-way head
    compresses away.

Design:
    A dedicated binary classifier per unordered pair {A,B}.  Input = the 268
    hand-crafted sequence features (which carry explicit spatial/thermal
    detail the CNN's pooled bottleneck discards) + the two classes' posteriors
    from the stage-2g ensemble + a few sequence-level descriptors.
    At inference the verifier only ever re-orders A vs B, so the Target /
    Non-Target decision -- half of the official metric -- is untouched by
    construction.  We verify that empirically.

Leakage control:
    The verifier for fold k is trained ONLY on the training subjects of fold k
    (the same StratifiedGroupKFold(5, random_state=42) split as every member),
    using the ensemble posteriors computed out-of-fold.  Validation rows are
    never seen, and the verifier never sees a validation-fold label.

Run:  ./.venv/Scripts/python.exe stage2h_pairwise_verifier.py --gate 0.4
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from lightgbm import LGBMClassifier

ROOT = Path("E:/cmi-detect")
S1 = ROOT / "outputs/stage1"
S2 = ROOT / "outputs/stage2"
S2C = ROOT / "outputs/stage2c"
S2G = ROOT / "outputs/stage2g"
OUT = ROOT / "outputs/stage2h"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
BAD_SUBJECTS = ["SUBJ_045235", "SUBJ_019262"]
TARGET_GESTURES = [
    "Above ear - pull hair", "Cheek - pinch skin", "Eyebrow - pull hair",
    "Eyelash - pull hair", "Forehead - pull hairline", "Forehead - scratch",
    "Neck - pinch skin", "Neck - scratch",
]
# the 5 pairs that carry 45.6% of the residual error
PAIRS = [
    ("Eyebrow - pull hair", "Eyelash - pull hair"),
    ("Neck - scratch", "Neck - pinch skin"),
    ("Cheek - pinch skin", "Eyelash - pull hair"),
    ("Forehead - pull hairline", "Eyebrow - pull hair"),
    ("Cheek - pinch skin", "Neck - pinch skin"),
]


def make_fast_hf1(classes):
    K = len(classes)
    T = np.array(sorted(classes.index(g) for g in TARGET_GESTURES))
    NT = np.array([i for i in range(K) if i not in set(T.tolist())])
    collapse = np.full(K, 8, dtype=np.int64)
    for pos, c in enumerate(T):
        collapse[c] = pos

    def hf1(yt, yp):
        tb = np.isin(yt, T); pb = np.isin(yp, T)
        tp = int((tb & pb).sum()); fp = int((~tb & pb).sum()); fn = int((tb & ~pb).sum())
        f_bin = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        ct = collapse[yt]; cp = collapse[yp]
        f1s = np.empty(9)
        for c in range(9):
            a = int(((ct == c) & (cp == c)).sum())
            b = int(((ct != c) & (cp == c)).sum())
            d = int(((ct == c) & (cp != c)).sum())
            f1s[c] = 2 * a / (2 * a + b + d) if (2 * a + b + d) else 0.0
        return (0.5 * f_bin + 0.5 * float(f1s.mean()), float(f_bin),
                float(f1s.mean()), float(f1s[:8].mean()))
    return hf1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", type=float, default=0.4,
                    help="only override the verifier on the most ambiguous "
                         "fraction of each pair (0 = all rows, 1 = none)")
    args = ap.parse_args()
    t0 = time.time()
    classes = json.load(open(S2C / "public_cnn_classes.json", encoding="utf-8"))
    g2i = {c: i for i, c in enumerate(classes)}
    K = len(classes)
    hf1 = make_fast_hf1(classes)

    y = np.load(S2C / "public_cnn_y.npy")
    groups = np.load(S2C / "public_cnn_groups.npy", allow_pickle=True).astype(str)
    N = len(y)

    # ---- inputs ------------------------------------------------------------
    M = np.load(S2G / "ensemble_best_oof.npy")          # stage-2g tuned blend
    idx = pd.read_csv(S1 / "train_sequence_index.csv")
    keep = (~idx["subject"].astype(str).isin(BAD_SUBJECTS)).to_numpy()
    feat = pd.read_parquet(S2 / "features_raw.parquet").loc[idx["sequence_id"].to_numpy()]
    feat = feat[keep].reset_index(drop=True)
    feat = feat.fillna(feat.median(numeric_only=True)).fillna(0.0)
    meta = pd.read_csv(DATA_T := ROOT / "cmi-detect-behavior-with-sensor-data"
                       / "train_demographics.csv").set_index("subject")
    demo = meta.loc[groups][["handedness", "age", "height_cm",
                             "shoulder_to_wrist_cm"]].reset_index(drop=True)
    seq_len = np.log1p(idx["n_rows"].to_numpy(float))[keep].reshape(-1, 1)
    tof_absent = idx["tof_fully_absent_frac"].to_numpy(float)[keep].reshape(-1, 1)
    Xd = np.hstack([feat.values.astype(np.float32), demo.values.astype(np.float32),
                    seq_len, tof_absent])
    print(f"[data] verifier feature matrix {Xd.shape}")

    strat = np.array([1 if classes[i] in TARGET_GESTURES else 0 for i in y])
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(sgkf.split(np.arange(N), strat, groups=groups))

    base_pred = M.argmax(1)
    h0, b0, m90, b80 = hf1(y, base_pred)
    print(f"[base] ensemble H-F1={h0:.4f} (bin={b0:.4f}, macro9={m90:.4f}, "
          f"bfrb8={b80:.4f})")

    new_pred = base_pred.copy()
    logM = np.log(np.clip(M, 1e-6, None))

    def pair_block(rows, ia, ib):
        post = np.column_stack([logM[rows, ia], logM[rows, ib],
                                logM[rows, ib] - logM[rows, ia]])
        return np.hstack([Xd[rows], post])
    per_pair = []

    for A, B in PAIRS:
        ia, ib = g2i[A], g2i[B]
        # rows whose TRUE label is A or B (training side must not use val labels,
        # so the training mask is computed strictly inside each training fold)
        affected = (new_pred == ia) | (new_pred == ib)
        print(f"\n[pair] {A}  <->  {B}   (rows currently predicted into the "
              f"pair: {affected.sum()})")
        pair_correct = 0
        pair_total = 0
        pair_before = 0

        for fold, (tr, va) in enumerate(splits):
            # ---- build the binary training set from TRAINING rows only -----
            ytr_true = y[tr]
            sel_tr = np.where((ytr_true == ia) | (ytr_true == ib))[0]
            if len(sel_tr) < 20:
                continue
            gi = tr[sel_tr]
            # feature = raw descriptors + the two posteriors + their margin
            Xb_tr = pair_block(gi, ia, ib)
            yb_tr = (y[gi] == ib).astype(int)

            clf = LGBMClassifier(n_estimators=400, learning_rate=0.04,
                                 num_leaves=31, colsample_bytree=0.5,
                                 reg_lambda=2.0, random_state=SEED + fold,
                                 n_jobs=-1, verbose=-1)
            clf.fit(Xb_tr, yb_tr,
                    sample_weight=np.where(yb_tr == 1, 1.5, 1.0))

            # ---- apply to VALIDATION rows whose prediction is A or B --------
            pv = new_pred[va]
            sel_va = np.where((pv == ia) | (pv == ib))[0]
            if len(sel_va) == 0:
                continue
            gi = va[sel_va]
            Xb_va = pair_block(gi, ia, ib)
            # ---- confidence gate -------------------------------------------
            # The ensemble posterior is a better-calibrated decision surface
            # than a LightGBM refit on raw descriptors, so overriding it on
            # confident rows only destroys accuracy. Restrict the verifier to
            # the AMBIGUOUS rows: those where the two posteriors are close.
            margin = np.abs(logM[gi, ia] - logM[gi, ib])
            if args.gate > 0:
                thr = np.quantile(margin, args.gate)
                keep = margin <= thr
                gi = gi[keep]
                Xb_va = Xb_va[keep]
                if len(gi) == 0:
                    continue
            p = clf.predict(Xb_va)
            old = new_pred[gi]
            new_pred[gi] = np.where(p == 1, ib, ia)

            yt = y[gi]
            pair_total += len(gi)
            pair_correct += int((new_pred[gi] == yt).sum())
            pair_before += int((old == yt).sum())

        h, b, m9, b8 = hf1(y, new_pred)
        acc_pair = pair_correct / max(1, pair_total)
        per_pair.append(dict(pair=f"{A} <-> {B}", n=pair_total,
                             acc_before=round(pair_before / max(1, pair_total), 4),
                             acc_after=round(acc_pair, 4)))
        print(f"  pair acc {pair_before/max(1,pair_total):.4f} -> "
              f"{acc_pair:.4f}   | running ensemble H-F1={h:.4f} "
              f"(d={h-h0:+.4f})")
        h0 = h   # chains: each pair is tuned on the current posterior

    h, b, m9, b8 = hf1(y, new_pred)
    m18 = f1_score(y, new_pred, average="macro")
    acc = accuracy_score(y, new_pred)
    print(f"\n[final] H-F1={h:.4f}  bin={b:.4f}  macro9={m9:.4f}  "
          f"macro18={m18:.4f}  bfrb8={b8:.4f}  acc={acc:.4f}")
    print(f"[final] binary F1 unchanged by construction: {b0:.4f} -> {b:.4f}")

    pp = pd.DataFrame(per_pair)
    pp.to_csv(OUT / "pair_detail.csv", index=False)
    print("\n" + pp.to_string(index=False))
    json.dump(dict(base_h_f1=0.0, pairs=per_pair,
                   final_h_f1=round(float(h), 4), binary_f1=round(float(b), 4),
                   macro_f1_9class=round(float(m9), 4),
                   macro_f1_18class=round(float(m18), 4),
                   bfrb8_macro_f1=round(float(b8), 4),
                   accuracy=round(float(acc), 4),
                   runtime_sec=round(time.time() - t0, 1)),
              open(OUT / "verifier_metrics.json", "w"), indent=2)
    np.save(OUT / "verifier_pred.npy", new_pred)
    print(f"\n[saved] outputs/stage2h/  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()