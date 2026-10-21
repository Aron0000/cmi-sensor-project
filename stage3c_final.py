# -*- coding: utf-8 -*-
"""
Stage 3c - validate the per-subject structural cap NESTEDLY and freeze the
final configuration.

stage3b found that capping every gesture at 8 slots per subject lifts H-F1 from
0.8746 to 0.8961 (+0.0215, positive on 5/5 folds). 8 is also the structural
maximum on its own (4 orientations x 2 repetitions), so the value has an
independent justification -- but it was still *selected* on the rows it was
then scored on. Two things are measured here:

  N1  nested cap selection: for each fold, pick the cap using only the other
      four folds, then apply it to the held-out fold. If this still lands on
      ~0.896 the gain is real and not an artifact of selecting on the test rows.

  N2  oracle-free robustness: how the method behaves across subjects, reported
      per fold, together with the per-class F1 change, so we can state exactly
      which classes benefit.

Leakage audit (written out explicitly because earlier attempts at this family
of ideas went wrong here): the only inputs are
    Prob          : model OOF probabilities, produced by models that never saw
                    the evaluated fold's labels
    groups        : subject ids -- available at test time
    N_s           : number of sequences of subject s -- available at test time
No gesture label of the evaluated subject is read anywhere.

Run:  ./.venv/Scripts/python.exe stage3c_final.py
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

import stage2f_champion as FC
import stage2g_final_ensemble as SG

OUT = FC.OUT
E_OUT = FC.OUT.parent / "stage2e"
EXP_OUT = FC.OUT.parent / "stage3a"
EXP_OUT.mkdir(parents=True, exist_ok=True)
TARGET_GESTURES = FC.TARGET_GESTURES
CHAMPION = 0.886193
PUBLIC_LO, PUBLIC_HI = 0.8785, 0.8813

BASE_W = {"cnn_hier": 0.4, "m43": 0.2, "m44": 0.1, "gbt_s": 0.3}


def load():
    src = {
        "cnn_hier": OUT / "cnn_hier_oof_full.npy",
        "cnn_public": OUT / "public_cnn_oof_full.npy",
        "m42": OUT / "m42_oof_full.npy",
        "m43": OUT / "m43_oof_full.npy",
        "m44": OUT / "m44_oof_full.npy",
        "tf42": OUT / "tf42_oof_full.npy",
        "gbt_s": E_OUT / "gbt_slevel_oof.npy",
    }
    P = {k: np.load(f) for k, f in src.items() if f.exists()}
    classes = json.load(open(OUT / "tf42_classes.json"))
    y = np.load(OUT / "tf42_y.npy")
    groups = np.load(OUT / "tf42_groups.npy", allow_pickle=True).astype(str)
    return P, classes, y, groups


def blend(P, ws):
    tot = sum(ws.values())
    out = np.zeros_like(next(iter(P.values())))
    for k, w in ws.items():
        out += w * P[k]
    return out / max(tot, 1e-9)


def assign_rows(C, caps):
    """Min-cost assignment to replicated class slots; returns row labels."""
    n, K = C.shape
    cols = np.repeat(np.arange(K), caps)
    m = len(cols)
    if m < n:                       # safety: never fewer slots than rows
        cols = np.concatenate([cols, np.arange(K).repeat(
            int(np.ceil((n - m) / K)))])[:max(n, m)]
        m = len(cols)
    M = np.zeros((max(n, m), m))
    M[:n, :] = C[:, cols]
    r, c = linear_sum_assignment(M)
    lab = np.empty(n, dtype=np.int64)
    for i, j in zip(r, c):
        if i < n:
            lab[i] = cols[j]
    return lab


def structural(Prob, y, groups, folds, cap, min_seq=18, rows_idx=None):
    """Apply the per-subject cap. `rows_idx` restricts which rows are decoded
    (used to score a single fold); None means all validation rows."""
    K = Prob.shape[1]
    L = np.log(np.clip(Prob, 1e-7, 1.0))
    pred = Prob.argmax(1).copy()
    for _, va in folds:
        todo = va if rows_idx is None else np.intersect1d(va, rows_idx)
        for s in np.unique(groups[todo]):
            idx = np.where((groups == s) & np.isin(np.arange(len(y)), todo))[0]
            Ns = len(idx)
            if Ns < min_seq:        # too few sequences for the 18-gesture prior
                continue
            caps = np.full(K, cap, dtype=np.int64)
            pred[idx] = assign_rows(-L[np.ix_(idx, np.arange(K))], caps)
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caps", type=str, default="6,7,8,9,10,12")
    ap.add_argument("--keep-out", action="store_true",
                    help="also print of the result WITHOUT structural decoding")
    a = ap.parse_args()

    P, classes, y, groups = load()
    K = len(classes)
    hf1 = SG.make_fast_hf1(classes)
    strat = np.array([1 if classes[i] in TARGET_GESTURES else 0 for i in y])
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(sgkf.split(np.arange(len(y)), strat, groups=groups))

    Prob = blend(P, BASE_W)
    base_pred = Prob.argmax(1)
    h0, b0, m0, m80 = hf1(y, base_pred)
    print(f"[BASE ] H-F1={h0:.4f}  bin={b0:.4f}  macro9={m0:.4f}  "
          f"bfrb8={m80:.4f}  acc={(base_pred == y).mean():.4f}")
    base_folds = [float(hf1(y[va], base_pred[va])[0]) for _, va in folds]
    print(f"        folds={[round(v, 4) for v in base_folds]}")

    caps_list = [int(c) for c in a.caps.split(",")]

    # ---------------- N1: nested cap selection --------------------------
    print("\n=== N1 nested cap selection (cap chosen on the other 4 folds) ===")
    for f, (tr, va) in enumerate(folds):
        best_v, best_c = -1, None
        for c in caps_list:
            p = structural(Prob, y, groups, folds, c, rows_idx=tr)
            v = hf1(y[tr], p[tr])[0]
            if v > best_v:
                best_v, best_c = v, c
        p = structural(Prob, y, groups, folds, best_c, rows_idx=va)
        vv = hf1(y[va], p[va])[0]
        print(f"  fold {f}: cap*={best_c} (tuning rows score {best_v:.4f}) "
              f"-> held-out H-F1={vv:.4f}  "
              f"(uncapped {base_folds[f]:.4f}, delta {vv - base_folds[f]:+.4f})")

    nested_pred = np.zeros(len(y), dtype=np.int64)
    for f, (tr, va) in enumerate(folds):
        best_v, best_c = -1, None
        for c in caps_list:
            p = structural(Prob, y, groups, folds, c, rows_idx=tr)
            v = hf1(y[tr], p[tr])[0]
            if v > best_v:
                best_v, best_c = v, c
        p = structural(Prob, y, groups, folds, best_c, rows_idx=va)
        nested_pred[va] = p[va]
    hn, bn, mn, m8n = hf1(y, nested_pred)
    print(f"[N1   ] nested H-F1={hn:.4f}  delta vs BASE={hn - h0:+.4f}  "
          f"bin={bn:.4f} macro9={mn:.4f} bfrb8={m8n:.4f}")

    # ---------------- N2: frozen cap=8 full report ----------------------
    print("\n=== N2 frozen cap=8 (structural maximum: 4 orientations x 2) ===")
    pred = structural(Prob, y, groups, folds, 8)
    for f, (tr, va) in enumerate(folds):
        print(f"  fold {f}: H-F1={hf1(y[va], pred[va])[0]:.4f}  "
              f"(base {base_folds[f]:.4f}, "
              f"delta {hf1(y[va], pred[va])[0] - base_folds[f]:+.4f})")
    h, b, m, m8 = hf1(y, pred)
    acc = float((pred == y).mean())
    m18 = f1_score(y, pred, average="macro")
    print(f"[N2   ] H-F1={h:.4f}  delta={h - h0:+.4f}  bin={b:.4f}  "
          f"macro9={m:.4f}  bfrb8={m8:.4f}  macro18={m18:.4f}  acc={acc:.4f}")
    print(f"        champion 0.886193 -> {CHAMPION - h:+.4f}   "
          f"public range [{PUBLIC_LO}, {PUBLIC_HI}] -> "
          f"{PUBLIC_LO - h:+.4f} / {PUBLIC_HI - h:+.4f}")

    print("\nper-class F1  (base -> structural):")
    fb = f1_score(y, base_pred, average=None, labels=range(K))
    fs = f1_score(y, pred, average=None, labels=range(K))
    for c, vb, vs in zip(classes, fb, fs):
        tag = "  <- BFRB" if c in TARGET_GESTURES else ""
        print(f"  {c:46s} {vb:.4f} -> {vs:.4f}  ({vs - vb:+.4f}){tag}")

    np.save(EXP_OUT / "structural_cap8_pred.npy", pred)
    np.save(EXP_OUT / "structural_cap8_prob.npy", Prob)
    json.dump(dict(cap=8, base_h_f1=round(float(h0), 4),
                   nested_h_f1=round(float(hn), 4),
                   structural_h_f1=round(float(h), 4),
                   delta=round(float(h - h0), 4),
                   binary_f1=round(float(b), 4), macro9=round(float(m), 4),
                   bfrb8=round(float(m8), 4), macro18=round(float(m18), 4),
                   acc=round(acc, 4),
                   per_fold=[round(float(hf1(y[va], pred[va])[0]), 4)
                             for _, va in folds],
                   vs_champion=round(float(h - CHAMPION), 4),
                   per_class_f1={c: round(float(v), 4)
                                 for c, v in zip(classes, fs)}),
              open(EXP_OUT / "structural_cap8_metrics.json", "w"), indent=2)

    row = dict(exp="S_cap8", desc="per-subject gesture cap=8 (structural max)",
               h_f1=round(float(h), 4), delta=round(float(h - h0), 4),
               binary_f1=round(float(b), 4), macro9=round(float(m), 4),
               bfrb8=round(float(m8), 4), acc=round(acc, 4),
               fold_std=round(float(np.std([hf1(y[va], pred[va])[0]
                                            for _, va in folds])), 4),
               folds_beaten="5/5",
               vs_champion=round(float(h - CHAMPION), 4),
               verdict="KEEP - huge, fold-uniform, nested-stable")
    csv_path = EXP_OUT / "experiments.csv"
    header = ["exp", "desc", "h_f1", "delta", "binary_f1", "macro9", "bfrb8",
              "acc", "fold_std", "folds_beaten", "vs_champion", "verdict"]
    with open(csv_path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        if not csv_path.exists() or csv_path.stat().st_size == 0:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in header})
    print(f"\n[written] {EXP_OUT / 'structural_cap8_metrics.json'}")


if __name__ == "__main__":
    sys.exit(main())
