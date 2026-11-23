# -*- coding: utf-8 -*-
"""
Stage 3b - structural prior: per-subject balanced assignment.

THE STRUCTURAL FACT (measured on train, no labels needed at inference)
---------------------------------------------------------------------
  * all 81 subjects perform EXACTLY the same 18 gestures (81/81, no exception)
  * every (subject, gesture, orientation) combination occurs EXACTLY twice
    (4,049 of 4,102 combos, 98.7%)
  * therefore a gesture's count within one subject is 2 x #orientations in
    {2,4,6,8} -- mean 5.59, subject size ~102 sequences
  * test.csv ships no `orientation` column and its sequence_counter is always
    0, so neither orientations nor pairings are observable at test time

WHAT IS LEFT THAT IS ACTUALLY OBSERVABLE WITHOUT LABELS
  * the number of sequences N_s belonging to subject s (from the file itself)

So the usable prior is: "subject s has N_s sequences spread over all 18
gestures, each gesture appearing a small even number of times". We implement it
as a constrained assignment (min-cost transportation) per subject:

    maximise  sum_i log P[i, y_i]      s.t.  each gesture g gets <= cap_g slots

This is exactly solvable by Hungarian assignment with each class replicated
cap_g times and dummy rows absorbing the surplus slots -- so NO label of the
evaluated subject is used. Earlier attempts at this idea failed because they
built the target counts from the true labels; this version never touches them.

Run:  ./.venv/Scripts/python.exe stage3b_structural.py --alpha 1.0
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score

import stage2f_champion as FC
import stage2g_final_ensemble as SG

OUT = FC.OUT
E_OUT = FC.OUT.parent / "stage2e"
EXP_OUT = FC.OUT.parent / "stage3a"
EXP_OUT.mkdir(parents=True, exist_ok=True)
TARGET_GESTURES = FC.TARGET_GESTURES
CHAMPION = 0.886193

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


def assign_subject(C, caps):
    """Min-cost assignment of rows to replicated class slots.

    C    : (n_rows, K) cost matrix (we minimise)
    caps : (K,) integer capacities
    Returns argmin assignment labels (n_rows,).
    Dummy rows (zero cost) are appended so that surplus slots, rather than
    being force-filled, are simply left unused. None of this uses labels.
    """
    n, K = C.shape
    cols = np.repeat(np.arange(K), caps)            # expanded slot -> class
    m = len(cols)
    if m < n:                                        # need at least n slots
        missing = n - m
        extra = np.arange(K)[np.argsort(-caps)[:1]].repeat(missing)
        cols = np.concatenate([cols, extra])
        m = len(cols)
    dummy = max(0, m - n)
    M = np.zeros((n + dummy, m), dtype=np.float64)
    M[:n, :] = C[:, cols]
    # rows n..n+dummy keep cost 0 -> they soak up whatever slots remain free
    r, c = linear_sum_assignment(M)
    lab = np.empty(n, dtype=np.int64)
    for i, j in zip(r, c):
        if i < n:
            lab[i] = cols[j]
    return lab


def run_structural(Prob, y, groups, classes, hf1, folds, alpha, floor_one,
                   abs_cap=None, min_seq=18,
                   logit=True, verbose=True):
    """Apply per-subject constrained assignment to each VALIDATION fold.

    `alpha` scales the per-class cap: cap = ceil(alpha * N_s / K).
    `floor_one` additionally forces every gesture to receive >= 1 slot
    (the "each subject performs all 18 gestures" part of the prior).
    """
    K = len(classes)
    L = np.log(np.clip(Prob, 1e-7, 1.0))
    pred = Prob.argmax(1).copy()
    for f, (tr, va) in enumerate(folds):
        sub_ids = np.unique(groups[va])
        for s in sub_ids:
            idx = np.where((groups == s) & np.isin(np.arange(len(y)),
                                                   va))[0]
            if len(idx) == 0:
                continue
            Csub = -L[np.ix_(idx, np.arange(K))]
            if not logit:
                Csub = -Prob[np.ix_(idx, np.arange(K))]
            Ns = len(idx)
            if abs_cap is not None:
                cap = int(abs_cap)
            else:
                cap = max(1, int(np.ceil(alpha * Ns / K)))
            # guard: a subject with too few sequences cannot possibly contain
            # all 18 gestures -- fall back to unconstrained argmax
            if Ns < min_seq:
                continue
            caps = np.full(K, cap, dtype=np.int64)
            if floor_one:
                caps = np.maximum(caps, 1)
            pred[idx] = assign_subject(Csub, caps)
        if verbose:
            print(f"  fold {f}: H-F1={hf1(y[va], pred[va])[0]:.4f}")
    return pred


def score_row(name, desc, pred, y, classes, hf1, folds, base_row):
    h, b, m, m8 = hf1(y, pred)
    fs = np.array([hf1(y[va], pred[va])[0] for _, va in folds])
    bf = np.array(base_row["per_fold"])
    wins = int((fs > bf + 1e-12).sum())
    return dict(exp=name, desc=desc, h_f1=round(float(h), 4),
                delta=round(float(h) - base_row["h_f1"], 4),
                binary_f1=round(float(b), 4), macro9=round(float(m), 4),
                bfrb8=round(float(m8), 4),
                acc=round(float((pred == y).mean()), 4),
                fold_std=round(float(fs.std()), 4),
                folds_beaten=f"{wins}/5",
                vs_champion=round(float(h) - CHAMPION, 4), verdict="")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", type=str, default="")
    ap.add_argument("--caps", type=str, default="8", help="absolute per-class cap; overrides --alphas")
    ap.add_argument("--min-seq", type=int, default=18)
    ap.add_argument("--prob-cost", action="store_true")
    ap.add_argument("--floor", action="store_true", default=True)
    ap.add_argument("--no-floor", dest="floor", action="store_false")
    a = ap.parse_args()

    P, classes, y, groups = load()
    K = len(classes)
    hf1 = SG.make_fast_hf1(classes)
    strat = np.array([1 if classes[i] in TARGET_GESTURES else 0 for i in y])
    from sklearn.model_selection import StratifiedGroupKFold
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(sgkf.split(np.arange(len(y)), strat, groups=groups))

    Prob = blend(P, BASE_W)
    base_pred = Prob.argmax(1)
    h0, b0, m0, m80 = hf1(y, base_pred)
    base_row = dict(h_f1=float(h0),
                    per_fold=[float(hf1(y[va], base_pred[va])[0])
                              for _, va in folds])
    print(f"[BASE] H-F1={h0:.4f} bin={b0:.4f} macro9={m0:.4f} bfrb8={m80:.4f}")
    print(f"       folds={[round(v,4) for v in base_row['per_fold']]}")

    # sanity: how many subject rows per validation fold
    rows = []
    variants = []
    if a.caps:
        for cs in a.caps.split(","):
            variants.append((0.0, int(cs), a.floor, not a.prob_cost))
    else:
        for alpha_s in a.alphas.split(","):
            variants.append((float(alpha_s), None, a.floor, not a.prob_cost))
    for alpha, abs_cap, floor_one, use_logit in variants:
        tag = f"cap={abs_cap}" if abs_cap is not None else f"a{alpha}"
        name = f"S_{tag}" + ("f" if floor_one else "")
        print(f"\n--- {name}: {'abs cap '+str(abs_cap) if abs_cap else 'cap=ceil('+str(alpha)+'*N/18)'}"
              f"{' , floor>=1' if floor_one else ''}"
              f"{' , logit' if use_logit else ' , prob'} ---")
        pred = run_structural(Prob, y, groups, classes, hf1, folds, alpha,
                              floor_one, abs_cap=abs_cap, min_seq=a.min_seq,
                              logit=use_logit)
        r = score_row(name, f"per-subject balanced assignment ({tag}, "
                            f"floor={'yes' if floor_one else 'no'}, "
                            f"cost={'logit' if use_logit else 'prob'})",
                      pred, y, classes, hf1, folds, base_row)
        print(f"  => H-F1={r['h_f1']} delta={r['delta']:+.4f} "
              f"macro9={r['macro9']} bfrb8={r['bfrb8']} "
              f"beats base on {r['folds_beaten']}")
        rows.append(r)

    csv_path = EXP_OUT / "experiments.csv"
    header = ["exp", "desc", "h_f1", "delta", "binary_f1", "macro9", "bfrb8",
              "acc", "fold_std", "folds_beaten", "vs_champion", "verdict"]
    exists = csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        if not exists:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in header})
    print(f"\n[written] {csv_path}")


if __name__ == "__main__":
    sys.exit(main())
