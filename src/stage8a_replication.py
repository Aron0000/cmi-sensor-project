# -*- coding: utf-8 -*-
"""
Stage 8a - reviewer-response experiments on a SECOND, independently trained
ensemble.

Why this script exists
----------------------
The paper's headline posterior (outputs/stage2c/*_oof_full.npy, argmax H-F1
0.8720) is no longer on disk, so the three baselines an ICLR reviewer asks for
cannot be run on it.  This script runs them on the newest six-member ensemble
(outputs/stage7i, argmax H-F1 0.7982) and reports *within-ensemble* contrasts,
which is what the reviewer's questions actually require:

  R0  argmax
  R1  Quota-OT                        (gesture-level exact quota)
  R2  Quota-OT + posture term         (must equal R1 exactly: the posture term
                                       is slot-independent when slots carry no
                                       posture -> proves the (g,o) structure is
                                       an ENABLING condition, not a freebie)
  R3  Quota-OT + SECOND GESTURE model (is the gain just "a second likelihood
                                       inside the assignment"?)
  R4  OriOT                           (nested lambda)
  R5  OriOT with corrupted slot postures  (rho sweep: robustness of the cell
                                       prior, the analogue of Appendix A5 that
                                       the paper admits is missing)
  R6  OriOT with fully randomised pairs   (harsher variant)

Also reports the empirical mutual information I(gesture; posture), which bounds
how much of the posture term can be a proxy for the gesture label.

Run:  ./.venv/Scripts/python.exe src/stage8a_replication.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import StratifiedGroupKFold

import stage6b_decoder as SB

ROOT = Path("E:/cmi-detect")
S7I = ROOT / "outputs/stage7i"
S7C = ROOT / "outputs/stage7c"
OUT = ROOT / "outputs/stage8"
OUT.mkdir(exist_ok=True, parents=True)

LAMS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]


# --------------------------------------------------------------- decoders ---
def dec_quota_cost(L, groups, folds, qvec):
    """Quota-OT on a generic per-row per-class cost matrix L."""
    K = L.shape[1]
    pred = L.argmin(1).copy()
    for _, va in folds:
        for s in np.unique(groups[va]):
            idx = np.intersect1d(np.where(groups == s)[0], va)
            q = SB.scale_quota(qvec, len(idx))
            q[0] += len(idx) - int(q.sum())
            cols = np.repeat(np.arange(K), q)
            if len(cols) != len(idx) or (q < 0).any():
                continue
            r, c = linear_sum_assignment(L[np.ix_(idx, np.arange(K))][:, cols])
            lab = np.empty(len(idx), dtype=np.int64)
            lab[r] = cols[c]
            pred[idx] = lab
    return pred


def dec_joint_rho(P, Po, groups, folds, cell_counts, ori_classes, lam,
                  classes, rho=0.0, mode="posture", seed=0):
    """dec_joint with a corrupted slot multiset.

    mode="posture": keep every slot's gesture, replace its posture by a random
                    other posture with probability rho.
    mode="pair":    replace the whole (g, o) pair by a uniformly random one.
    """
    Lg = -np.log(np.clip(P, 1e-7, 1.0))
    Lo = -np.log(np.clip(Po, 1e-7, 1.0))
    rng = np.random.default_rng(seed)
    O = len(ori_classes)
    g2i = {c: i for i, c in enumerate(classes)}
    o2i = {c: i for i, c in enumerate(ori_classes)}
    pred = P.argmax(1).copy()
    all_rows = np.arange(len(groups))
    for _, va in folds:
        tr = np.setdiff1d(all_rows, va)
        tr_sub = set(groups[tr])
        pq = SB.pair_quota(cell_counts, tr_sub, len(tr_sub))
        if not pq:
            continue
        keys = sorted(pq)
        base = np.array([pq[k] for k in keys], dtype=np.int64)
        for s in np.unique(groups[va]):
            idx = np.intersect1d(np.where(groups == s)[0], va)
            n = len(idx)
            if n < 2:
                continue
            q = SB.scale_quota(base, n)
            q[0] += n - int(q.sum())
            gs = np.repeat(np.array([g2i[k[0]] for k in keys]), q)
            os_ = np.repeat(np.array([o2i[k[1]] for k in keys]), q)
            if len(gs) < n:
                continue
            gs, os_ = gs[:n].copy(), os_[:n].copy()
            if rho > 0:
                hit = rng.random(n) < rho
                if mode == "posture":
                    os_[hit] = (os_[hit] + rng.integers(1, O, hit.sum())) % O
                else:
                    gs[hit] = rng.integers(0, len(classes), hit.sum())
                    os_[hit] = rng.integers(0, O, hit.sum())
            C = Lg[np.ix_(idx, gs)] + lam * Lo[np.ix_(idx, os_)]
            r, c = linear_sum_assignment(C)
            lab = np.empty(n, dtype=np.int64)
            lab[r] = gs[c]
            pred[idx] = lab
    return pred


def nested(cands, y, folds, hf1):
    """Nested selection over a dict {key: prediction vector}."""
    pred = np.zeros(len(y), dtype=np.int64)
    picks = []
    for tr, va in folds:
        best = (-1.0, None)
        for k, p in cands.items():
            v = hf1(y[tr], p[tr])[0]
            if v > best[0]:
                best = (v, k)
        picks.append(best[1])
        pred[va] = cands[best[1]][va]
    return pred, picks


def mutual_info(a, b):
    """Empirical mutual information in bits."""
    ct = pd.crosstab(a, b).to_numpy(float)
    p = ct / ct.sum()
    pa = p.sum(1, keepdims=True)
    pb = p.sum(0, keepdims=True)
    nz = p > 0
    return float((p[nz] * np.log2(p[nz] / (pa @ pb)[nz])).sum())


# -------------------------------------------------------------------- main ---
def main():
    meta = json.load(open(S7I / "meta.json", encoding="utf-8"))
    classes = meta["classes"]
    y = np.load(S7I / "y.npy")
    groups = np.load(S7I / "groups.npy", allow_pickle=True).astype(str)
    P = np.load(S7I / "P_ens.npy")
    P2 = np.load(S7I / "grunet.npy")
    Po = np.load(S7C / "Po.npy")
    seq = pd.read_csv(S7I / "meta.csv")
    ori = seq["orientation"].to_numpy()
    ometa = json.load(open(ROOT / "outputs/stage6/orientation_meta.json", encoding="utf-8"))
    ori_classes = ometa["classes"]

    hf1 = SB.make_hf1(classes)
    K = len(classes)
    assert (np.array(classes)[y] == seq["gesture"].to_numpy()).all()
    cell = pd.DataFrame({"subject": groups, "gesture": seq["gesture"],
                         "orientation": seq["orientation"]}).groupby(
        ["subject", "gesture", "orientation"], observed=True).size()

    strat = np.array([1 if c in SB.TARGET else 0 for c in classes])[y]
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42)
                 .split(np.arange(len(y)), strat, groups=groups))

    qvec = np.array([8 if c in SB.TARGET + ["Text on phone"] else
                     (6 if c in ["Pull air toward your face", "Wave hello",
                                 "Write name in air"] else 2) for c in classes])

    L1 = -np.log(np.clip(P, 1e-7, 1.0))
    L2 = -np.log(np.clip(P2, 1e-7, 1.0))
    Lo = -np.log(np.clip(Po, 1e-7, 1.0))

    res, extra = {}, {}

    res["R0 argmax"] = P.argmax(1)
    res["R1 Quota-OT"] = dec_quota_cost(L1, groups, folds, qvec)

    # R2: posture as a per-class (slot-independent) term -> must be a no-op
    #     (cost is identical across the q_g slots of gesture g, so the term
    #      cannot change the argmin).  Verified numerically, not asserted.
    res["R2 Quota-OT + posture (slot-independent)"] = dec_quota_cost(
        L1 + 0.75 * Lo.mean(1, keepdims=True), groups, folds, qvec)

    # R3: a second gesture likelihood inside the same assignment.
    #      Three choices of P2, because the answer depends on how correlated
    #      the second model is with the one already being decoded.
    P_alt = np.load(S7C / "P_ens.npy")          # independently trained blend
    mb = np.mean([np.load(S7I / f"mbcnn_{s}.npy") for s in (42, 43, 44, 45)], 0)
    L_alt = -np.log(np.clip(P_alt, 1e-7, 1.0))
    L_mb = -np.log(np.clip(mb, 1e-7, 1.0))
    variants = {
        "R3a Quota-OT + 2nd model (grunet, in-ensemble)":
            (L1, L2),
        "R3b Quota-OT + 2nd model (independent blend)":
            (L1, L_alt),
        "R3c Quota-OT + 2nd model (disjoint: 4xCNN + GRU)":
            (L_mb, L2),
    }
    for name, (La, Lb) in variants.items():
        cand = {lam: dec_quota_cost(La + lam * Lb, groups, folds, qvec) for lam in LAMS}
        p, picks = nested(cand, y, folds, hf1)
        res[name] = p
        extra.setdefault("second_model_lambda_picks", {})[name] = [float(x) for x in picks]
        extra.setdefault("second_model_ref", {})[name] = round(
            float(hf1(y, dec_quota_cost(La, groups, folds, qvec))[0]), 6)

    # R4: OriOT
    cand4 = {lam: SB.dec_joint(P, Po, groups, folds, cell, ori_classes, lam,
                               classes=classes) for lam in LAMS}
    res["R4 OriOT (nested)"], pick4 = nested(cand4, y, folds, hf1)
    extra["oriot_lambda_picks"] = [float(x) for x in pick4]

    # R5: the same slot structure with no posture evidence
    res["R5 OriOT slots, lambda=0"] = cand4[0.0]
    # R6: oracle posture
    o2i = {c: i for i, c in enumerate(ori_classes)}
    tv = np.array([o2i[o] for o in ori])
    Po_true = np.zeros_like(Po)
    Po_true[np.arange(len(y)), tv] = 1.0
    res["R6 OriOT, oracle posture"] = SB.dec_joint(
        P, Po_true, groups, folds, cell, ori_classes, float(np.median(pick4)),
        classes=classes)

    # R5 / R6: corrupted slot multiset
    rho_grid = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
    lam_fix = float(np.median(pick4))
    extra["rho_lambda"] = lam_fix
    for mode in ["posture", "pair"]:
        curve = {}
        for rho in rho_grid:
            p = dec_joint_rho(P, Po, groups, folds, cell, ori_classes, lam_fix,
                              classes, rho=rho, mode=mode, seed=11)
            curve[str(rho)] = round(float(hf1(y, p)[0]), 6)
        extra[f"rho_{mode}"] = curve

    # I(gesture; posture) -- how much the posture could be a gesture proxy
    extra["MI_gesture_posture_bits"] = round(
        mutual_info(seq["gesture"].to_numpy(), ori), 4)
    extra["posture_acc"] = round(float(
        (np.array(ori_classes)[Po.argmax(1)] == ori).mean()), 4)

    rows = {}
    for k, p in res.items():
        h = hf1(y, p)
        rows[k] = dict(h_f1=round(float(h[0]), 6), binary=round(float(h[1]), 4),
                       macro9=round(float(h[2]), 4), bfrb8=round(float(h[3]), 4),
                       acc=round(float((p == y).mean()), 4))

    base = rows["R1 Quota-OT"]["h_f1"]
    print(f"\n{'row':56s} {'H-F1':>8s} {'bin':>7s} {'m9':>7s} {'dQ':>8s}")
    for k, v in rows.items():
        print(f"{k:56s} {v['h_f1']:8.4f} {v['binary']:7.4f} {v['macro9']:7.4f}"
              f" {v['h_f1']-base:+8.4f}")
    for name, picks in extra["second_model_lambda_picks"].items():
        print(f"  {name:56s} lambda picks {picks}  ref {extra['second_model_ref'][name]:.4f}")
    print(f"\nOriOT      lambda picks {extra['oriot_lambda_picks']}")
    print(f"I(gesture;posture) = {extra['MI_gesture_posture_bits']} bits")
    for mode in ["posture", "pair"]:
        print(f"rho[{mode}]: {extra[f'rho_{mode}']}")

    json.dump(dict(posterior="outputs/stage7i/P_ens.npy (six-member, argmax 0.7982)",
                   second_model="outputs/stage7i/grunet.npy",
                   rows=rows, **extra),
              open(OUT / "stage8a_replication.json", "w"), indent=2)
    print(f"\n[saved] {OUT/'stage8a_replication.json'}")


if __name__ == "__main__":
    main()
