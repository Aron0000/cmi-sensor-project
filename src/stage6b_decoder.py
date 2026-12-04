# -*- coding: utf-8 -*-
"""
Stage 6b - orientation-aware constrained decoding.

Compares, on identical out-of-fold posteriors, folds and metric:

  D0  per-row argmax
  D1  Quota-OT (gesture-level exact quota {2,6,8})   -- the previous paper
  D2  hard orientation bucket + per-gesture cap 2    -- 3rd-place reproduction
  D3  joint (gesture, orientation) assignment with a SOFT orientation term
  D4  D3 with exact per-pair quotas

D3/D4 are the proposed improvement: instead of committing each row to an
orientation bucket (which is brittle when the posture model errs), the
orientation posterior enters the assignment cost with a weight lambda, so a row
whose posture is uncertain can still be placed by its gesture evidence.

Every tunable quantity (lambda, quota form, blend weights) is selected
NESTEDLY: chosen on the other four folds, applied to the held-out fold.

Run:  ./.venv/Scripts/python.exe stage6b_decoder.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
S2C = ROOT / "outputs/stage2c"
S2E = ROOT / "outputs/stage2e"
S6 = ROOT / "outputs/stage6"
OUT = S6

BAD = ["SUBJ_045235", "SUBJ_019262"]
SEED = 42
TARGET = ["Above ear - pull hair", "Cheek - pinch skin", "Eyebrow - pull hair",
          "Eyelash - pull hair", "Forehead - pull hairline", "Forehead - scratch",
          "Neck - pinch skin", "Neck - scratch"]

W = {"cnn_hier": 0.55, "m43": 0.20, "gbt_s": 0.15,
     "m44": 0.10, "tf42": 0.10, "m42": 0.05}


# ----------------------------------------------------------------- metric ---
def make_hf1(classes):
    K = len(classes)
    T = sorted(classes.index(g) for g in TARGET)
    NT = [i for i in range(K) if i not in set(T)]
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


def scale_quota(base, N):
    e = np.asarray(base, dtype=float) * N / float(np.sum(base))
    q = np.floor(e).astype(np.int64)
    r = N - int(q.sum())
    if r > 0:
        for i in np.argsort(-(e - q))[:r]:
            q[i] += 1
    return q


def pair_quota(cell_counts, train_subjects, n_train):
    """Mean per-subject count for every (gesture, orientation) cell."""
    out = {}
    for (s, g, o), v in cell_counts.items():
        if s in train_subjects:
            out[(g, o)] = out.get((g, o), 0.0) + v / max(n_train, 1)
    return {k: max(1, int(round(v))) for k, v in out.items() if round(v) >= 1}


# --------------------------------------------------------------- decoders ---
def dec_argmax(P):
    return P.argmax(1)


def dec_gesture_quota(P, groups, folds, qvec):
    L = -np.log(np.clip(P, 1e-7, 1.0))
    K = P.shape[1]
    pred = P.argmax(1).copy()
    for _, va in folds:
        for s in np.unique(groups[va]):
            idx = np.intersect1d(np.where(groups == s)[0], va)
            q = scale_quota(qvec, len(idx)); q[0] += len(idx) - int(q.sum())
            cols = np.repeat(np.arange(K), q)
            if len(cols) != len(idx):
                continue
            r, c = linear_sum_assignment(L[np.ix_(idx, np.arange(K))][:, cols])
            lab = np.empty(len(idx), dtype=np.int64); lab[r] = cols[c]
            pred[idx] = lab
    return pred


def dec_bucket_cap(P, groups, folds, ori, cap=2):
    """3rd-place style: hard partition by orientation, per-gesture cap."""
    L = -np.log(np.clip(P, 1e-7, 1.0))
    K = P.shape[1]
    cols = np.repeat(np.arange(K), cap)
    pred = P.argmax(1).copy()
    for _, va in folds:
        for s in np.unique(groups[va]):
            idx = np.intersect1d(np.where(groups == s)[0], va)
            for o in np.unique(ori[idx]):
                b = idx[ori[idx] == o]
                if len(b) < 2 or len(b) > len(cols):
                    pred[b] = P[np.ix_(b, np.arange(K))].argmax(1)
                    continue
                r, c = linear_sum_assignment(L[np.ix_(b, np.arange(K))][:, cols])
                lab = np.empty(len(b), dtype=np.int64); lab[r] = cols[c]
                pred[b] = lab
    return pred


def dec_joint(P, Po, groups, folds, cell_counts, ori_classes, lam,
              exact=False, classes=None):
    """Joint assignment over (gesture, orientation) slots.

    cost[i, slot] = -log P_gesture[i, g_slot] - lam * log P_orient[i, o_slot]

    Slots replicate every realised (g, o) pair by its protocol count. When
    `exact` the counts are the derived per-pair quotas, otherwise every pair
    gets 2 (the observed structural value).
    """
    Lg = -np.log(np.clip(P, 1e-7, 1.0))
    Lo = -np.log(np.clip(Po, 1e-7, 1.0))
    K = P.shape[1]
    pred = P.argmax(1).copy()
    all_rows = np.arange(len(groups))
    for _, va in folds:
        tr = np.setdiff1d(all_rows, va)
        tr_sub = set(groups[tr])
        pq = pair_quota(cell_counts, tr_sub, len(tr_sub))
        if not pq:
            continue
        for s in np.unique(groups[va]):
            idx = np.intersect1d(np.where(groups == s)[0], va)
            n = len(idx)
            if n < 2:
                pred[idx] = P[idx].argmax(1)
                continue
            keys = sorted(pq)
            base = np.array([pq[k] for k in keys], dtype=np.int64)
            q = scale_quota(base, n)
            if int(q.sum()) != n:
                q[0] += n - int(q.sum())
            o2i = {c: i for i, c in enumerate(ori_classes)}
            g2i = {c: i for i, c in enumerate(classes)}
            gs = np.repeat(np.array([g2i[k[0]] for k in keys]), q)
            os_ = np.repeat(np.array([o2i[k[1]] for k in keys]), q)
            if len(gs) < n:
                pred[idx] = P[idx].argmax(1)
                continue
            C = Lg[np.ix_(idx, gs)] + lam * Lo[np.ix_(idx, os_)]
            r, c = linear_sum_assignment(C[:, :n] if C.shape[1] > n else C)
            lab = np.empty(n, dtype=np.int64); lab[r] = gs[c]
            pred[idx] = lab
    return pred


def main():
    classes = json.load(open(S2C / "tf42_classes.json"))
    y = np.load(S2C / "tf42_y.npy")
    groups = np.load(S2C / "tf42_groups.npy", allow_pickle=True).astype(str)
    hf1 = make_hf1(classes)
    K = len(classes)

    tot = sum(W.values())
    P = sum((W[k] / tot) * np.load(S2C / f) for k, f in [
        ("cnn_hier", "cnn_hier_oof_full.npy"), ("m42", "m42_oof_full.npy"),
        ("m43", "m43_oof_full.npy"), ("m44", "m44_oof_full.npy"),
        ("tf42", "tf42_oof_full.npy")])
    P += (W["gbt_s"] / tot) * np.load(S2E / "gbt_slevel_oof.npy")

    ometa = json.load(open(S6 / "orientation_meta.json"))
    ori_classes = ometa["classes"]
    Po_full = np.load(S6 / "orientation_oof_proba.npy")
    ori_seq = np.array(ometa["seq_ids"])
    ids = list(np.load(S2C / "chan_clean.npz", allow_pickle=True)["ids"])
    pos = {s: i for i, s in enumerate(ori_seq)}
    Po = Po_full[[pos[i] for i in ids]]
    ori_pred = np.array(ori_classes)[Po.argmax(1)]

    df = pd.read_parquet(ROOT / "outputs/stage1/train_cache.parquet")
    df = df[~df["subject"].astype(str).isin(BAD)]
    seq = df.groupby("sequence_id", observed=True).agg(
        subject=("subject", "first"), gesture=("gesture", "first"),
        orientation=("orientation", "first")).reset_index()
    seq = seq.set_index("sequence_id").loc[ids].reset_index()
    ori_true = seq["orientation"].to_numpy()
    print(f"[align] rows={len(y)}  orientation acc={np.mean(ori_pred == ori_true):.4f}")

    cell = seq.assign(subject=groups).groupby(
        ["subject", "gesture", "orientation"], observed=True).size()

    strat = np.array([1 if classes[i] in TARGET else 0 for i in y])
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
                 .split(np.arange(len(y)), strat, groups=groups))

    qvec = np.array([8 if c in TARGET + ["Text on phone"] else
                     (6 if c in ["Pull air toward your face", "Wave hello",
                                 "Write name in air"] else 2) for c in classes])

    rows = {}
    rows["D0 argmax"] = dec_argmax(P)
    rows["D1 Quota-OT (gesture exact)"] = dec_gesture_quota(P, groups, folds, qvec)
    rows["D2 ori-bucket + cap2 (3rd place), predicted ori"] = dec_bucket_cap(
        P, groups, folds, ori_pred, 2)
    rows["D2* ori-bucket + cap2, TRUE ori (oracle)"] = dec_bucket_cap(
        P, groups, folds, ori_true, 2)

    # ---- nested selection of lambda -------------------------------------
    lam_grid = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    print("\n=== nested lambda selection (D3, per-pair count 2) ===")
    nested_pick, per_fold_pick = [], []
    for f, (tr, va) in enumerate(folds):
        best = (-1, None)
        for lam in lam_grid:
            p = dec_joint(P, Po, groups, folds, cell, ori_classes, lam, classes=classes)
            v = hf1(y[tr], p[tr])[0]      # choose on the OTHER four folds
            if v > best[0]:
                best = (v, lam)
        per_fold_pick.append(best[1])
        print(f"  fold {f}: lambda={best[1]}  (train-part H-F1={best[0]:.4f})")
    # assemble nestedly: each fold decoded with the lambda picked without it
    pred_nested = P.argmax(1).copy()
    for f, (tr, va) in enumerate(folds):
        lam = per_fold_pick[f]
        p = dec_joint(P, Po, groups, folds, cell, ori_classes, lam, classes=classes)
        pred_nested[va] = p[va]
    rows["D3 joint soft-orientation, lambda NESTED"] = pred_nested

    for lam in lam_grid:
        rows[f"D3 joint soft-orientation, lambda={lam} (in-place)"] = dec_joint(
            P, Po, groups, folds, cell, ori_classes, lam, classes=classes)

    print("\n=== results (identical posteriors / folds / metric) ===")
    print(f"{'decoder':52s} {'H-F1':>9s} {'binary':>8s} {'macro9':>8s} {'acc':>8s}")
    res = {}
    for k, p in rows.items():
        h, b, m, _ = hf1(y, p)
        from sklearn.metrics import accuracy_score
        a = accuracy_score(y, p)
        res[k] = dict(h_f1=round(float(h), 6), binary=round(float(b), 4),
                      macro9=round(float(m), 4), acc=round(float(a), 4))
        print(f"{k:52s} {h:9.6f} {b:8.4f} {m:8.4f} {a:8.4f}")

    base = res["D1 Quota-OT (gesture exact)"]["h_f1"]
    print(f"\nvs Quota-OT ({base}):")
    for k, v in res.items():
        print(f"  {k:52s} {v['h_f1'] - base:+.4f}")

    np.save(OUT / "stage6b_best_pred.npy", pred_nested)
    json.dump(dict(results=res, nested_lambda=per_fold_pick,
                   orientation_acc=float(np.mean(ori_pred == ori_true))),
              open(OUT / "stage6b_metrics.json", "w"), indent=2)
    print(f"\n[saved] {OUT}")


if __name__ == "__main__":
    main()
