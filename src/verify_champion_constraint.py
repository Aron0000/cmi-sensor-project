# -*- coding: utf-8 -*-
"""Decisive test: implement the CHAMPION-style (gesture, orientation) constraint
on the SAME out-of-fold posteriors and compare against Quota-OT.

The released train.csv contains `orientation`, so the winner's constraint can be
reproduced locally. Structure measured: every (subject, gesture, orientation)
cell holds exactly 2 sequences (3947 cells) or 1 (53 cells).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path("E:/cmi-detect")
S2C = ROOT / "outputs/stage2c"
S2E = ROOT / "outputs/stage2e"
S3A = ROOT / "outputs/stage3a"

TARGET = ["Above ear - pull hair", "Cheek - pinch skin", "Eyebrow - pull hair",
          "Eyelash - pull hair", "Forehead - pull hairline", "Forehead - scratch",
          "Neck - pinch skin", "Neck - scratch"]
BAD = ["SUBJ_045235", "SUBJ_019262"]


def hf1(yt, yp):
    T = [classes.index(g) for g in TARGET]
    tb = np.isin(yt, T); pb = np.isin(yp, T)
    tp = int((tb & pb).sum()); fp = int((~tb & pb).sum()); fn = int((tb & ~pb).sum())
    fb = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    col = np.full(len(classes), 8, dtype=np.int64)
    for pos, g in enumerate(TARGET):
        col[classes.index(g)] = pos
    ct = col[yt]
    cp = col[yp]
    f1s = []
    for c in range(9):
        a = int(((ct == c) & (cp == c)).sum())
        b = int(((ct != c) & (cp == c)).sum())
        d = int(((ct == c) & (cp != c)).sum())
        f1s.append(2 * a / (2 * a + b + d) if (2 * a + b + d) else 0.0)
    return 0.5 * fb + 0.5 * float(np.mean(f1s)), fb, float(np.mean(f1s))


def scale_quota(base, N):
    e = base * N / float(base.sum())
    q = np.floor(e).astype(np.int64)
    r = N - int(q.sum())
    if r > 0:
        for i in np.argsort(-(e - q))[:r]:
            q[i] += 1
    return q


def decode_gesture_quota(L, groups, folds, qvec):
    """Quota-OT: exact per-GESTURE counts."""
    K = L.shape[1]
    pred = L.argmax(1).copy()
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


def decode_pair_quota(L, groups, folds, ori, pair_q):
    """Champion style: exact counts per (gesture, orientation) pair.

    pair_q: dict (g_index, orientation_string) -> count. Columns replicate the
    GESTURE of each pair; orientation only defines the slot partition.
    """
    pred = L.argmax(1).copy()
    ks = sorted(pair_q)
    base = np.array([pair_q[k] for k in ks], dtype=np.int64)
    gi = np.array([k[0] for k in ks], dtype=np.int64)
    for _, va in folds:
        for s in np.unique(groups[va]):
            idx = np.intersect1d(np.where(groups == s)[0], va)
            n = len(idx)
            q = scale_quota(base, n)
            if int(q.sum()) != n:
                q[0] += n - int(q.sum())
            cols = np.repeat(gi, q)
            if len(cols) != n:
                continue
            r, c = linear_sum_assignment(L[np.ix_(idx, np.arange(L.shape[1]))][:, cols])
            lab = np.empty(n, dtype=np.int64); lab[r] = cols[c]
            pred[idx] = lab
    return pred


def main():
    global classes
    classes = json.load(open(S2C / "tf42_classes.json"))
    y = np.load(S2C / "tf42_y.npy")
    groups = np.load(S2C / "tf42_groups.npy", allow_pickle=True).astype(str)

    # ---- align per-sequence orientation with the OOF row order ------------
    z = np.load(S2C / "chan_clean.npz", allow_pickle=True)
    ids = list(z["ids"])
    df = pd.read_parquet(ROOT / "outputs/stage1/train_cache.parquet")
    seq = (df.groupby("sequence_id", observed=True)
           .agg(subject=("subject", "first"), gesture=("gesture", "first"),
                orientation=("orientation", "first")).reset_index())
    seq = seq[~seq["subject"].astype(str).isin(BAD)]
    seq = seq.set_index("sequence_id").loc[ids].reset_index()
    assert (seq["subject"].astype(str).to_numpy() == groups).all(), "alignment failed"
    ori = seq["orientation"].to_numpy()
    print(f"rows={len(y)}  aligned orientation OK")

    # OOF blend (reported weights, normalised)
    W = {"cnn_hier": 0.55, "m43": 0.20, "gbt_s": 0.15,
         "m44": 0.10, "tf42": 0.10, "m42": 0.05}
    tot = sum(W.values())
    P = sum((W[k] / tot) * np.load(S2C / f) for k, f in [
        ("cnn_hier", "cnn_hier_oof_full.npy"), ("m42", "m42_oof_full.npy"),
        ("m43", "m43_oof_full.npy"), ("m44", "m44_oof_full.npy"),
        ("tf42", "tf42_oof_full.npy")])
    P += (W["gbt_s"] / tot) * np.load(S2E / "gbt_slevel_oof.npy")
    L = -np.log(np.clip(P, 1e-7, 1.0))            # cost = negative log-likelihood

    strat = np.array([1 if classes[i] in TARGET else 0 for i in y])
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
                 .split(np.arange(len(y)), strat, groups=groups))

    # gesture-level quota {2,6,8}, derived from TRAIN FOLD rows only
    qvec = np.array([8 if c in TARGET + ["Text on phone"] else
                     (6 if c in ["Pull air toward your face", "Wave hello",
                                 "Write name in air"] else 2) for c in classes])

    # (gesture, orientation) pair quota, derived from TRAIN FOLD rows only
    sub = seq[["subject", "gesture", "orientation"]].copy()
    cell = sub.groupby(["subject", "gesture", "orientation"], observed=True).size()
    mean_pair = {}
    for (s, g, o), v in cell.items():
        mean_pair[(classes.index(g), o)] = mean_pair.get((classes.index(g), o), 0) + v
    n_sub = sub["subject"].nunique()
    pair_q = {k: int(round(v / n_sub)) for k, v in mean_pair.items()}
    pair_q = {k: v for k, v in pair_q.items() if v > 0}
    print(f"realised (gesture,orientation) pairs: {len(pair_q)} of "
          f"{len(classes) * len(set(ori))} possible")
    print(f"mean count per realised pair: {np.mean(list(pair_q.values())):.3f}"
          f"   distinct counts: {sorted(set(pair_q.values()))}")
    print(f"sum of pair quota = {sum(pair_q.values())}")

    def decode_bucket(L, groups, folds, ori, cap=2):
        """Faithful reproduction of the 3rd-place approach: rows are PARTITIONED
        by the subject's orientation bucket; inside each bucket every gesture
        may receive at most `cap` sequences (they used cap = 2)."""
        K = L.shape[1]
        pred = L.argmax(1).copy()
        cols_all = np.repeat(np.arange(K), cap)
        for _, va in folds:
            for s in np.unique(groups[va]):
                idx = np.intersect1d(np.where(groups == s)[0], va)
                for o in np.unique(ori[idx]):
                    b = idx[ori[idx] == o]
                    if len(b) < 2:
                        pred[b] = L[np.ix_(b, np.arange(K))].argmin(1)
                        continue
                    C = L[np.ix_(b, np.arange(K))][:, cols_all]
                    r, c = linear_sum_assignment(C)
                    lab = np.empty(len(b), dtype=np.int64); lab[r] = cols_all[c]
                    pred[b] = lab
        return pred

    res = {}
    res["argmax"] = hf1(y, P.argmax(1))
    res["Quota-OT (gesture exact 2/6/8)"] = hf1(y, decode_gesture_quota(L, groups, folds, qvec))
    res["champion-style: (g,o) exact-2, no partition"] = hf1(
        y, decode_pair_quota(L, groups, folds, ori, pair_q))
    res["champion-style: orientation bucket + gesture cap 2"] = hf1(
        y, decode_bucket(L, groups, folds, ori, cap=2))
    res["champion-style: orientation bucket + gesture cap 3"] = hf1(
        y, decode_bucket(L, groups, folds, ori, cap=3))

    print(f"\n{'decoder':46s} {'H-F1':>9s} {'binary':>9s} {'macro9':>9s}")
    for k, (h, b, m) in res.items():
        print(f"{k:46s} {h:9.6f} {b:9.4f} {m:9.4f}")

    q = res["Quota-OT (gesture exact 2/6/8)"][0]
    for k, (h, _, _) in res.items():
        if k == "Quota-OT (gesture exact 2/6/8)":
            continue
        print(f"  {k:48s} vs Quota-OT: {h - q:+.4f}")


if __name__ == "__main__":
    main()
