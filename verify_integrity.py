# -*- coding: utf-8 -*-
"""Independent integrity audit of the Quota-OT paper claims.

Deliberately does NOT import any project module. Everything is recomputed from
the raw OOF probability matrices / labels / raw training cache.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score, accuracy_score

ROOT = Path("E:/cmi-detect")
S2C = ROOT / "outputs/stage2c"
S2E = ROOT / "outputs/stage2e"
S2G = ROOT / "outputs/stage2g"
S3A = ROOT / "outputs/stage3a"

TARGET_GESTURES = [
    "Above ear - pull hair", "Cheek - pinch skin", "Eyebrow - pull hair",
    "Eyelash - pull hair", "Forehead - pull hairline", "Forehead - scratch",
    "Neck - pinch skin", "Neck - scratch",
]
BAD = ["SUBJ_045235", "SUBJ_019262"]

# ---- my own H-F1 (sklearn based, independent of project code) -------------
def hf1_sklearn(yt, yp, classes):
    yb_t = np.array([1 if classes[i] in TARGET_GESTURES else 0 for i in yt])
    yb_p = np.array([1 if classes[i] in TARGET_GESTURES else 0 for i in yp])
    f_bin = f1_score(yb_t, yb_p, average="binary", pos_label=1, zero_division=0)

    # collapse the 10 non-target classes into one
    def collapse(arr):
        out = []
        for i in arr:
            c = classes[i]
            out.append(c if c in TARGET_GESTURES else "non_target")
        return np.array(out)
    f_macro9 = f1_score(collapse(yt), collapse(yp), average="macro",
                        labels=sorted(set(list(TARGET_GESTURES) + ["non_target"])),
                        zero_division=0)
    return 0.5 * f_bin + 0.5 * f_macro9, f_bin, f_macro9


def scale_quota(base, N):
    s = float(base.sum())
    exact = base * N / s
    q = np.floor(exact).astype(np.int64)
    rem = N - int(q.sum())
    if rem > 0:
        order = np.argsort(-(exact - q))
        for i in order[:rem]:
            q[i] += 1
    return q


def decode_quota(Prob, groups, folds, base_q):
    K = Prob.shape[1]
    L = np.log(np.clip(Prob, 1e-7, 1.0))
    pred = Prob.argmax(1).copy()
    for _, va in folds:
        for s in np.unique(groups[va]):
            idx = np.intersect1d(np.where(groups == s)[0], va)
            N = len(idx)
            q = scale_quota(base_q, N)
            if int(q.sum()) != N:
                q[0] += N - int(q.sum())
            cols = np.repeat(np.arange(K), q)
            if len(cols) != N:
                continue
            C = -L[np.ix_(idx, np.arange(K))]
            M = C[:, cols]
            r, c = linear_sum_assignment(M)
            lab = np.empty(N, dtype=np.int64)
            lab[r] = cols[c]
            pred[idx] = lab
    return pred


def main():
    out = {}
    classes = json.load(open(S2C / "tf42_classes.json"))
    y = np.load(S2C / "tf42_y.npy")
    groups = np.load(S2C / "tf42_groups.npy", allow_pickle=True).astype(str)
    print(f"rows={len(y)} subjects={len(set(groups))} K={len(classes)}")

    # ---------- 1. quota structure measured directly from raw cache -------
    df = pd.read_parquet(ROOT / "outputs/stage1/train_cache.parquet")
    df = df[~df["subject"].astype(str).isin(BAD)]
    seq = (df.groupby("sequence_id", observed=True)
           .agg(subject=("subject", "first"), gesture=("gesture", "first"))
           .reset_index())
    cnt = (seq.groupby(["subject", "gesture"], observed=True).size()
           .rename("cnt").reset_index())
    mean_cnt = cnt.groupby("gesture", observed=True)["cnt"].mean()
    quota = {}
    for c in classes:
        v = float(mean_cnt.get(c, np.nan))
        quota[c] = 8 if v > 7 else (6 if v > 3 else 2)
    print("\n=== per-gesture mean count per subject (raw cache) ===")
    for c in classes:
        print(f"  {c:45s} mean={mean_cnt.get(c, float('nan')):.4f} -> q={quota[c]}")
    qsum = sum(quota.values())
    print(f"  quota sums to {qsum}")

    n_seq = df.groupby("subject", observed=True)["sequence_id"].nunique()
    print(f"  sequences/subject: min={n_seq.min()} median={int(n_seq.median())} "
          f"max={n_seq.max()}  n_subjects={len(n_seq)}")
    print(f"  subjects with Ns==102: {(n_seq == 102).sum()}")

    # exact fidelity: every subject's true counts vs the scaled quota
    true_ct = cnt
    qvec = np.array([quota[c] for c in classes])
    l1s, exact, n_full, full_exact = [], 0, 0, 0
    for s, grp in true_ct.groupby("subject", observed=True):
        N = int(grp["cnt"].sum())
        tv = np.zeros(len(classes), dtype=np.int64)
        for _, r in grp.iterrows():
            tv[classes.index(r["gesture"])] = int(r["cnt"])
        q = scale_quota(qvec, N)
        l1 = float(np.abs(tv - q).sum())
        l1s.append(l1)
        exact += int(l1 == 0)
        if N == 102:
            n_full += 1
            full_exact += int(l1 == 0)
    print(f"  exact match {exact}/{len(l1s)}  mean L1={np.mean(l1s):.4f} "
          f"max L1={max(l1s)}   Ns==102 exact {full_exact}/{n_full}")
    out["quota_sum"] = qsum
    out["exact_match"] = exact
    out["n_subjects"] = len(l1s)
    out["mean_l1"] = round(float(np.mean(l1s)), 4)
    out["full102_exact"] = f"{full_exact}/{n_full}"

    # ---------- 2. rebuild the ensemble from reported weights -------------
    src = {
        "cnn_hier": S2C / "cnn_hier_oof_full.npy",
        "m42": S2C / "m42_oof_full.npy",
        "m43": S2C / "m43_oof_full.npy",
        "m44": S2C / "m44_oof_full.npy",
        "tf42": S2C / "tf42_oof_full.npy",
        "gbt_s": S2E / "gbt_slevel_oof.npy",
    }
    W = {"cnn_hier": 0.55, "m43": 0.20, "gbt_s": 0.15,
         "m44": 0.10, "tf42": 0.10, "m42": 0.05}
    print(f"\n=== reported weights sum = {sum(W.values()):.4f} (normalised below) ===")
    tot = sum(W.values())
    P = np.zeros((len(y), len(classes)))
    for k, f in src.items():
        P += (W[k] / tot) * np.load(f)

    strat = np.array([1 if classes[i] in TARGET_GESTURES else 0 for i in y])
    from sklearn.model_selection import StratifiedGroupKFold
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(sgkf.split(np.arange(len(y)), strat, groups=groups))

    for tag, pred in [
        ("argmax (reported weights)", P.argmax(1)),
        ("Quota-OT (reported weights)", decode_quota(P, groups, folds,
                                                     np.array([quota[c] for c in classes]))),
    ]:
        h, b, m9 = hf1_sklearn(y, pred, classes)
        acc = accuracy_score(y, pred)
        fh = [hf1_sklearn(y[va], pred[va], classes)[0] for _, va in folds]
        print(f"  {tag:32s} H-F1={h:.6f} bin={b:.4f} macro9={m9:.4f} acc={acc:.4f}")
        print(f"     per-fold {[round(v,4) for v in fh]} mean={np.mean(fh):.4f}")
        out[tag] = dict(h_f1=round(float(h), 6), binary=round(float(b), 4),
                        macro9=round(float(m9), 4), acc=round(float(acc), 4),
                        per_fold=[round(float(v), 4) for v in fh])

    # ---------- 3. reproduce the stage2g frozen baseline (0.8746) ---------
    Mbest = np.load(S2G / "ensemble_best_oof.npy")
    h, b, m9 = hf1_sklearn(y, Mbest.argmax(1), classes)
    print(f"\n  stage2g frozen-blend argmax      H-F1={h:.6f} bin={b:.4f} macro9={m9:.4f}")
    out["stage2g_frozen_argmax"] = round(float(h), 6)

    # ---------- 4. oracle: use each subject's TRUE counts -----------------
    qvec = np.array([quota[c] for c in classes])
    pred_o = decode_quota(P, groups, folds, qvec)  # placeholder, replaced below
    K = len(classes)
    L = np.log(np.clip(P, 1e-7, 1.0))
    pred_o = P.argmax(1).copy()
    tv_map = {}
    for s, grp in true_ct.groupby("subject", observed=True):
        tv = np.zeros(K, dtype=np.int64)
        for _, r in grp.iterrows():
            tv[classes.index(r["gesture"])] = int(r["cnt"])
        tv_map[s] = tv
    for _, va in folds:
        for s in np.unique(groups[va]):
            idx = np.intersect1d(np.where(groups == s)[0], va)
            q = tv_map[s]
            cols = np.repeat(np.arange(K), q)
            if len(cols) != len(idx):
                continue
            r, c = linear_sum_assignment(-L[np.ix_(idx, np.arange(K))][:, cols])
            lab = np.empty(len(idx), dtype=np.int64)
            lab[r] = cols[c]
            pred_o[idx] = lab
    h, b, m9 = hf1_sklearn(y, pred_o, classes)
    print(f"  ORACLE (true per-subject counts)  H-F1={h:.6f} macro9={m9:.4f}")
    out["oracle"] = round(float(h), 6)

    # ---------- 5. saved artefacts vs recomputation -----------------------
    pred_saved = np.load(S3A / "stage3g_final_pred.npy")
    h_saved, _, _ = hf1_sklearn(y, pred_saved, classes)
    print(f"\n  saved stage3g_final_pred.npy     H-F1={h_saved:.6f}")
    out["saved_pred_hf1"] = round(float(h_saved), 6)

    print("\n" + json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
