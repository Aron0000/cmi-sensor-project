# -*- coding: utf-8 -*-
"""
Stage 6c - statistics, ablations and robustness for the orientation-aware
decoder (stage6b D3).

Fixes the defects found in the earlier audit:
  * subject-level bootstrap is now PAIRED (same resample for both decoders);
  * multiple grouped-CV seeds give a notion of split-to-split variance;
  * every reported number is either nested or explicitly labelled in-place.

Run:  ./.venv/Scripts/python.exe stage6c_stats.py
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

import stage6b_decoder as SB

ROOT = Path("E:/cmi-detect")
S2C = ROOT / "outputs/stage2c"
S2E = ROOT / "outputs/stage2e"
S6 = ROOT / "outputs/stage6"
TARGET = SB.TARGET
W = SB.W


def load():
    classes = json.load(open(S2C / "tf42_classes.json"))
    y = np.load(S2C / "tf42_y.npy")
    groups = np.load(S2C / "tf42_groups.npy", allow_pickle=True).astype(str)
    tot = sum(W.values())
    P = sum((W[k] / tot) * np.load(S2C / f) for k, f in [
        ("cnn_hier", "cnn_hier_oof_full.npy"), ("m42", "m42_oof_full.npy"),
        ("m43", "m43_oof_full.npy"), ("m44", "m44_oof_full.npy"),
        ("tf42", "tf42_oof_full.npy")])
    P += (W["gbt_s"] / tot) * np.load(S2E / "gbt_slevel_oof.npy")
    ometa = json.load(open(S6 / "orientation_meta.json"))
    Po_full = np.load(S6 / "orientation_oof_proba.npy")
    ids = list(np.load(S2C / "chan_clean.npz", allow_pickle=True)["ids"])
    pos = {s: i for i, s in enumerate(ometa["seq_ids"])}
    Po = Po_full[[pos[i] for i in ids]]
    return classes, y, groups, P, Po, ometa["classes"], ids


def folds_for(y, groups, classes, seed):
    strat = np.array([1 if classes[i] in TARGET else 0 for i in y])
    return list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
                .split(np.arange(len(y)), strat, groups=groups))


def main():
    classes, y, groups, P, Po, ori_classes, ids = load()
    hf1 = SB.make_hf1(classes)
    import pandas as pd
    df = pd.read_parquet(ROOT / "outputs/stage1/train_cache.parquet")
    df = df[~df["subject"].astype(str).isin(SB.BAD)]
    seq = df.groupby("sequence_id", observed=True).agg(
        subject=("subject", "first"), gesture=("gesture", "first"),
        orientation=("orientation", "first")).reset_index()
    seq = seq.set_index("sequence_id").loc[ids].reset_index()
    cell = seq.assign(subject=groups).groupby(
        ["subject", "gesture", "orientation"], observed=True).size()

    folds = folds_for(y, groups, classes, SB.SEED)
    qvec = np.array([8 if c in TARGET + ["Text on phone"] else
                     (6 if c in ["Pull air toward your face", "Wave hello",
                                 "Write name in air"] else 2) for c in classes])

    p_arg = SB.dec_argmax(P)
    p_qot = SB.dec_gesture_quota(P, groups, folds, qvec)
    p_new = np.load(S6 / "stage6b_best_pred.npy")   # nested lambda, seed 42

    names = ["argmax", "Quota-OT", "OriOT-joint(nested)"]
    preds = [p_arg, p_qot, p_new]
    out = {}

    # ---------------- per-fold -------------------------------------------
    print("=== per-fold H-F1 ===")
    per_fold = {}
    for nm, p in zip(names, preds):
        fh = [hf1(y[va], p[va])[0] for _, va in folds]
        per_fold[nm] = [round(float(v), 6) for v in fh]
        print(f"  {nm:22s} {[round(v, 4) for v in fh]}  "
              f"mean={np.mean(fh):.4f} sd={np.std(fh, ddof=1):.4f}")
    out["per_fold"] = per_fold

    # ---------------- paired tests ---------------------------------------
    print("\n=== paired tests vs Quota-OT (5 folds) ===")
    for nm, p in zip(names, preds):
        if nm == "Quota-OT":
            continue
        a = [hf1(y[va], p_qot[va])[0] for _, va in folds]
        b = [hf1(y[va], p[va])[0] for _, va in folds]
        t, pv = stats.ttest_rel(b, a)
        try:
            w = stats.wilcoxon(b, a).pvalue
        except Exception:
            w = float("nan")
        print(f"  {nm:22s} t={t:.4f} p={pv:.3e}  wilcoxon p={w:.4f}  "
              f"folds improved={int(np.sum(np.array(b) > np.array(a)))}/5")
        out[f"paired_{nm}"] = dict(t=float(t), p=float(pv), wilcoxon=float(w),
                                   folds_improved=int(np.sum(np.array(b) > np.array(a))))

    # ---------------- PAIRED subject-level bootstrap ----------------------
    print("\n=== paired subject-level bootstrap (4000 reps) ===")
    subs = np.unique(groups)
    idx = {s: np.where(groups == s)[0] for s in subs}
    rng = np.random.default_rng(0)
    reps = 4000
    V = {nm: np.empty(reps) for nm in names}
    for b in range(reps):
        pick = rng.choice(subs, size=len(subs), replace=True)
        r = np.concatenate([idx[s] for s in pick])
        for nm, p in zip(names, preds):
            V[nm][b] = hf1(y[r], p[r])[0]
    ci = {}
    for nm in names:
        lo, hi = np.percentile(V[nm], [2.5, 97.5])
        ci[nm] = [round(float(lo), 4), round(float(hi), 4)]
        print(f"  {nm:22s} mean={V[nm].mean():.4f}  95% CI [{lo:.4f}, {hi:.4f}]")
    out["bootstrap_ci"] = ci
    for nm in names:
        if nm == "Quota-OT":
            continue
        d = V[nm] - V["Quota-OT"]
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"  delta {nm:22s} mean={d.mean():+.4f}  95% CI "
              f"[{lo:+.4f}, {hi:+.4f}]  P(<=0)={float((d <= 0).mean()):.4f}")
        out[f"delta_{nm}"] = dict(mean=float(d.mean()), ci=[float(lo), float(hi)],
                                  p_le_0=float((d <= 0).mean()))

    # ---------------- split-seed stability -------------------------------
    print("\n=== grouped-CV seed stability (nested lambda per seed) ===")
    lam_grid = [0.5, 1.0]
    seed_res = {}
    for seed in [0, 1, 7, 42, 2024]:
        fl = folds_for(y, groups, classes, seed)
        picks = []
        for tr, va in fl:
            best = (-1, None)
            for lam in lam_grid:
                p = SB.dec_joint(P, Po, groups, fl, cell, ori_classes, lam,
                                 classes=classes)
                v = hf1(y[tr], p[tr])[0]
                if v > best[0]:
                    best = (v, lam)
            picks.append(best[1])
        pred = P.argmax(1).copy()
        for (tr, va), lam in zip(fl, picks):
            pred[va] = SB.dec_joint(P, Po, groups, fl, cell, ori_classes, lam,
                                    classes=classes)[va]
        h = hf1(y, pred)[0]
        seed_res[seed] = dict(h_f1=round(float(h), 6), lambdas=picks)
        print(f"  seed {seed:5d}: H-F1={h:.6f}  lambdas={picks}")
    vals = [v["h_f1"] for v in seed_res.values()]
    print(f"  mean={np.mean(vals):.4f} sd={np.std(vals, ddof=1):.5f} "
          f"range=[{min(vals):.4f}, {max(vals):.4f}]")
    out["seed_stability"] = seed_res
    out["seed_sd"] = float(np.std(vals, ddof=1))

    # ---------------- orientation-accuracy robustness ---------------------
    print("\n=== robustness to posture-model error (injected label noise) ===")
    ori_true = seq["orientation"].to_numpy()
    acc0 = float(np.mean(np.array(ori_classes)[Po.argmax(1)] == ori_true))
    rob = {}
    rng2 = np.random.default_rng(7)
    for err in [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]:
        hs = []
        for _ in range(3 if err > 0 else 1):
            Po_n = Po.copy()
            if err > 0:
                flip = rng2.random(len(Po_n)) < err
                k = int(flip.sum())
                if k:
                    other = rng2.integers(0, Po_n.shape[1], k)
                    Po_n[flip] = np.eye(Po_n.shape[1])[other]
            hs.append(hf1(y, SB.dec_joint(P, Po_n, groups, folds, cell,
                                           ori_classes, 1.0, classes=classes))[0])
        rob[err] = round(float(np.mean(hs)), 6)
        print(f"  injected error {err:.2f} (eff. acc ~{acc0 * (1 - err):.3f}): "
              f"H-F1={np.mean(hs):.4f}")
    out["posture_robustness"] = rob
    out["posture_oof_acc"] = acc0

    # ---------------- cost ----------------------------------------------
    import time
    t0 = time.perf_counter()
    SB.dec_joint(P, Po, groups, folds, cell, ori_classes, 1.0, classes=classes)
    wall = (time.perf_counter() - t0) * 1000
    print(f"\n=== cost ===\n  full decode of 7947 sequences: {wall:.1f} ms "
          f"({wall * 1000 / len(y):.1f} us/sequence)")
    out["decode_ms"] = round(float(wall), 2)
    out["us_per_sequence"] = round(float(wall * 1000 / len(y)), 2)

    # ---------------- final headline metrics ------------------------------
    fin = {}
    for nm, p in zip(names, preds):
        h, b, m, b8 = hf1(y, p)
        fin[nm] = dict(h_f1=round(float(h), 6), binary=round(float(b), 4),
                       macro9=round(float(m), 4), bfrb8=round(float(b8), 4),
                       acc=round(float(accuracy_score(y, p)), 4))
    out["final"] = fin
    print("\n=== headline ===")
    for nm, v in fin.items():
        print(f"  {nm:22s} H-F1={v['h_f1']:.6f} bin={v['binary']:.4f} "
              f"macro9={v['macro9']:.4f} bfrb8={v['bfrb8']:.4f} acc={v['acc']:.4f}")

    json.dump(out, open(S6 / "stage6c_stats.json", "w"), indent=2)
    print(f"\n[saved] {S6/'stage6c_stats.json'}")


if __name__ == "__main__":
    main()
