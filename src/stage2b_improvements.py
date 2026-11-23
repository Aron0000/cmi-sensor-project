# -*- coding: utf-8 -*-
"""
Stage 2b - Improvements over the Stage-2 LightGBM baseline (path B).

Implements the three low-cost, high-value improvements identified from the
public top-solution write-ups, plus a CLEAN modality ablation:

  (1) Handedness normalisation  - mirror left-handed subjects to right-handed
      convention (flip acc_x, rot_y, rot_z; swap thm 3<->5, tof 3<->5)
  (2) Upside-down device correction - SUBJ_019262 / SUBJ_045235 detected
      empirically (cos(acc_vec, orientation-median) < 0); rotate 180 deg about Z
  (3) Modality dropout during training - randomly zero ToF/THM blocks so the
      model cannot rely on sensors that vanish in the hidden test
  (4) CLEAN modality ablation - retrain with ToF/THM columns *removed* from
      every sequence (not just the naturally-missing ones). This is the honest
      answer to "how much do ToF/THM contribute?" that Stage 3 could not give.
  (5) Constraint-based post-processing - Hungarian assignment exploiting the
      experimental design: each subject has a fixed multiset of
      (gesture, orientation) pairs, each appearing ~2 times.

Validation stays GroupKFold(n_splits=5) grouped by subject, macro F1, so every
number is directly comparable to Stage 2 (LightGBM OOF macro-F1 = 0.6825).

Run:  cd /e/cmi-detect && ./.venv/Scripts/python.exe stage2b_improvements.py
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from lightgbm import LGBMClassifier

S1 = Path("E:/cmi-detect/outputs/stage1")
S2 = Path("E:/cmi-detect/outputs/stage2")
DATA = Path("E:/cmi-detect/cmi-detect-behavior-with-sensor-data")
OUT = Path("E:/cmi-detect/outputs/stage2b")
OUT.mkdir(parents=True, exist_ok=True)

IMU = ["acc_x", "acc_y", "acc_z", "rot_w", "rot_x", "rot_y", "rot_z"]
THM = [f"thm_{i}" for i in range(1, 6)]
TOF = [f"tof_{s}_v{p}" for s in range(1, 6) for p in range(64)]

SEED = 42
N_SPLITS = 5
UPSIDE_DOWN = ["SUBJ_019262", "SUBJ_045235"]   # detected empirically, see investigate_stage2b.py

PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=63,
              subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
              random_state=SEED, n_jobs=-1, verbose=-1)


# ---------------------------------------------------------------- normalisation
def apply_normalisation(df, left_handed):
    """Mirror left-handed subjects to the right-handed convention, and rotate
    the two upside-down subjects 180 deg about Z."""
    df = df.copy()
    n_mirror = 0
    for s in left_handed:
        m = (df["subject"] == s).to_numpy()
        if not m.any():
            continue
        n_mirror += int(m.sum())
        # IMU: flip acc_x, rot_y, rot_z  (1st place writeup)
        df.loc[m, "acc_x"] = -df.loc[m, "acc_x"].to_numpy()
        df.loc[m, "rot_y"] = -df.loc[m, "rot_y"].to_numpy()
        df.loc[m, "rot_z"] = -df.loc[m, "rot_z"].to_numpy()
        # sensors sit on the hand: swap channels 3<->5 (2nd/3rd/6th/10th places)
        for arr in (THM, TOF):
            a = [c for c in arr if c.startswith(("thm_3", "tof_3_"))]
            b = [c for c in arr if c.startswith(("thm_5", "tof_5_"))]
            va = df.loc[m, a].to_numpy()
            vb = df.loc[m, b].to_numpy()
            df.loc[m, a] = vb
            df.loc[m, b] = va
    # upside-down: rotate 180 deg about Z -> (x,y) -> (-x,-y), z unchanged
    n_rot = 0
    for s in UPSIDE_DOWN:
        m = (df["subject"] == s).to_numpy()
        if not m.any():
            continue
        n_rot += int(m.sum())
        for c in ["acc_x", "acc_y", "rot_w", "rot_x", "rot_y"]:
            df.loc[m, c] = -df.loc[m, c].to_numpy()
    print(f"[normalisation] mirrored {n_mirror} left-handed rows, "
          f"rotated {n_rot} upside-down rows")
    return df


# ---------------------------------------------------------------- feature prep
def build_or_load_features(df, tag):
    """Reuse the Stage-2 feature extractor but on the normalised frame."""
    cache = OUT / f"features_{tag}.parquet"
    if cache.exists():
        f = pd.read_parquet(cache)
        print(f"[features] loaded {tag}: {f.shape}")
        return f
    import stage2_modeling as sm
    rows, sids = [], []
    t0 = time.time()
    for i, (sid, g) in enumerate(df.groupby("sequence_id", sort=False, observed=True)):
        rows.append(sm.extract(g))
        sids.append(sid)
        if (i + 1) % 2000 == 0:
            print(f"  {tag} features {i+1} ({time.time()-t0:.0f}s)")
    f = pd.DataFrame(rows, index=pd.Index(sids, name="sequence_id"))
    f.to_parquet(cache)
    print(f"[features] built {tag}: {f.shape} in {time.time()-t0:.0f}s")
    return f


def add_subject_zscore(feat, subject_arr):
    g = feat.groupby(subject_arr)
    mean, std = g.transform("mean"), g.transform("std")
    std = std.fillna(1.0).replace(0.0, 1.0)
    norm = (feat - mean) / std
    norm.columns = ["z_" + c for c in feat.columns]
    return pd.concat([feat, norm], axis=1)


# ---------------------------------------------------------------- modality sets
def modality_feature_sets(feat):
    """Split feature columns into IMU / THM / TOF families for modality dropout
    and for the clean ablation."""
    cols = list(feat.columns)
    imu = [c for c in cols if any(k in c for k in
            ["acc_", "rot_", "acc_mag", "acc_jerk"])]
    thm = [c for c in cols if "thm" in c]
    tof = [c for c in cols if c.startswith("tof") or "_tof" in c or "tof" in c]
    # de-duplicate while preserving order
    def uniq(xs):
        seen, out = set(), []
        for x in xs:
            if x not in seen:
                seen.add(x); out.append(x)
        return out
    imu, thm, tof = uniq(imu), uniq(thm), uniq(tof)
    used = set(imu) | set(thm) | set(tof)
    other = [c for c in cols if c not in used]
    return imu, thm, tof, other


# ---------------------------------------------------------------- modelling
def run_cv(X, y, groups, cols_drop=(), modality_drop_p=0.0,
           modality_groups=(), seed=SEED, tag=""):
    """GroupKFold OOF. Optionally (a) drop feature families entirely, and
    (b) apply modality dropout during training (features of a random modality
    group are zeroed for the whole batch)."""
    keep = [c for c in X.columns if c not in set(cols_drop)]
    Xk = X[keep]
    drop_idx = {}
    if modality_drop_p > 0 and modality_groups:
        rng = np.random.RandomState(seed)
        for gi, gcols in enumerate(modality_groups):
            ids = [i for i, c in enumerate(keep) if c in set(gcols)]
            if ids:
                drop_idx[gi] = ids
    oof = None
    n_classes = int(y.max()) + 1
    oof = np.zeros((len(y), n_classes))
    fold_macro = []
    gkf = GroupKFold(n_splits=N_SPLITS)
    for fold, (tr, va) in enumerate(gkf.split(Xk.values, y, groups=groups)):
        ytr = y[tr]
        present = np.unique(ytr)
        cw = compute_class_weight("balanced", classes=present, y=ytr)
        w_map = {c: w for c, w in zip(present, cw)}
        sw = np.array([w_map[v] for v in ytr])
        Xtr = Xk.values[tr].copy()
        Xva = Xk.values[va]
        if modality_drop_p > 0 and drop_idx:
            rng = np.random.RandomState(seed + fold)
            n_groups = len(drop_idx)
            for s in range(len(Xtr)):
                for gi, ids in drop_idx.items():
                    if rng.rand() < modality_drop_p / max(1, n_groups - 1 + 1):
                        Xtr[s, ids] = 0.0
        clf = LGBMClassifier(**PARAMS)
        clf.fit(Xtr, ytr, sample_weight=sw)
        oof[va] = clf.predict_proba(Xva)
        fold_macro.append(f1_score(y[va], oof[va].argmax(1), average="macro"))
    macro = f1_score(y, oof.argmax(1), average="macro")
    print(f"[{tag}] OOF macro-F1 = {macro:.4f}  "
          f"(folds {', '.join(f'{v:.4f}' for v in fold_macro)})")
    return oof, macro, fold_macro, keep


# ---------------------------------------------------------------- post-processing
def build_pair_support(subjects_train, y, subject_arr, orient_arr):
    """From TRAINING subjects only, learn which (gesture, orientation) pairs are
    plausible at all, and with what relative frequency.

    Returns support[(gidx, orientation)] = relative frequency (0 if never seen).
    Crucially this uses only the training subjects' labels.
    """
    tr = np.isin(subject_arr, list(subjects_train))
    counts = {}
    for gidx, o in zip(y[tr], orient_arr[tr]):
        counts[(gidx, o)] = counts.get((gidx, o), 0) + 1
    total = sum(counts.values())
    return {k: v / total for k, v in counts.items()}


def hungarian_pp(proba, subject_arr, orient_arr, support, n_classes, n_slots_per_subject):
    """Constraint-based post-processing via the Hungarian algorithm (soft form).

    Design facts verified in investigate_stage2b.py:
      * orientation is constant within a sequence;
      * each subject performs a fixed multiset of (gesture, orientation) pairs.

    For a held-out subject we do NOT know the true pairing, so we must not force
    one. Instead we build a slot list whose per-orientation composition matches
    the subject's OWN observed orientation counts, and fill the gesture labels
    using the training-derived (gesture, orientation) support as the prior.
    Impossible (gesture, orientation) combos are given a large cost instead of
    being hard-excluded, and the number of slots equals the subject's sequence
    count, so the assignment is always feasible.
    """
    pred = proba.argmax(1)
    logp = np.log(np.clip(proba, 1e-9, 1.0))
    out = pred.copy()
    for s in np.unique(subject_arr):
        rows = np.where(subject_arr == s)[0]
        n = len(rows)
        # the subject's own orientation composition (labels never used)
        ori_row = orient_arr[rows]
        ori_counts = pd.Series(ori_row).value_counts().to_dict()
        # build slots: for each orientation, as many slots as the subject has
        # sequences in that orientation, labelled by the most plausible gestures
        # (sampled proportionally to training support, without replacement)
        rng = np.random.RandomState(abs(hash(s)) % (2**31 - 1))
        slot_class, slot_orient = [], []
        for o, c in ori_counts.items():
            cand = [(gidx, p) for (gidx, oo), p in support.items() if oo == o]
            cand.sort(key=lambda t: -t[1])
            pool = [gidx for gidx, _ in cand] or list(range(n_classes))
            wts = np.array([p for _, p in cand] or [1.0] * n_classes, dtype=float)
            wts = wts / wts.sum()
            # draw c gesture labels for this orientation's slots
            for _ in range(c):
                gidx = int(rng.choice(pool, p=wts))
                slot_class.append(gidx)
                slot_orient.append(o)
        if len(slot_class) != n:                     # safety: match sizes
            fallback_o = list(ori_counts)[0]
            while len(slot_class) < n:
                slot_class.append(slot_class[len(slot_class) % max(1, len(slot_class))])
                slot_orient.append(fallback_o)
            slot_class = slot_class[:n]
            slot_orient = slot_orient[:n]

        cost = -logp[rows][:, slot_class]             # (n_rows, n_slots)
        # soft penalty: combos unseen in training are discouraged, not forbidden
        for j, (gidx, o) in enumerate(zip(slot_class, slot_orient)):
            if support.get((gidx, o), 0.0) == 0.0:
                cost[ori_row != o, j] += 5.0        # orientation mismatch penalty
        ri, ci = linear_sum_assignment(cost)
        for r, c in zip(ri, ci):
            out[rows[r]] = slot_class[c]
    return out


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    base = json.load(open(S2 / "stage2_metrics.json", encoding="utf-8"))
    classes = json.load(open(S2 / "label_classes.json", encoding="utf-8"))
    K = len(classes)
    g2i = {c: i for i, c in enumerate(classes)}

    seq_idx = pd.read_csv(S1 / "train_sequence_index.csv")
    y_by_sid = seq_idx.set_index("sequence_id")["gesture"].map(g2i)
    subj_by_sid = seq_idx.set_index("sequence_id")["subject"].astype(str)
    orient_by_sid = seq_idx.set_index("sequence_id")["orientation"].astype(str)

    demo = pd.read_csv(DATA / "train_demographics.csv")
    left_handed = demo[demo.handedness == 0]["subject"].tolist()
    print(f"[facts] left-handed subjects: {len(left_handed)}; "
          f"upside-down (empirical): {UPSIDE_DOWN}")

    print("\nloading train cache ...")
    df = pd.read_parquet(S1 / "train_cache.parquet")
    df[TOF] = df[TOF].replace(-1, np.nan)
    df = apply_normalisation(df, left_handed)

    # ---------------- variant A: normalisation only ----------------
    featA = build_or_load_features(df, "norm")
    featA = featA.loc[subj_by_sid.index]
    subj = subj_by_sid.loc[featA.index]
    y = y_by_sid.loc[featA.index].to_numpy()
    orient = orient_by_sid.loc[featA.index].to_numpy()
    XA = add_subject_zscore(featA, subj)
    imu_c, thm_c, tof_c, other_c = modality_feature_sets(featA)
    print(f"[features] IMU={len(imu_c)} THM={len(thm_c)} TOF={len(tof_c)} other={len(other_c)}")
    groups = subj.to_numpy()

    oofA, macroA, foldsA, _ = run_cv(XA, y, groups, tag="A: +handedness/upside-down")

    # ---------------- variant B: A + modality dropout ----------------
    oofB, macroB, foldsB, _ = run_cv(
        XA, y, groups, modality_drop_p=0.3,
        modality_groups=(thm_c, tof_c), tag="B: A + modality-dropout0.3")

    # ---------------- variant C: clean ablation, IMU only ----------------
    dropCT = set(thm_c) | set(tof_c) | set(other_c)
    oofC, macroC, foldsC, _ = run_cv(XA, y, groups, cols_drop=dropCT,
                                     tag="C: IMU-only (clean ablation)")

    # ---------------- variant D: clean ablation, no ToF (THM kept) ----------------
    dropD = set(tof_c)
    oofD, macroD, foldsD, _ = run_cv(XA, y, groups, cols_drop=dropD,
                                     tag="D: IMU+THM (no ToF)")

    # ---------------- post-processing, evaluated fold-wise (no leakage) ------
    # Inside each fold the template is estimated ONLY from that fold's training
    # subjects, then applied to the held-out subjects.
    def pp_foldwise(oof_proba, tag):
        gkf = GroupKFold(n_splits=N_SPLITS)
        final = np.zeros(len(y), dtype=int)
        for tr, va in gkf.split(np.zeros((len(y), 1)), y, groups=groups):
            tr_subj = set(groups[tr])
            support = build_pair_support(tr_subj, y, groups, orient)
            for s in np.unique(groups[va]):
                rows = np.where(groups == s)[0]
                sub_oof = oof_proba[rows].copy()
                pp = hungarian_pp(sub_oof, np.array([s] * len(rows)),
                                  orient[rows], support, K, len(rows))
                final[rows] = pp
        m = f1_score(y, final, average="macro")
        print(f"[{tag}] Hungarian PP (fold-wise, leak-free): macro-F1 = {m:.4f}")
        return final, m

    ppA, macro_ppA = pp_foldwise(oofA, "A")
    ppB, macro_ppB = pp_foldwise(oofB, "B")

    best_name = "A" if macro_ppA >= macro_ppB else "B"
    macro_pp = max(macro_ppA, macro_ppB)
    pp_pred = ppA if best_name == "A" else ppB
    base_best = macroA if best_name == "A" else macroB
    print(f"[post-process] best variant = {best_name}: "
          f"{base_best:.4f} -> {macro_pp:.4f} ({macro_pp-base_best:+.4f})")

    results = {
        "baseline_stage2": base["lgbm_oof_macro_f1"],
        "A_handedness_upside_down": round(float(macroA), 4),
        "A_folds": [round(float(v), 4) for v in foldsA],
        "B_plus_modality_dropout": round(float(macroB), 4),
        "B_folds": [round(float(v), 4) for v in foldsB],
        "C_imu_only_ablation": round(float(macroC), 4),
        "C_folds": [round(float(v), 4) for v in foldsC],
        "D_imu_thm_no_tof": round(float(macroD), 4),
        "D_folds": [round(float(v), 4) for v in foldsD],
        "hungarian_pp_on_A": round(float(macro_ppA), 4),
        "hungarian_pp_on_B": round(float(macro_ppB), 4),
        "hungarian_pp_gain": round(float(macro_pp - base_best), 4),
        "best_variant_for_pp": best_name,
        "n_left_handed": len(left_handed),
        "upside_down_subjects": UPSIDE_DOWN,
        "n_features": int(XA.shape[1]),
        "feature_families": {"imu": len(imu_c), "thm": len(thm_c),
                             "tof": len(tof_c), "other": len(other_c)},
        "runtime_sec": round(time.time() - t0, 1),
    }
    (OUT / "stage2b_metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    np.save(OUT / "oof_pred_best.npy", (oofA if best_name == "A" else oofB).argmax(1))
    np.save(OUT / "oof_pred_pp.npy", pp_pred)
    print("\n[summary]")
    for k in ["baseline_stage2", "A_handedness_upside_down", "B_plus_modality_dropout",
              "C_imu_only_ablation", "D_imu_thm_no_tof", "hungarian_pp_on_A",
              "hungarian_pp_on_B", "hungarian_pp_gain"]:
        print(f"  {k:34s} {results[k]}")
    print(f"[done] {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
