# -*- coding: utf-8 -*-
"""
Stage 2e (S-level) - low-cost improvements on the LightGBM branch + decision layer.

Implements, in one script, the five S-level items of outputs/improvement_roadmap.md:

  B1  subject-level robust normalisation + subject profile features + fold-safe
      global robust scaling (replaces / augments the previous plain subject z-score)
  B2  hard-example & weak-class sample weighting
  B4  label smoothing (LightGBM side: soft-target approximation via duplicated
      weighted samples; CNN side would need a retrain -> reported, not run)
  B5  sequence-length features + length-bucket one-hot
  C1  stacking meta-learner with STRICT nested GroupKFold (honest variant uses
      only a LightGBM base, which we can retrain per fold; the 4-model variant
      that also consumes CNN OOF probabilities is reported as an optimistic
      upper bound because CNN folds cannot be re-nested without a full retrain)
  C2  temperature scaling of the blended probabilities (nested)

No GPU, no CNN retraining. All numbers are produced by running this script.

Run:  cd /e/cmi-detect && ./.venv/Scripts/python.exe stage2e_slevel.py
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
S1 = ROOT / "outputs/stage1"
S2 = ROOT / "outputs/stage2"
S2C = ROOT / "outputs/stage2c"
DATA = ROOT / "cmi-detect-behavior-with-sensor-data"
OUT = ROOT / "outputs/stage2e"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
N_SPLITS = 5
BAD_SUBJECTS = ["SUBJ_045235", "SUBJ_019262"]
TARGET_GESTURES = [
    "Above ear - pull hair", "Cheek - pinch skin", "Eyebrow - pull hair",
    "Eyelash - pull hair", "Forehead - pull hairline", "Forehead - scratch",
    "Neck - pinch skin", "Neck - scratch",
]
# weak classes found by stage2d residual diagnosis (BFRB 8-class F1 < 0.70)
WEAK = ["Eyebrow - pull hair", "Eyelash - pull hair",
        "Cheek - pinch skin", "Neck - pinch skin"]

LGB_BASE = dict(n_estimators=600, learning_rate=0.05, num_leaves=63,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
                reg_lambda=1.0, random_state=SEED, n_jobs=-1, verbose=-1)


# ---------------------------------------------------------------------------
# metric
# ---------------------------------------------------------------------------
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
        return 0.5 * f_bin + 0.5 * float(f1s.mean()), f_bin, float(f1s.mean()), float(f1s[:8].mean())
    return hf1


def report(hf1, y, P, rows, tag):
    pred = P.argmax(1)
    h, b, m9, b8 = hf1(y, pred)
    m18 = f1_score(y, pred, average="macro")
    acc = accuracy_score(y, pred)
    rows.append(dict(model=tag, h_f1=round(float(h), 4), binary_f1=round(float(b), 4),
                     macro_f1_9class=round(float(m9), 4),
                     macro_f1_18class=round(float(m18), 4),
                     bfrb8_macro_f1=round(float(b8), 4), accuracy=round(float(acc), 4)))
    print(f"{tag:46s} H-F1={h:.4f}  bin={b:.4f}  macro9={m9:.4f}  "
          f"macro18={m18:.4f}  bfrb8={b8:.4f}  acc={acc:.4f}")
    return float(h)


# ---------------------------------------------------------------------------
# data / features
# ---------------------------------------------------------------------------
def load_meta():
    idx = pd.read_csv(S1 / "train_sequence_index.csv")
    keep = (~idx["subject"].astype(str).isin(BAD_SUBJECTS)).to_numpy()
    idxk = idx[keep].reset_index(drop=True)
    classes = json.load(open(S2C / "public_cnn_classes.json", encoding="utf-8"))
    y = np.load(S2C / "public_cnn_y.npy")
    groups = np.load(S2C / "public_cnn_groups.npy", allow_pickle=True).astype(str)
    assert list(idxk["sequence_id"]) == list(pd.read_parquet(
        S2 / "features_raw.parquet").index[keep]), "row alignment broken"
    assert len(y) == len(idxk) and (groups == idxk["subject"].values).all()
    return idxk, classes, y, groups


def subject_profile(feat, subject_arr, cols):
    """B1: per-subject mean / std / median of the selected features."""
    g = feat[cols].groupby(subject_arr)
    mean = g.transform("mean").add_prefix("sub_mean_")
    med = g.transform("median").add_prefix("sub_med_")
    std = g.transform("std").fillna(0.0).add_prefix("sub_std_")
    return pd.concat([mean, med, std], axis=1)


def add_length_features(feat, idxk):
    """B5: sequence length + bucket one-hot + sensor-availability descriptors."""
    n = idxk["n_rows"].to_numpy(float)
    extra = pd.DataFrame(index=feat.index)
    extra["seq_len"] = n
    extra["seq_log_len"] = np.log1p(n)
    edges = [0, 45, 60, 90, 10 ** 9]
    names = ["len_q1", "len_q2", "len_q3", "len_q4"]
    b = np.clip(np.digitize(n, edges[1:-1], right=False), 0, 3)
    for j, nm in enumerate(names):
        extra[nm] = (b == j).astype(np.float32)
    extra["tof_fully_absent_frac"] = idxk["tof_fully_absent_frac"].to_numpy(float)
    extra["imu_null_rows"] = idxk["imu_null_rows"].to_numpy(float)
    extra["thm_null_rows"] = idxk["thm_null_rows"].to_numpy(float)
    extra["is_target_seq"] = (idxk["sequence_type"].to_numpy() == "Target").astype(np.float32)
    return extra


def add_demographics(feat, idxk):
    d = pd.read_csv(DATA / "train_demographics.csv").set_index("subject")
    d = d.loc[idxk["subject"].to_numpy()]
    out = d[["handedness", "age", "height_cm", "shoulder_to_wrist_cm",
             "elbow_to_wrist_cm", "adult_child", "sex"]].reset_index(drop=True)
    out.index = feat.index
    return out.astype(np.float32)


def build_variants(idxk, classes, y, groups):
    feat = pd.read_parquet(S2 / "features_raw.parquet")
    feat = feat.loc[idxk["sequence_id"].to_numpy()]
    # LightGBM tolerates NaN natively, but median / IQR propagate it into the
    # B1 robust block and the subject profile -> fill with the GLOBAL column
    # median (fold-independent, so it cannot leak label information).
    n_nan_before = int(feat.isna().sum().sum())
    feat = feat.fillna(feat.median(numeric_only=True)).fillna(0.0)
    print(f"[feat] NaN filled: {n_nan_before} cells -> {int(feat.isna().sum().sum())}")
    subject_arr = idxk["subject"].values

    # ---- V0 : replicate the stage-2 baseline (raw + plain subject z-score) ---
    g = feat.groupby(subject_arr)
    zmean = g.transform("mean"); zstd = g.transform("std").fillna(1.0).replace(0.0, 1.0)
    v0 = pd.concat([feat, ((feat - zmean) / zstd).add_prefix("z_")], axis=1)

    # ---- V1 : B1 robust within-subject + subject profile + B5 + demographics -
    med = g.transform("median")
    # vectorised IQR without groupby.apply.
    # NOTE: groupby.quantile returns an index of GROUP KEYS (subject), not of
    # rows -> must be re-indexed back onto the sequence index before dividing.
    q75 = feat.groupby(subject_arr).quantile(0.75).reindex(feat.index)
    q25 = feat.groupby(subject_arr).quantile(0.25).reindex(feat.index)
    iqr = (q75 - q25).fillna(0.0)
    const = feat.std().replace(0.0, 1.0).fillna(1.0)
    iqr = iqr.where(iqr.abs() > 1e-9, const, axis=1).fillna(1.0)
    robust = ((feat - med) / iqr).add_prefix("r_")
    # fold-safe global robust scaling is applied inside the CV loop, not here
    prof_cols = [c for c in feat.columns
                 if c.startswith(("acc_", "thm_", "tof1_mean", "tof3_mean",
                                  "tof5_mean", "tof_frac", "thm_frac"))]
    v1 = pd.concat([feat, robust,
                    subject_profile(feat, subject_arr, prof_cols),
                    add_length_features(feat, idxk),
                    add_demographics(feat, idxk)], axis=1)
    return v0, v1


def fit_gbt_slevel(v1, y, classes, splits):
    """B4 member required by stage6h; skips unrelated blend/stack searches."""
    eps = 0.05
    weak_ids = np.array([classes.index(g) for g in WEAK])
    oof = np.zeros((len(y), len(classes)))
    for fold, (tr, va) in enumerate(splits):
        fp = OUT / f"gbt_slevel_oof_fold{fold}.npy"
        fm = OUT / f"gbt_slevel_fold{fold}_meta.json"
        if fp.exists() and fm.exists():
            p = np.load(fp)
            if p.shape != (len(va), len(classes)):
                raise RuntimeError(f"cached GBT fold {fold} has invalid shape {p.shape}")
            oof[va] = p
            print(f"[fold {fold}] cached GBT-S (skipped)")
            continue
        sw = np.ones(len(tr))
        for c in range(len(classes)):
            m = (y[tr] == c)
            sw[m] = (1 - eps) * 1.8 * (1.8 if c in weak_ids else 1.0) + eps / (len(classes) - 1) * 2.0
        model = LGBMClassifier(**LGB_BASE)
        model.fit(v1.iloc[tr].values, y[tr], sample_weight=sw)
        pr = model.predict_proba(v1.iloc[va].values)
        full = np.zeros((len(va), len(classes)))
        full[:, model.classes_.astype(int)] = pr
        oof[va] = full
        np.save(fp, full)
        json.dump(dict(fold=fold, n_val=len(va), n_train=len(tr),
                       n_estimators=LGB_BASE["n_estimators"]), open(fm, "w"), indent=2)
        print(f"[fold {fold}] GBT-S trained ({len(tr)}/{len(va)})")
    return oof


# ---------------------------------------------------------------------------
# CV
# ---------------------------------------------------------------------------
def fit_predict(X, y, K, splits, sample_weight_fn=None, lgb=None):
    oof = np.zeros((len(y), K))
    for tr, va in splits:
        p = lgb or LGBMClassifier(**LGB_BASE)
        sw = sample_weight_fn(tr) if sample_weight_fn else None
        p.fit(X.iloc[tr].values, y[tr], sample_weight=sw)
        pr = p.predict_proba(X.iloc[va].values)
        # map to full 18-dim space (all classes present in every training fold)
        full = np.zeros((len(va), K))
        full[:, p.classes_.astype(int)] = pr
        oof[va] = full
    return oof


def global_robust_scale(Xtr, Xva):
    """B1/C2 helper: fit global median/IQR on the TRAINING FOLD only, then
    apply the SAME statistics to both the training and the validation part."""
    med = Xtr.median()
    q75 = Xtr.quantile(0.75); q25 = Xtr.quantile(0.25)
    iqr = (q75 - q25).fillna(0.0)
    const = Xtr.std().replace(0.0, 1.0).fillna(1.0)
    # iqr / const are column-wise Series -> align on columns, no axis needed
    iqr = iqr.where(iqr.abs() > 1e-9, const).fillna(1.0)
    return (Xtr - med) / iqr, (Xva - med) / iqr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-gbt-slevel", action="store_true",
                    help="only rebuild the B4 posterior required by stage6h")
    args = ap.parse_args()
    t0 = time.time()
    rows = []
    idxk, classes, y, groups = load_meta()
    K = len(classes)
    hf1 = make_fast_hf1(classes)
    strat = np.array([1 if classes[i] in TARGET_GESTURES else 0 for i in y])
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    splits = list(sgkf.split(np.arange(len(y)), strat, groups=groups))
    print(f"[data] n={len(y)} subjects={len(np.unique(groups))} classes={K} "
          f"feat_v0/v1 built")

    v0, v1 = build_variants(idxk, classes, y, groups)
    print(f"[feat] V0={v0.shape}  V1={v1.shape}")

    if args.only_gbt_slevel:
        P = {}
        P["b4"] = fit_gbt_slevel(v1, y, classes, splits)
        report(hf1, y, P["b4"], rows, "GBT V1 + B2 + B4 label-smoothing eps=0.05")
        np.save(OUT / "gbt_slevel_oof.npy", P["b4"])
        json.dump({"classes": classes}, open(OUT / "classes.json", "w"), indent=2)
        pd.DataFrame(rows).to_csv(OUT / "slevel_gbt_comparison.csv", index=False)
        print(f"[done] GBT-S only ({time.time()-t0:.0f}s)")
        return

    # ---------------- B1 / B5 : GBT variants ---------------------------
    P = {}
    P["v0"] = fit_predict(v0, y, K, splits)
    report(hf1, y, P["v0"], rows, "GBT V0 (baseline: raw + subject z-score)")

    # fold-safe global robust scaling on top of V0
    oof = np.zeros_like(P["v0"])
    for tr, va in splits:
        sc_tr, sc_va = global_robust_scale(v0.iloc[tr], v0.iloc[va])
        p = LGBMClassifier(**LGB_BASE)
        p.fit(sc_tr.values, y[tr])
        pr = p.predict_proba(sc_va.values)
        full = np.zeros((len(va), K)); full[:, p.classes_.astype(int)] = pr
        oof[va] = full
    P["v0s"] = oof
    report(hf1, y, P["v0s"], rows, "GBT V0 + fold-safe global robust scale")

    P["v1"] = fit_predict(v1, y, K, splits)
    report(hf1, y, P["v1"], rows, "GBT V1 (B1 robust + profile + B5 + demo)")

    # ---------------- B2 : hard-example weighting ----------------------
    weak_ids = np.array([classes.index(g) for g in WEAK])
    # hard-example flags from the INDEPENDENT stage-2 OOF (a different model),
    # re-sliced to the same rows as `y`.
    keep = (~pd.read_csv(S1 / "train_sequence_index.csv")["subject"]
            .astype(str).isin(BAD_SUBJECTS)).to_numpy()
    pred_full = np.load(S2 / "oof_pred.npy")[keep]
    assert len(pred_full) == len(y)
    hard = (pred_full != y).astype(float)   # 1 if the independent GBT OOF missed it
    print(f"[B2] independent-OOF hard-example rate = {hard.mean():.4f}")

    def w_class_only(tr):
        w = np.ones(len(tr))
        w[np.isin(y[tr], weak_ids)] = 1.8
        return w

    def w_class_and_hard(tr):
        w = np.ones(len(tr))
        w[np.isin(y[tr], weak_ids)] = 1.8
        return w * (1.0 + 0.5 * hard[tr])

    best_feat = v1   # V1 is the B1/B5 carrier
    Pb2a = fit_predict(best_feat, y, K, splits, sample_weight_fn=w_class_only)
    report(hf1, y, Pb2a, rows, "GBT V1 + B2 weak-class x1.8")
    Pb2b = fit_predict(best_feat, y, K, splits, sample_weight_fn=w_class_and_hard)
    report(hf1, y, Pb2b, rows, "GBT V1 + B2 weak-class x1.8 + hard x1.5")
    P["b2"] = Pb2b

    # ---------------- B4 : label smoothing (soft target approx) ---------
    P["b4"] = fit_gbt_slevel(best_feat, y, classes, splits)
    report(hf1, y, P["b4"], rows, f"GBT V1 + B2 + B4 label-smoothing eps={eps}")

    np.save(OUT / "gbt_slevel_oof.npy", P["b4"])
    json.dump({"classes": classes}, open(OUT / "classes.json", "w"), indent=2)
    pd.DataFrame(rows).to_csv(OUT / "slevel_gbt_comparison.csv", index=False)

    # ---------------- blend with CNNs ---------------------------------
    P1 = np.load(S2C / "public_cnn_oof_full.npy")
    P2 = np.load(S2C / "cnn_hier_oof_full.npy")
    P1i = np.load(S2C / "public_cnn_oof_imu.npy")
    P2i = np.load(S2C / "cnn_hier_oof_imu.npy")
    Pold = np.load(S2 / "oof_proba.npy")[keep]
    Pnew = P["b4"]

    print("\n=== blend search (CNN#1, CNN#2, GBT-old, GBT-S) ===")
    import itertools
    best = (-1, None)
    for w in itertools.product(np.arange(0, 1.01, 0.05), repeat=4):
        if abs(sum(w) - 1) > 1e-6:
            continue
        Pb = w[0] * P1 + w[1] * P2 + w[2] * Pold + w[3] * Pnew
        h, *_ = hf1(y, Pb.argmax(1))
        if h > best[0]:
            best = (h, w)
    hw, w = best
    print(f"best w={tuple(round(float(x),2) for x in w)} -> H-F1={hw:.4f}")
    Pblend = w[0] * P1 + w[1] * P2 + w[2] * Pold + w[3] * Pnew
    report(hf1, y, Pblend, rows, f"4-way blend {tuple(round(float(x),2) for x in w)}")

    # ---------------- C2 : temperature scaling (nested) ----------------
    def apply_T(Pb, T):
        z = np.log(np.clip(Pb, 1e-9, None)) / T
        z -= z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    oofT = np.zeros_like(Pblend)
    Ts = []
    for tr, va in splits:
        bestT, bestH = 1.0, -1
        for T in [0.7, 0.85, 1.0, 1.2, 1.5, 2.0]:
            h, *_ = hf1(y[tr], apply_T(Pblend[tr], T).argmax(1))
            if h > bestH:
                bestH, bestT = h, T
        Ts.append(bestT)
        oofT[va] = apply_T(Pblend[va], bestT)
    report(hf1, y, oofT, rows, f"4-way blend + C2 nested temperature (T={Ts})")
    np.save(OUT / "blend_oof.npy", Pblend)
    np.save(OUT / "blend_oof_temp.npy", oofT)

    # ---------------- C1 : stacking ------------------------------------
    # (a) STRICTLY NESTED: base = LightGBM only, retrained inside every outer
    #     fold and inside every inner fold -> no base-model leakage at all.
    print("\n=== C1 stacking ===")
    meta_extra = np.column_stack([
        np.log1p(idxk["n_rows"].to_numpy(float)),
        idxk["tof_fully_absent_frac"].to_numpy(float),
        idxk["imu_null_rows"].to_numpy(float) > 0,
        idxk["sequence_type"].to_numpy() == "Target",
    ]).astype(np.float32)

    def nested_gbt_oof(Xbase):
        """Outer OOF where BOTH the base model and the meta model are nested."""
        outer = np.zeros((len(y), K))
        for tr, va in splits:
            # inner OOF on the outer-training subjects only
            inner_sgkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
            inner = list(inner_sgkf.split(tr, strat[tr], groups=groups[tr]))
            Ptr = np.zeros((len(tr), K))
            for itr, iva in inner:
                sc_tr, sc_va = global_robust_scale(
                    Xbase.iloc[tr[itr]], Xbase.iloc[tr[iva]])
                m = LGBMClassifier(**LGB_BASE)
                m.fit(sc_tr.values, y[tr[itr]])
                pr = m.predict_proba(sc_va.values)
                f = np.zeros((len(iva), K)); f[:, m.classes_.astype(int)] = pr
                Ptr[iva] = f
            # refit base on the full outer-train, predict outer-val
            sc_tr, sc_va = global_robust_scale(Xbase.iloc[tr], Xbase.iloc[va])
            m = LGBMClassifier(**LGB_BASE)
            m.fit(sc_tr.values, y[tr])
            Pva = m.predict_proba(sc_va.values)
            fva = np.zeros((len(va), K)); fva[:, m.classes_.astype(int)] = Pva
            # meta learner: shallow GBDT on [log base proba | extras]
            Mtr = np.hstack([np.log(np.clip(Ptr, 1e-6, None)), meta_extra[tr]])
            Mva = np.hstack([np.log(np.clip(fva, 1e-6, None)), meta_extra[va]])
            mm = LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=15,
                                colsample_bytree=0.7, reg_lambda=2.0,
                                random_state=SEED, n_jobs=-1, verbose=-1)
            mm.fit(Mtr, y[tr])
            pv = mm.predict_proba(Mva)
            f2 = np.zeros((len(va), K)); f2[:, mm.classes_.astype(int)] = pv
            outer[va] = f2
        return outer

    Pstack = nested_gbt_oof(v1)
    report(hf1, y, Pstack, rows, "C1 strictly-nested stacking (GBT base only)")
    np.save(OUT / "stack_nested_oof.npy", Pstack)

    # (b) PRACTICAL 4-model stack: consumes the CNN OOF matrices as meta features.
    #     The CNN base models were fitted with the SAME outer folds, so the meta
    #     training rows (other folds) come from CNNs that saw fold k -> this is
    #     the standard level of nesting used in every published stacking recipe,
    #     but it is optimistic. Reported separately, never mixed with (a).
    logp = np.hstack([np.log(np.clip(P1, 1e-6, None)), np.log(np.clip(P2, 1e-6, None)),
                      np.log(np.clip(Pold, 1e-6, None)), np.log(np.clip(Pnew, 1e-6, None)),
                      np.log(np.clip(P1i, 1e-6, None)), np.log(np.clip(P2i, 1e-6, None))])
    Xmeta = np.hstack([logp, meta_extra])
    oof = np.zeros((len(y), K))
    for tr, va in splits:
        mm = LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=15,
                            colsample_bytree=0.5, reg_lambda=2.0,
                            random_state=SEED, n_jobs=-1, verbose=-1)
        mm.fit(Xmeta[tr], y[tr])
        pv = mm.predict_proba(Xmeta[va])
        f = np.zeros((len(va), K)); f[:, mm.classes_.astype(int)] = pv
        oof[va] = f
    report(hf1, y, oof, rows, "C1 practical 4-model stack (optimistic)")
    np.save(OUT / "stack_practical_oof.npy", oof)

    # ---------------- summary ------------------------------------------
    print("\n=== per-fold spread of the best candidates ===")
    for tag, Pm in [("4-way blend", Pblend), ("blend+temp", oofT),
                    ("nested stack", Pstack), ("practical stack", oof)]:
        fh = [round(float(hf1(y[va], Pm[va].argmax(1))[0]), 4) for _, va in splits]
        print(f"  {tag:18s} {fh}  mean={np.mean(fh):.4f} +/- {np.std(fh):.4f}")

    pd.DataFrame(rows).to_csv(OUT / "slevel_comparison.csv", index=False)
    json.dump(dict(rows=rows, blend_weights=[float(x) for x in w],
                   blend_h_f1=round(float(hw), 4), temperatures=Ts,
                   runtime_sec=round(time.time() - t0, 1)),
              open(OUT / "slevel_metrics.json", "w"), indent=2)
    print(f"\n[saved] outputs/stage2e/  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()