# -*- coding: utf-8 -*-
"""
Stage 8b - what carries the posture information, and how much of the posture
term could be a gesture proxy.

Two questions a reviewer will ask about Section 4.4:

  1. The 46-feature model reaches 92.84%.  How much of that is the *world-frame
     gravity direction* alone -- i.e. is the claim "the signal holds the
     context" actually about the physics, or about generic motion features that
     could be encoding the gesture identity?
  2. Is posture nearly a proxy for gesture?  Reported as I(gesture; posture).

Same folds, same LightGBM budget, same rows as stage6a; only the feature set
changes.

Run:  ./.venv/Scripts/python.exe src/stage8b_posture_features.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).parent))
import stage6a_orientation as S6A

ROOT = Path("E:/cmi-detect")
OUT = ROOT / "outputs/stage8"
OUT.mkdir(exist_ok=True, parents=True)
SEED = 42

GROUPS = {
    # world-frame gravity direction: the physical quantity that defines posture
    "gravity_direction": lambda c: (c.startswith("grav_x") or c.startswith("grav_y")
                                    or c.startswith("grav_z") or c.startswith("ang_")
                                    or c.startswith("grav_mag")),
    # device-frame gravity: encodes how the strap sits on the wrist
    "device_frame": lambda c: c.startswith("gdev_"),
    # attitude quaternion
    "quaternion": lambda c: c.startswith("q_"),
    # body motion (what a gesture classifier would use)
    "motion": lambda c: c.startswith("acc_") or c == "n_rows",
    # thermal / depth context
    "thermal_tof": lambda c: c.startswith("thm_") or c.startswith("tof_"),
}


def mi_bits(a, b):
    ct = pd.crosstab(a, b).to_numpy(float)
    p = ct / ct.sum()
    pa, pb = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    return float((p[nz] * np.log2(p[nz] / (pa @ pb)[nz])).sum())


def fit_oof(X, yc, groups, folds, n_class):
    oof = np.zeros((len(X), n_class), dtype=np.float32)
    accs = []
    for tr, va in folds:
        m = lgb.LGBMClassifier(
            objective="multiclass", num_class=n_class, n_estimators=1500,
            learning_rate=0.04, num_leaves=63, min_child_samples=20,
            subsample=0.85, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=1.0, verbose=-1, random_state=SEED, n_jobs=-1)
        m.fit(X.iloc[tr], yc[tr], eval_set=[(X.iloc[va], yc[va])],
              callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[va] = m.predict_proba(X.iloc[va])
        accs.append(float(accuracy_score(yc[va], oof[va].argmax(1))))
    return oof, accs


def main():
    df = pd.read_parquet(S6A.CACHE)
    df = df[~df["subject"].astype(str).isin(S6A.BAD)]
    agg = S6A.build_sequence_features(df)
    drop = ["sequence_id", "subject", "orientation", "gesture"]
    feats = [c for c in agg.columns if c not in drop]
    print(f"[features] {len(feats)} total")

    y = agg["orientation"].astype("category")
    yc = y.cat.codes.to_numpy()
    n_class = len(y.cat.categories)
    groups = agg["subject"].astype(str).to_numpy()
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
                 .split(np.arange(len(agg)), yc, groups=groups))

    sets = {}
    for g, fn in GROUPS.items():
        sets[g] = [c for c in feats if fn(c)]
    sets["gravity+device"] = sorted(set(sets["gravity_direction"]) | set(sets["device_frame"]))
    sets["all_46"] = feats

    out = {"n_features_total": len(feats), "rows": int(len(agg)),
           "I_gesture_posture_bits": round(mi_bits(agg["gesture"], agg["orientation"]), 4),
           "H_posture_bits": round(mi_bits(agg["orientation"], agg["orientation"]), 4),
           "variants": {}}

    print(f"\n{'feature set':22s} {'n':>3s} {'OOF acc':>8s}  folds")
    for name, cols in sets.items():
        oof, accs = fit_oof(agg[cols].astype(np.float32), yc, groups, folds, n_class)
        acc = float(accuracy_score(yc, oof.argmax(1)))
        out["variants"][name] = dict(n_features=len(cols), oof_acc=round(acc, 4),
                                     fold_acc=[round(a, 4) for a in accs])
        print(f"{name:22s} {len(cols):3d} {acc:8.4f}  {[round(a,3) for a in accs]}")

    out["baseline_reference"] = 0.9284
    json.dump(out, open(OUT / "stage8b_posture_features.json", "w"), indent=2)
    print(f"\nI(gesture; posture) = {out['I_gesture_posture_bits']} bits"
          f"  (H(posture) = {out['H_posture_bits']} bits)")
    print(f"[saved] {OUT/'stage8b_posture_features.json'}")


if __name__ == "__main__":
    main()
