# -*- coding: utf-8 -*-
"""
Stage 8e - the two baselines that were still missing.

A reviewer's strongest alternative explanation is: "the gain is just the posture
information entering the classifier as a feature, or a joint (gesture, posture)
model -- not the assignment."  Both are tested here on the frozen posteriors.

  B1  posture as a feature: a stacked gesture classifier on
      [log P_g (18), log P_o (4)] -> argmax.  This is the strongest form of
      "give the model the posture" that the frozen bundle permits (the backbone
      cannot be retrained from posteriors).
  B2  joint cell model: the same stack predicting the (gesture, posture) cell
      (51 realised cells per protocol, 72 candidates) -> argmax over the cell,
      marginalised to the gesture.

Both use the identical subject-grouped 5-fold split as the paper.

Run:  ./.venv/Scripts/python.exe src/stage8e_feature_baselines.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).parent))
import stage6b_decoder as SB

ROOT = Path("E:/cmi-detect")
ART = ROOT / "artifacts/stage6h"
OUT = ROOT / "outputs/stage8"
OUT.mkdir(exist_ok=True, parents=True)
SEED = 42


def fit_oof(X, yc, groups, folds, n_class):
    oof = np.zeros((len(X), n_class), dtype=np.float32)
    for tr, va in folds:
        m = lgb.LGBMClassifier(
            objective="multiclass", num_class=n_class, n_estimators=800,
            learning_rate=0.05, num_leaves=31, min_child_samples=20,
            subsample=0.85, subsample_freq=1, colsample_bytree=0.9,
            reg_lambda=1.0, verbose=-1, random_state=SEED, n_jobs=-1)
        m.fit(X.iloc[tr], yc[tr], eval_set=[(X.iloc[va], yc[va])],
              callbacks=[lgb.early_stopping(60, verbose=False)])
        oof[va] = m.predict_proba(X.iloc[va])
    return oof


def main():
    classes = json.load(open(ART / "classes.json"))
    y = np.load(ART / "labels.npy")
    groups = np.load(ART / "groups.npy", allow_pickle=True).astype(str)
    Po = np.load(ART / "orientation_proba.npy")
    seq = pd.read_csv(ART / "sequence_meta.csv")
    P = {k: np.load(ART / "posteriors" / f"{k}.npy")
         for k in ["cnn_hier", "m42", "m43", "m44", "tf42", "gbt_s"]}
    W = {"cnn_hier": 0.55, "m43": 0.20, "gbt_s": 0.15,
         "m44": 0.10, "tf42": 0.10, "m42": 0.05}
    t = sum(W.values())
    Pb = sum(W[k] / t * P[k] for k in P)
    hf1 = SB.make_hf1(classes)
    K = len(classes)

    ori = json.load(open(ART / "orientation_meta.json"))["classes"]
    o2i = {c: i for i, c in enumerate(ori)}
    tv = np.array([o2i[o] for o in seq["orientation"]])
    strat = np.array([1 if c in SB.TARGET else 0 for c in classes])[y]
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
                 .split(np.arange(len(y)), strat, groups=groups))

    Lg = np.log(np.clip(Pb, 1e-7, 1.0))
    Lo = np.log(np.clip(Po, 1e-7, 1.0))
    Xg = pd.DataFrame(Lg, columns=[f"g_{i}" for i in range(K)])
    Xgo = pd.concat([Xg, pd.DataFrame(Lo, columns=[f"o_{i}" for i in range(4)])], axis=1)

    res = {}
    # reference: the posterior itself
    res["P_g argmax (Table 1)"] = round(float(hf1(y, Pb.argmax(1))[0]), 4)

    # B1: gesture-only stack (same information, different decision rule)
    oof_g = fit_oof(Xg, y, groups, folds, K)
    res["stack on log P_g, argmax"] = round(float(hf1(y, oof_g.argmax(1))[0]), 4)

    # B2: posture as a feature
    oof_go = fit_oof(Xgo, y, groups, folds, K)
    res["stack on log P_g + log P_o, argmax"] = round(float(hf1(y, oof_go.argmax(1))[0]), 4)

    # B3: joint cell model, marginalised back to the gesture
    cell_id = tv * K + y  # 72 candidates
    present = np.unique(cell_id)
    remap = {c: i for i, c in enumerate(present)}
    yc = np.array([remap[c] for c in cell_id])
    oof_c = fit_oof(Xgo, yc, groups, folds, len(present))
    # marginalise over posture within each gesture
    marg = np.zeros((len(y), K), dtype=np.float32)
    for c, i in remap.items():
        marg[:, c % K] += oof_c[:, i]
    res["joint (g,o) stack, marginalised"] = round(float(hf1(y, marg.argmax(1))[0]), 4)

    print(f"{'baseline':42s} {'H-F1':>7s}")
    for k, v in res.items():
        print(f"{k:42s} {v:7.4f}")
    json.dump(dict(rows=res, n_cells=len(present)),
              open(OUT / "stage8e_feature_baselines.json", "w"), indent=2)
    print(f"[saved] {OUT/'stage8e_feature_baselines.json'}")


if __name__ == "__main__":
    main()
