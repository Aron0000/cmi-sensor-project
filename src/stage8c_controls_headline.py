# -*- coding: utf-8 -*-
"""
Stage 8c - reviewer controls on the REBUILT headline posterior.

Stage 8a had to run these on a weaker second ensemble because the historical
stage2c posteriors were lost.  The rebuilt bundle (artifacts/stage6h) restores
the headline posterior, so the controls can now be run on exactly the posterior
that Table 1 reports -- no "different posterior" caveat.

Rows produced (all under the same folds and nested protocol as Table 1):
  argmax / Quota-OT / +posture(slot-independent) / +2nd gesture model x2
  / OriOT(lambda=0) / OriOT(nested) / OriOT(oracle posture)
plus the cell-prior corruption curve rho in {0,.1,.25,.5,.75,1}.

Run:  ./.venv/Scripts/python.exe src/stage8c_controls_headline.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).parent))
import stage6b_decoder as SB
import stage8a_replication as S8A

ROOT = Path("E:/cmi-detect")
ART = ROOT / "artifacts/stage6h"
OUT = ROOT / "outputs/stage8"
OUT.mkdir(exist_ok=True, parents=True)
LAMS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]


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

    hf1 = SB.make_hf1(classes)
    ori_classes = json.load(open(ART / "orientation_meta.json"))["classes"]
    assert (np.array(classes)[y] == seq["gesture"].to_numpy()).all()

    cell = seq.groupby(["subject", "gesture", "orientation"], observed=True).size()
    strat = np.array([1 if c in SB.TARGET else 0 for c in classes])[y]
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42)
                 .split(np.arange(len(y)), strat, groups=groups))
    qvec = np.array([8 if c in SB.TARGET + ["Text on phone"] else
                     (6 if c in ["Pull air toward your face", "Wave hello",
                                 "Write name in air"] else 2) for c in classes])

    tot = sum(W.values())
    Pb = sum(W[k] / tot * P[k] for k in P)
    Lb = -np.log(np.clip(Pb, 1e-7, 1.0))
    L2 = -np.log(np.clip(P["gbt_s"], 1e-7, 1.0))
    neural = ["cnn_hier", "m42", "m43", "m44", "tf42"]
    tn = sum(W[k] for k in neural)
    Pn = sum(W[k] / tn * P[k] for k in neural)
    Ln = -np.log(np.clip(Pn, 1e-7, 1.0))
    Lo = -np.log(np.clip(Po, 1e-7, 1.0))

    res, extra = {}, {}
    res["argmax"] = Pb.argmax(1)
    res["Quota-OT"] = S8A.dec_quota_cost(Lb, groups, folds, qvec)
    res["+ posture (slot-independent)"] = S8A.dec_quota_cost(
        Lb + 0.5 * Lo.mean(1, keepdims=True), groups, folds, qvec)

    for name, (La, L2x, ref) in {
        "+ 2nd gesture model (gbt_s, in blend)": (Lb, L2, "Quota-OT"),
        "+ 2nd gesture model (disjoint 5xNN)": (Ln, L2, "Quota-OT on 5xNN"),
    }.items():
        cand = {lam: S8A.dec_quota_cost(La + lam * L2x, groups, folds, qvec)
                for lam in LAMS}
        p, picks = S8A.nested(cand, y, folds, hf1)
        res[name] = p
        extra.setdefault("lambda_picks", {})[name] = [float(x) for x in picks]
        extra.setdefault("ref", {})[name] = round(
            float(hf1(y, S8A.dec_quota_cost(La, groups, folds, qvec))[0]), 6)

    cand = {lam: SB.dec_joint(Pb, Po, groups, folds, cell, ori_classes, lam,
                              classes=classes) for lam in LAMS}
    res["OriOT (nested)"], pick = S8A.nested(cand, y, folds, hf1)
    res["OriOT slots, lambda=0"] = cand[0.0]
    extra["oriot_lambda_picks"] = [float(x) for x in pick]

    o2i = {c: i for i, c in enumerate(ori_classes)}
    tv = np.array([o2i[o] for o in seq["orientation"]])
    PoT = np.zeros_like(Po)
    PoT[np.arange(len(y)), tv] = 1.0
    res["OriOT, oracle posture"] = SB.dec_joint(
        Pb, PoT, groups, folds, cell, ori_classes, float(np.median(pick)),
        classes=classes)

    lam_fix = float(np.median(pick))
    extra["rho_lambda"] = lam_fix
    for mode in ["posture", "pair"]:
        curve = {}
        for rho in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]:
            p = S8A.dec_joint_rho(Pb, Po, groups, folds, cell, ori_classes,
                                  lam_fix, classes, rho=rho, mode=mode, seed=11)
            curve[str(rho)] = round(float(hf1(y, p)[0]), 6)
        extra[f"rho_{mode}"] = curve

    rows = {}
    for k, p in res.items():
        h = hf1(y, p)
        rows[k] = dict(h_f1=round(float(h[0]), 6), binary=round(float(h[1]), 4),
                       macro9=round(float(h[2]), 4), bfrb8=round(float(h[3]), 4),
                       acc=round(float((p == y).mean()), 4))

    base = rows["Quota-OT"]["h_f1"]
    print(f"\n{'row':44s} {'H-F1':>8s} {'bin':>7s} {'m9':>7s} {'dQ':>9s}")
    for k, v in rows.items():
        print(f"{k:44s} {v['h_f1']:8.4f} {v['binary']:7.4f} {v['macro9']:7.4f}"
              f" {v['h_f1']-base:+9.4f}")
    for k, v in extra["lambda_picks"].items():
        print(f"  {k:44s} lambda {v}  ref {extra['ref'][k]:.4f}")
    print(f"  OriOT lambda picks {extra['oriot_lambda_picks']}")
    for mode in ["posture", "pair"]:
        print(f"  rho[{mode}] {extra[f'rho_{mode}']}")

    json.dump(dict(posterior="artifacts/stage6h (rebuilt headline)",
                   rows=rows, **extra),
              open(OUT / "stage8c_headline_controls.json", "w"), indent=2)
    print(f"\n[saved] {OUT/'stage8c_headline_controls.json'}")


if __name__ == "__main__":
    main()
