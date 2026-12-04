# -*- coding: utf-8 -*-
"""
Stage 8d - the phase diagram: when does the posture term pay?

The paper reports one operating point.  This script sweeps the two quantities
that decide it, on the *real* posteriors, so nothing about the gesture confusion
is invented:

  * gesture sharpness  -- temperature T applied to the measured posterior,
                          P^(1/T); T=1 is the paper's posterior, larger T is a
                          more confused model;
  * posture accuracy p -- the posture posterior is replaced by one that is
                          correct with probability p and otherwise points at a
                          random other posture.

At (T=1, p=0.9284) the construction must reproduce the paper's +0.0364, which is
the check that the sweep is calibrated rather than tuned.

Run:  ./.venv/Scripts/python.exe src/stage8d_synthetic_protocol.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).parent))
import stage6b_decoder as SB

ROOT = Path("E:/cmi-detect")
ART = ROOT / "artifacts/stage6h"
OUT = ROOT / "outputs/stage8"
OUT.mkdir(exist_ok=True, parents=True)
LAM = 0.5


def decode(Pg, Po, groups, cell, ori, classes, lam=LAM):
    Lg = -np.log(np.clip(Pg, 1e-7, 1.0))
    Lo = -np.log(np.clip(Po, 1e-7, 1.0))
    K = Pg.shape[1]
    q = np.array([8 if c in SB.TARGET + ["Text on phone"] else
                  (6 if c in ["Pull air toward your face", "Wave hello",
                              "Write name in air"] else 2) for c in classes])
    p_arg = Pg.argmax(1)
    p_q = p_arg.copy()
    p_o = p_arg.copy()
    g2i = {c: i for i, c in enumerate(classes)}
    o2i = {c: i for i, c in enumerate(ori)}
    pairs = sorted({(g2i[g], o2i[o]) for (_, g, o) in cell.index})
    gs_ = np.array([g for g, _ in pairs])
    os_ = np.array([o for _, o in pairs])
    for s in np.unique(groups):
        idx = np.where(groups == s)[0]
        n = len(idx)
        cols = np.repeat(np.arange(K), q)
        r, cc = linear_sum_assignment(Lg[np.ix_(idx, np.arange(K))][:, cols])
        lab = np.empty(n, dtype=int)
        lab[r] = cols[cc]
        p_q[idx] = lab
        cols2 = np.repeat(np.arange(len(pairs)), 2)
        C = Lg[np.ix_(idx, gs_[cols2])] + lam * Lo[np.ix_(idx, os_[cols2])]
        r, cc = linear_sum_assignment(C)
        lab = np.empty(n, dtype=int)
        lab[r] = gs_[cols2][cc]
        p_o[idx] = lab
    return p_arg, p_q, p_o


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
    ori = json.load(open(ART / "orientation_meta.json"))["classes"]
    o2i = {c: i for i, c in enumerate(ori)}
    tv = np.array([o2i[o] for o in seq["orientation"]])
    cell = seq.groupby(["subject", "gesture", "orientation"], observed=True).size()

    Ts = [0.7, 1.0, 1.5, 2.5]
    ps = [0.60, 0.70, 0.80, 0.85, 0.90, 0.9284, 0.95, 0.98, 1.00]
    out = {"Ts": Ts, "ps": ps, "grid": {}}

    for T in Ts:
        Pg = np.power(np.clip(Pb, 1e-12, 1.0), 1.0 / T)
        Pg /= Pg.sum(1, keepdims=True)
        row = {}
        for p in ps:
            # corrupt by swapping in the posterior of a sequence that truly has
            # a different posture: keeps the model's soft, calibrated shape, so
            # accuracy varies without turning every error into a confident one.
            rng = np.random.default_rng(3)
            Po_p = Po.copy()
            flip = np.where(rng.random(len(tv)) >= p)[0]
            pool = {o: np.where(tv == o)[0] for o in range(4)}
            for i in flip:
                others = [o for o in range(4) if o != tv[i]]
                j = pool[others[rng.integers(0, len(others))]]
                Po_p[i] = Po[j[rng.integers(0, len(j))]]
            a, q, o = decode(Pg, Po_p, groups, cell, ori, classes)
            row[round(p, 4)] = dict(argmax=round(float(hf1(y, a)[0]), 4),
                                    quota=round(float(hf1(y, q)[0]), 4),
                                    oriot=round(float(hf1(y, o)[0]), 4))
        out["grid"][str(T)] = row
        gains = [f"{row[round(p,4)]['oriot'] - row[round(p,4)]['quota']:+.4f}" for p in ps]
        print(f"T={T:4.1f}  gain {gains}")

    print("\ncheck at the paper's operating point (T=1, p=0.9284):",
          f"{out['grid']['1.0'][0.9284]['oriot'] - out['grid']['1.0'][0.9284]['quota']:+.4f}")
    json.dump(out, open(OUT / "stage8d_synthetic.json", "w"), indent=2)
    print(f"[saved] {OUT/'stage8d_synthetic.json'}")


if __name__ == "__main__":
    main()
