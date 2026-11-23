# -*- coding: utf-8 -*-
"""
Stage 2g - final ensemble: A6 multi-member + fold the stage-2e S-level GBT in.

Members
  *a8_s42 / a8_s43 / a8_s44 : stage2f_champion.py, batch 128, A1 BFRB-8 head,
        hierarchical loss, seeds 42/43/44 (fold split identical, seed=42)
  *public_cnn / cnn_hier: the two stage-2c CNNs
  *gbt_s                : the S-level LightGBM from stage2e_slevel.py

Reports: individual members, equal-weight and searched-weight blends, per-fold
spread, IMU-only branch, and the distance to the public method (0.8813) and to
the Kaggle winner (0.886193).

Run:  ./.venv/Scripts/python.exe stage2g_final_ensemble.py
"""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path("E:/cmi-detect")
S1 = ROOT / "outputs/stage1"
S2 = ROOT / "outputs/stage2"
S2C = ROOT / "outputs/stage2c"
S2E = ROOT / "outputs/stage2e"
OUT = ROOT / "outputs/stage2g"
OUT.mkdir(parents=True, exist_ok=True)

BAD_SUBJECTS = ["SUBJ_045235", "SUBJ_019262"]
TARGET_GESTURES = [
    "Above ear - pull hair", "Cheek - pinch skin", "Eyebrow - pull hair",
    "Eyelash - pull hair", "Forehead - pull hairline", "Forehead - scratch",
    "Neck - pinch skin", "Neck - scratch",
]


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
        return (0.5 * f_bin + 0.5 * float(f1s.mean()), float(f_bin),
                float(f1s.mean()), float(f1s[:8].mean()))
    return hf1


def main():
    classes = json.load(open(S2C / "public_cnn_classes.json", encoding="utf-8"))
    hf1 = make_fast_hf1(classes)
    y = np.load(S2C / "public_cnn_y.npy")
    groups = np.load(S2C / "public_cnn_groups.npy", allow_pickle=True).astype(str)
    N, K = len(y), len(classes)

    P = {}
    for tag, path in [("cnn_public", S2C / "public_cnn_oof_full.npy"),
                      ("cnn_hier", S2C / "cnn_hier_oof_full.npy")]:
        P[tag] = np.load(path)
    for s in [42, 43, 44]:
        f = S2C / f"a8_s{s}_oof_full.npy"
        if f.exists():
            P[f"a8_s{s}"] = np.load(f)
        f2 = S2C / f"m{s}_oof_full.npy"
        if f2.exists():
            P[f"m{s}"] = np.load(f2)
    import pandas as pd
    keep = (~pd.read_csv(S1 / "train_sequence_index.csv")["subject"]
            .astype(str).isin(BAD_SUBJECTS)).to_numpy()
    P["gbt_old"] = np.load(S2 / "oof_proba.npy")[keep]
    P["gbt_s"] = np.load(S2E / "gbt_slevel_oof.npy")

    Pi = {}
    for s in [42, 43, 44]:
        for pref in ["a8_s", "m"]:
            f = S2C / f"{pref}{s}_oof_imu.npy"
            if f.exists():
                Pi[f"{pref}{s}"] = np.load(f)
                break

    rows = []

    def rep(tag, M):
        h, b, m9, b8 = hf1(y, M.argmax(1))
        m18 = f1_score(y, M.argmax(1), average="macro")
        acc = accuracy_score(y, M.argmax(1))
        rows.append(dict(model=tag, h_f1=round(float(h), 4),
                         binary_f1=round(float(b), 4),
                         macro_f1_9class=round(float(m9), 4),
                         macro_f1_18class=round(float(m18), 4),
                         bfrb8_macro_f1=round(float(b8), 4),
                         accuracy=round(float(acc), 4)))
        print(f"{tag:44s} H-F1={h:.4f}  bin={b:.4f}  macro9={m9:.4f}  "
              f"macro18={m18:.4f}  bfrb8={b8:.4f}  acc={acc:.4f}")
        return float(h)

    print("=== members ===")
    for k in P:
        rep(k, P[k])

    a8 = [k for k in P if k.startswith("a8_s") or (k.startswith("m") and k[1:].isdigit())]
    if a8:
        M = sum(P[k] for k in a8) / len(a8)
        rep(f"mean({','.join(a8)})  [A6 seed ensemble]", M)

    keys = list(P)
    print("\n=== weight search over all members ===")
    best = (-1.0, None)
    step = 0.1
    grid = np.arange(0, 1.0 + 1e-9, step)
    for w in itertools.product(grid, repeat=len(keys)):
        if abs(sum(w) - 1.0) > 1e-6:
            continue
        M = sum(wi * P[k] for wi, k in zip(w, keys) if wi > 0)
        h, *_ = hf1(y, M.argmax(1))
        if h > best[0]:
            best = (h, w)
    hw, w = best
    print("best weights: " + ", ".join(f"{k}={wi:.1f}" for k, wi in zip(keys, w) if wi > 0))
    Mbest = sum(wi * P[k] for wi, k in zip(w, keys) if wi > 0)
    rep(f"tuned blend {tuple(round(float(x),1) for x in w if x>0)}", Mbest)

    # equal weight over everything
    Meq = sum(P[k] for k in keys) / len(keys)
    rep(f"equal weight over all {len(keys)} members", Meq)

    # A6 only + gbt_s
    if a8:
        M2 = 0.85 * sum(P[k] for k in a8) / len(a8) + 0.15 * P["gbt_s"]
        rep("A6 seed-mean + 0.15*gbt_s", M2)

    # ---- per-fold spread ---------------------------------------------------
    strat = np.array([1 if c in TARGET_GESTURES else 0 for c in classes])
    strat = np.array([strat[i] for i in y])
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(np.arange(N), strat, groups=groups))
    print("\n=== per-fold H-F1 ===")
    for tag, M in [("tuned blend", Mbest)] + ([("A6 mean", sum(P[k] for k in a8) / len(a8))] if a8 else []):
        fh = [round(float(hf1(y[va], M[va].argmax(1))[0]), 4) for _, va in splits]
        print(f"  {tag:20s} {fh}  mean={np.mean(fh):.4f} +/- {np.std(fh):.4f}")

    # ---- IMU-only branch ---------------------------------------------------
    if Pi:
        Mi = sum(Pi[k] for k in Pi) / len(Pi)
        pred_i = Mi.argmax(1)
        h, b, m9, b8 = hf1(y, pred_i)
        print(f"\n[IMU-only] A6 seed-mean  H-F1={h:.4f} (bin={b:.4f}, macro9={m9:.4f})")
        rows.append(dict(model="A6 seed-mean IMU-only", h_f1=round(float(h), 4),
                         binary_f1=round(float(b), 4),
                         macro_f1_9class=round(float(m9), 4),
                         macro_f1_18class=round(float(f1_score(y, pred_i, average="macro")), 4),
                         bfrb8_macro_f1=round(float(b8), 4),
                         accuracy=round(float(accuracy_score(y, pred_i)), 4)))
        np.save(OUT / "imu_a6_mean.npy", Mi)

    # ---- gap to references -------------------------------------------------
    print("\n=== gap to references ===")
    for name, ref in [("public lower bound", 0.8785), ("public upper bound", 0.8813),
                      ("Kaggle winner", 0.886193)]:
        print(f"  vs {name:20s} {ref:.6f}: {hw - ref:+.4f}")

    pd.DataFrame(rows).to_csv(OUT / "final_comparison.csv", index=False)
    json.dump(dict(rows=rows, weights={k: float(x) for k, x in zip(keys, w)},
                   tuned_h_f1=round(float(hw), 4)), open(OUT / "final_metrics.json", "w"),
              indent=2)
    np.save(OUT / "ensemble_best_oof.npy", Mbest)
    print("\n[saved] outputs/stage2g/")


if __name__ == "__main__":
    main()