# -*- coding: utf-8 -*-
"""
Stage 6d - final configuration for the orientation-aware decoder.

  1. re-optimise the ensemble blend weights UNDER the new decoder (coordinate
     ascent, then verified nestedly);
  2. leave-one-member-out ablation;
  3. per-class F1;
  4. write the final artefact bundle used by the paper.

Run:  ./.venv/Scripts/python.exe stage6d_final.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

import stage6b_decoder as SB

ROOT = Path("E:/cmi-detect")
S2C = ROOT / "outputs/stage2c"
S2E = ROOT / "outputs/stage2e"
S6 = ROOT / "outputs/stage6"
TARGET = SB.TARGET
MEMBERS = ["cnn_hier", "m43", "m44", "m42", "tf42", "gbt_s"]
SRC = {k: S2C / f"{k}_oof_full.npy" for k in MEMBERS}
SRC["gbt_s"] = S2E / "gbt_slevel_oof.npy"


def load():
    classes = json.load(open(S2C / "tf42_classes.json"))
    y = np.load(S2C / "tf42_y.npy")
    groups = np.load(S2C / "tf42_groups.npy", allow_pickle=True).astype(str)
    P = {k: np.load(f) for k, f in SRC.items()}
    ometa = json.load(open(S6 / "orientation_meta.json"))
    Po_full = np.load(S6 / "orientation_oof_proba.npy")
    ids = list(np.load(S2C / "chan_clean.npz", allow_pickle=True)["ids"])
    pos = {s: i for i, s in enumerate(ometa["seq_ids"])}
    Po = Po_full[[pos[i] for i in ids]]
    return classes, y, groups, P, Po, ometa["classes"], ids


def blend(P, ws):
    tot = sum(ws.values())
    out = np.zeros_like(next(iter(P.values())))
    for k, w in ws.items():
        if w:
            out += w * P[k]
    return out / max(tot, 1e-9)


def main():
    classes, y, groups, P, Po, ori_classes, ids = load()
    hf1 = SB.make_hf1(classes)
    df = pd.read_parquet(ROOT / "outputs/stage1/train_cache.parquet")
    df = df[~df["subject"].astype(str).isin(SB.BAD)]
    seq = df.groupby("sequence_id", observed=True).agg(
        subject=("subject", "first"), gesture=("gesture", "first"),
        orientation=("orientation", "first")).reset_index()
    seq = seq.set_index("sequence_id").loc[ids].reset_index()
    cell = seq.assign(subject=groups).groupby(
        ["subject", "gesture", "orientation"], observed=True).size()
    strat = np.array([1 if classes[i] in TARGET else 0 for i in y])
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42)
                 .split(np.arange(len(y)), strat, groups=groups))
    LAM = 1.0

    def decode(ws, on_folds=None, rows_idx=None):
        Pb = blend(P, ws)
        fl = folds if on_folds is None else on_folds
        p = SB.dec_joint(Pb, Po, groups, fl, cell, ori_classes, LAM,
                         classes=classes)
        return p, hf1(y, p)[0]

    ws = dict(SB.W)
    base_p, base = decode(ws)
    print(f"[start weights] {ws} -> {base:.6f}")

    print("\n=== coordinate ascent (in-place) ===")
    for r in range(3):
        improved = False
        for k in MEMBERS:
            cur = ws[k]
            for d in (+0.05, -0.05):
                trial = dict(ws); trial[k] = max(0.0, round(cur + d, 3))
                if sum(trial.values()) <= 0:
                    continue
                _, v = decode(trial)
                if v > base + 1e-9:
                    print(f"  r{r} {k} {cur:.2f}->{trial[k]:.2f}  {v:.6f}")
                    base, ws = v, trial
                    improved = True
        if not improved:
            break
    print(f"[tuned in-place] {ws} -> {base:.6f}")

    # nested check: pick between the old and the new weight vector per fold
    print("\n=== nested verification of the weight change ===")
    alts = [dict(SB.W), dict(ws)]
    picks, pred_nested = [], np.zeros(len(y), dtype=np.int64)
    for tr, va in folds:
        best = (-1, None, None)
        for w in alts:
            p, _ = decode(w, rows_idx=tr)
            v = hf1(y[tr], p[tr])[0]
            if v > best[0]:
                best = (v, w, p)
        picks.append(best[1])
        pred_nested[va] = best[2][va]
    h_nested = hf1(y, pred_nested)[0]
    print(f"  nested H-F1 = {h_nested:.6f}  (in-place {base:.6f})")
    same = all(p == alts[1] for p in picks)
    print(f"  new weights picked in {sum(1 for p in picks if p == alts[1])}/5 folds")

    final_w = ws if h_nested >= base - 1e-9 else dict(SB.W)
    final_p = base_p if final_w == dict(SB.W) else decode(final_w)[0]
    print(f"[final weights] {final_w}")

    # ---------------- leave-one-member-out --------------------------------
    print("\n=== leave-one-member-out ===")
    loo = {"full": hf1(y, final_p)[0]}
    for k in MEMBERS:
        w2 = {a: b for a, b in final_w.items() if a != k}
        if sum(w2.values()) <= 0:
            continue
        _, v = decode(w2)
        loo[k] = v
        print(f"  without {k:10s} {v:.6f}  ({v - loo['full']:+.4f})")

    # ---------------- per-class -------------------------------------------
    qvec = np.array([8 if c in TARGET + ["Text on phone"] else
                     (6 if c in ["Pull air toward your face", "Wave hello",
                                 "Write name in air"] else 2) for c in classes])
    p_qot = SB.dec_gesture_quota(blend(P, dict(SB.W)), groups, folds, qvec)
    p_base = SB.dec_gesture_quota(blend(P, dict(SB.W)), groups, folds, qvec)
    per_class = {}
    for i, c in enumerate(classes):
        per_class[c] = dict(
            argmax=round(float(f1_score((y == i).astype(int),
                                        (SB.dec_argmax(blend(P, dict(SB.W))) == i).astype(int),
                                        zero_division=0)), 4),
            quota_ot=round(float(f1_score((y == i).astype(int),
                                           (p_qot == i).astype(int), zero_division=0)), 4),
            oriot=round(float(f1_score((y == i).astype(int),
                                       (final_p == i).astype(int), zero_division=0)), 4))
    print("\n=== per-class F1 (argmax / Quota-OT / OriOT) ===")
    for c, v in sorted(per_class.items(), key=lambda kv: -(kv[1]["oriot"] - kv[1]["quota_ot"])):
        print(f"  {c:44s} {v['argmax']:.4f} {v['quota_ot']:.4f} {v['oriot']:.4f}"
              f"   {v['oriot'] - v['quota_ot']:+.4f}")

    h, b, m, b8 = hf1(y, final_p)
    out = dict(
        final_weights={k: float(v) for k, v in final_w.items()},
        lambda_=LAM,
        final=dict(h_f1=round(float(h), 6), binary=round(float(b), 4),
                   macro9=round(float(m), 4), bfrb8=round(float(b8), 4),
                   acc=round(float(accuracy_score(y, final_p)), 4)),
        tuned_in_place=round(float(base), 6),
        nested=round(float(h_nested), 6),
        loo={k: round(float(v), 6) for k, v in loo.items()},
        per_class=per_class)
    np.save(S6 / "stage6d_final_pred.npy", final_p)
    json.dump(out, open(S6 / "stage6d_final.json", "w"), indent=2)
    print(f"\n[FINAL] H-F1={h:.6f} binary={b:.4f} macro9={m:.4f} "
          f"bfrb8={b8:.4f} acc={accuracy_score(y, final_p):.4f}")
    print(f"[saved] {S6}")


if __name__ == "__main__":
    main()
