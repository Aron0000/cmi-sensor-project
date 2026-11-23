# -*- coding: utf-8 -*-
"""
Stage 6e - confirmation of the final configuration.

Unlike 6d (coordinate ascent performed in place, i.e. on the very folds it is
scored on), this script performs a *joint nested* selection of the two tuning
knobs -- the ensemble weight vector and the orientation-fusion strength
lambda -- and reports the resulting held-out estimate as the headline number.

Protocol
--------
For each outer fold v:
    * candidate set  C = {w_old, w_new} x {0.25, 0.5, 0.75, 1.0, 1.5, 2.0}
    * every candidate is decoded over the whole data set (each row is always
      predicted from its own inner-fold quotas, so no row ever sees itself),
      scored on the four TRAIN folds of v, and the argmax candidate is applied
      to the held-out fold.
The reported H-F1 is therefore honest: no candidate ever saw the fold it is
finally scored on.

Run:  ./.venv/Scripts/python.exe stage6e_confirm.py
"""
import json
import time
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
LAMS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]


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

    w_old = dict(SB.W)
    w_new = json.load(open(S6 / "stage6d_final.json"))["final_weights"]
    w_new = {k: float(v) for k, v in w_new.items()}

    Pb = {"old": blend(P, w_old), "new": blend(P, w_new)}

    # ---------------- one decode per candidate --------------------------
    t0 = time.time()
    cand = {}
    for wn, Pm in Pb.items():
        for lam in LAMS:
            cand[(wn, lam)] = SB.dec_joint(Pm, Po, groups, folds, cell,
                                           ori_classes, lam, classes=classes)
    t_dec = (time.time() - t0) / max(len(cand), 1)

    # ---------------- joint nested selection ---------------------------
    picks, pred_nested = [], np.zeros(len(y), dtype=np.int64)
    for tr, va in folds:
        best = (-1.0, None, None)
        for key, p in cand.items():
            v = hf1(y[tr], p[tr])[0]
            if v > best[0]:
                best = (v, key, p)
        picks.append(best[1])
        pred_nested[va] = best[2][va]
        print(f"  fold pick: w={best[1][0]:3s} lambda={best[1][1]:<5} "
              f"(train H-F1 {best[0]:.6f})")
    h_nested = hf1(y, pred_nested)[0]

    # ---------------- reference decoders on the SAME posterior ----------
    qvec = np.array([8 if c in TARGET + ["Text on phone"] else
                     (6 if c in ["Pull air toward your face", "Wave hello",
                                 "Write name in air"] else 2) for c in classes])
    ref = {
        "argmax(new w)": SB.dec_argmax(Pb["new"]),
        "Quota-OT(new w)": SB.dec_gesture_quota(Pb["new"], groups, folds, qvec),
        "Quota-OT(old w, published)": SB.dec_gesture_quota(Pb["old"], groups, folds, qvec),
        "OriOT lambda=1 (new w, in place)": cand[("new", 1.0)],
        "OriOT joint-nested": pred_nested,
    }
    print(f"\n=== headline (all rows are out-of-fold) ===")
    head = {}
    for k, p in ref.items():
        h, b, m, b8 = hf1(y, p)
        a = accuracy_score(y, p)
        head[k] = dict(h_f1=round(float(h), 6), binary=round(float(b), 4),
                       macro9=round(float(m), 4), bfrb8=round(float(b8), 4),
                       acc=round(float(a), 4))
        print(f"  {k:34s} H-F1={h:.6f} bin={b:.4f} macro9={m:.4f} "
              f"bfrb8={b8:.4f} acc={a:.4f}")

    # ---------------- oracle orientation --------------------------------
    o_true = seq["orientation"].astype(str).values
    oi = {c: i for i, c in enumerate(ori_classes)}
    Po_true = np.zeros((len(y), len(ori_classes)))
    Po_true[np.arange(len(y)), [oi[o] for o in o_true]] = 1.0
    p_or = SB.dec_joint(Pb["new"], Po_true, groups, folds, cell, ori_classes,
                        1.0, classes=classes)
    h_or = hf1(y, p_or)[0]
    print(f"\n  [oracle orientation] H-F1={h_or:.6f}  "
          f"(gap to joint-nested {h_or - h_nested:+.6f})")
    head["OriOT oracle orientation"] = dict(h_f1=round(float(h_or), 6))

    # ---------------- per-class on the SAME posterior -------------------
    per_class = {}
    for i, c in enumerate(classes):
        per_class[c] = dict(
            argmax=round(float(f1_score((y == i).astype(int),
                                        (ref["argmax(new w)"] == i).astype(int),
                                        zero_division=0)), 4),
            quota_ot=round(float(f1_score((y == i).astype(int),
                                          (ref["Quota-OT(new w)"] == i).astype(int),
                                          zero_division=0)), 4),
            oriot=round(float(f1_score((y == i).astype(int),
                                       (pred_nested == i).astype(int),
                                       zero_division=0)), 4),
            n=int((y == i).sum()))
    print(f"\n=== per-class F1 (identical posterior, decoder only) ===")
    print(f"  {'gesture':44s} {'argmax':>7} {'QuotaOT':>8} {'OriOT':>7} {'delta':>7}")
    for c, v in per_class.items():
        print(f"  {c:44s} {v['argmax']:7.4f} {v['quota_ot']:8.4f} "
              f"{v['oriot']:7.4f} {v['oriot'] - v['quota_ot']:+7.4f}")

    # ---------------- count fidelity -------------------------------------
    def l1(p):
        tot = 0.0
        for s in np.unique(groups):
            m = groups == s
            a = np.bincount(y[m], minlength=len(classes))
            b = np.bincount(p[m], minlength=len(classes))
            tot += np.abs(a - b).sum() / m.sum()
        return tot / np.unique(groups).size
    print(f"\n=== per-subject count L1 (lower is better) ===")
    cnt = {}
    for k in ["argmax(new w)", "Quota-OT(new w)", "OriOT joint-nested"]:
        cnt[k] = round(float(l1(ref[k])), 4)
        print(f"  {k:22s} {cnt[k]:.4f}")

    out = dict(
        weights=dict(old={k: float(v) for k, v in w_old.items()},
                     new=w_new),
        fold_picks=[{"weights": k[0], "lambda": k[1]} for k in picks],
        headline=head,
        per_class=per_class,
        count_L1=cnt,
        decode_seconds_per_candidate=round(float(t_dec), 4),
        n_sequences=int(len(y)), n_subjects=int(np.unique(groups).size))
    json.dump(out, open(S6 / "stage6e_confirm.json", "w"), indent=2)
    np.save(S6 / "stage6e_nested_pred.npy", pred_nested)
    print(f"\n[JOINT-NESTED H-F1] {h_nested:.6f}")
    print(f"[saved] {S6/'stage6e_confirm.json'}")


if __name__ == "__main__":
    main()
