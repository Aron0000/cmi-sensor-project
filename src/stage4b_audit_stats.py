# -*- coding: utf-8 -*-
"""
Stage 4b - credibility audit, part 2: LEAKAGE, SIGNIFICANCE, PLACEBO.

  T1  nested-scope fix.  stage3g V2 picks the weights with
      `score(w, rows_idx=tr)` -> `hf1(y, pred)` over the WHOLE array, so the
      held-out fold's own argmax predictions leak into the selection.  Redo it
      with `hf1(y[tr], pred[tr])`.  If the number does not move, the bug is
      harmless; if it moves, the reported 0.9079 is optimistic.

  T2  paired fold-level test, baseline(argmax, frozen stage2g weights) vs final.

  T3  subject-level bootstrap CI (subjects are the independent unit).

  T4  PLACEBO: rebuild the decoder with randomly permuted subject IDs.  A real
      structural prior must collapse under permutation; if it does not, the
      gain is a generic regulariser, not structure.

  T5  quota-sensitivity: perturb the {2,6,8} rule and see how sharp it is.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import StratifiedGroupKFold

import stage2f_champion as FC
import stage2g_final_ensemble as SG

OUT = FC.OUT
E_OUT = FC.OUT.parent / "stage2e"
A_OUT = FC.OUT.parent / "stage3a"
CACHE = OUT.parent / "stage1" / "train_cache.parquet"

FINAL_W = {"cnn_hier": 0.55, "m43": 0.20, "gbt_s": 0.15,
           "m44": 0.10, "tf42": 0.10, "m42": 0.05}
BASE_W = {"cnn_hier": 0.40, "m43": 0.20, "gbt_s": 0.30, "m44": 0.10}


def load():
    src = {"cnn_hier": OUT / "cnn_hier_oof_full.npy",
           "cnn_public": OUT / "public_cnn_oof_full.npy",
           "m42": OUT / "m42_oof_full.npy", "m43": OUT / "m43_oof_full.npy",
           "m44": OUT / "m44_oof_full.npy", "tf42": OUT / "tf42_oof_full.npy",
           "gbt_s": E_OUT / "gbt_slevel_oof.npy"}
    P = {k: np.load(f) for k, f in src.items() if f.exists()}
    classes = json.load(open(OUT / "tf42_classes.json"))
    y = np.load(OUT / "tf42_y.npy")
    groups = np.load(OUT / "tf42_groups.npy", allow_pickle=True).astype(str)
    return P, classes, y, groups


def blend(P, ws):
    tot = sum(ws.values())
    out = np.zeros_like(next(iter(P.values())))
    for k, w in ws.items():
        if w:
            out += w * P[k]
    return out / tot


def solve(Prob, groups, folds, base_q, grp_override=None, min_seq=36):
    K = Prob.shape[1]
    L = np.log(np.clip(Prob, 1e-7, 1.0))
    pred = Prob.argmax(1).copy()
    g = groups if grp_override is None else grp_override
    for _, va in folds:
        for s in np.unique(g[va]):
            idx = np.where((g == s) & np.isin(np.arange(len(g)), va))[0]
            N = len(idx)
            if N < min_seq or int(base_q.sum()) < 18:
                continue
            q = FC.scale_quota(base_q, N) if hasattr(FC, "scale_quota") else None
            if q is None:
                s_ = float(base_q.sum())
                ex = base_q * N / s_
                q = np.floor(ex).astype(np.int64)
                rem = N - int(q.sum())
                if rem > 0:
                    for i in np.argsort(-(ex - q))[:rem]:
                        q[i] += 1
            if int(q.sum()) != N:
                q[0] += N - int(q.sum())
            cols = np.repeat(np.arange(K), q)
            if len(cols) != N:
                continue
            C = -L[np.ix_(idx, np.arange(K))]
            M = np.zeros((N, N))
            M[:, :] = C[:, cols]
            r, c = linear_sum_assignment(M)
            lab = np.empty(N, dtype=np.int64)
            lab[r] = cols[c]
            pred[idx] = lab
    return pred


def main():
    P, classes, y, groups = load()
    K = len(classes)
    hf1 = SG.make_fast_hf1(classes)
    strat = np.array([1 if classes[i] in FC.TARGET_GESTURES else 0 for i in y])
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(sgkf.split(np.arange(len(y)), strat, groups=groups))

    df = pd.read_parquet(CACHE)
    meta = df.groupby("sequence_id", observed=True).agg(
        subject=("subject", "first"), gesture=("gesture", "first")).reset_index()
    meta = meta.loc[~meta["subject"].isin(FC.BAD_SUBJECTS).values].reset_index(drop=True)
    z = np.load(OUT / "chan_clean.npz", allow_pickle=True)
    meta = meta.set_index("sequence_id").loc[list(z["ids"])].reset_index()

    cnt = meta.groupby(["subject", "gesture"], observed=True).size().rename(
        "cnt").reset_index()
    mean = cnt.groupby("gesture", observed=True)["cnt"].mean()
    base_q = np.array([8 if mean.get(c, 0) > 7 else (6 if mean.get(c, 0) > 3 else 2)
                       for c in classes], dtype=np.int64)
    print(f"quota sum={base_q.sum()}  vector={base_q.tolist()}")

    res = {}

    # ---------------- T1 nested-scope fix -------------------------------
    print("\n=== T1 nested selection, scored ONLY on the training folds ===")
    alt = [dict(FINAL_W),
           {"cnn_hier": 0.55, "m43": 0.20, "m44": 0.10, "gbt_s": 0.15},
           {"cnn_hier": 0.50, "m43": 0.20, "m44": 0.10, "gbt_s": 0.10,
            "m42": 0.05, "tf42": 0.05},
           {k: 1.0 for k in P}]
    alt = [w for w in alt if all(k in P for k in w)]

    for tag, scoped in [("T1_old_fullarray", False), ("T1_new_foldlocal", True)]:
        pred = np.zeros(len(y), dtype=np.int64)
        picks = []
        for f, (tr, va) in enumerate(folds):
            best_v, bw = -1.0, None
            for w in alt:
                Pr = blend(P, w)
                pr = solve(Pr, groups, folds, base_q)
                v = hf1(y, pr)[0] if not scoped else hf1(y[tr], pr[tr])[0]
                if v > best_v:
                    best_v, bw = v, w
            Pr = blend(P, bw)
            pr = solve(Pr, groups, folds, base_q)
            pred[va] = pr[va]
            picks.append(tuple(sorted((k, round(x, 2)) for k, x in bw.items() if x > 0)))
        h = hf1(y, pred)[0]
        fs = [hf1(y[va], pred[va])[0] for _, va in folds]
        print(f"  {tag}: H-F1={h:.6f}  folds={[round(v,4) for v in fs]}")
        print(f"      distinct picks across folds = {len(set(picks))}")
        res[tag] = dict(h_f1=round(float(h), 6),
                        per_fold=[round(float(v), 6) for v in fs],
                        distinct_picks=int(len(set(picks))))

    # ---------------- T2 paired fold test -------------------------------
    print("\n=== T2 paired fold-level test (final vs baselines) ===")
    Pb = blend(P, BASE_W)
    base_pred = Pb.argmax(1)
    Pf = blend(P, FINAL_W)
    final_pred = solve(Pf, groups, folds, base_q)
    argmax_fw = Pf.argmax(1)

    def folds_of(p):
        return np.array([hf1(y[va], p[va])[0] for _, va in folds])

    fb, ff, fa = folds_of(base_pred), folds_of(final_pred), folds_of(argmax_fw)
    print(f"  baseline(argmax, frozen w) folds={np.round(fb,4)}  mean={fb.mean():.4f}")
    print(f"  argmax(final weights)      folds={np.round(fa,4)}  mean={fa.mean():.4f}")
    print(f"  final(exact quota)         folds={np.round(ff,4)}  mean={ff.mean():.4f}")
    d1 = ff - fb
    d2 = ff - fa
    print(f"  per-fold delta vs baseline = {np.round(d1,4)}  mean={d1.mean():+.4f}")
    print(f"  per-fold delta vs argmax   = {np.round(d2,4)}  mean={d2.mean():+.4f}")
    t1 = stats.ttest_rel(ff, fb)
    t2 = stats.ttest_rel(ff, fa)
    w1 = stats.wilcoxon(ff, fb, zero_method="zsplit")
    w2 = stats.wilcoxon(ff, fa, zero_method="zsplit")
    print(f"  vs baseline: paired t={t1.statistic:.3f} p={t1.pvalue:.5f} | "
          f"wilcoxon p={w1.pvalue:.5f}")
    print(f"  vs argmax  : paired t={t2.statistic:.3f} p={t2.pvalue:.5f} | "
          f"wilcoxon p={w2.pvalue:.5f}")
    res["T2"] = dict(baseline_folds=[round(float(v), 6) for v in fb],
                     argmax_final_folds=[round(float(v), 6) for v in fa],
                     final_folds=[round(float(v), 6) for v in ff],
                     delta_vs_baseline=[round(float(v), 6) for v in d1],
                     delta_vs_argmax=[round(float(v), 6) for v in d2],
                     t_vs_baseline=[float(t1.statistic), float(t1.pvalue)],
                     wilcoxon_vs_baseline=float(w1.pvalue),
                     t_vs_argmax=[float(t2.statistic), float(t2.pvalue)],
                     wilcoxon_vs_argmax=float(w2.pvalue))

    # ---------------- T3 subject-level bootstrap ------------------------
    print("\n=== T3 subject-level bootstrap (2000 reps) ===")
    rng = np.random.default_rng(0)
    subs = np.unique(groups)
    idx_by_sub = {s: np.where(groups == s)[0] for s in subs}
    n = len(y)

    def boot(pred, reps=2000):
        vals = np.empty(reps)
        for b in range(reps):
            pick = rng.choice(subs, size=len(subs), replace=True)
            rows = np.concatenate([idx_by_sub[s] for s in pick])
            vals[b] = hf1(y[rows], pred[rows])[0]
        return vals

    vb = boot(base_pred)
    vf = boot(final_pred)
    print(f"  baseline : {vb.mean():.4f}  95% CI [{np.percentile(vb,2.5):.4f}, "
          f"{np.percentile(vb,97.5):.4f}]")
    print(f"  final    : {vf.mean():.4f}  95% CI [{np.percentile(vf,2.5):.4f}, "
          f"{np.percentile(vf,97.5):.4f}]")
    d = boot(final_pred) - boot(base_pred)
    print(f"  delta    : {d.mean():+.4f}  95% CI [{np.percentile(d,2.5):+.4f}, "
          f"{np.percentile(d,97.5):+.4f}]  P(delta<=0)={float((d<=0).mean()):.4f}")
    res["T3"] = dict(final_ci=[round(float(np.percentile(vf, 2.5)), 4),
                               round(float(np.percentile(vf, 97.5)), 4)],
                     baseline_ci=[round(float(np.percentile(vb, 2.5)), 4),
                                  round(float(np.percentile(vb, 97.5)), 4)],
                     delta_ci=[round(float(np.percentile(d, 2.5)), 4),
                               round(float(np.percentile(d, 97.5)), 4)],
                     p_delta_le_0=round(float((d <= 0).mean()), 4))

    # ---------------- T4 placebo: permuted subject IDs -------------------
    print("\n=== T4 placebo: random subject-ID permutation ===")
    vals = []
    for seed in range(10):
        r = np.random.default_rng(seed)
        perm = r.permutation(subs)
        mapping = dict(zip(subs, perm))
        g2 = np.array([mapping[s] for s in groups])
        p = solve(Pf, g2, folds, base_q)
        vals.append(hf1(y, p)[0])
        print(f"  perm {seed}: H-F1={vals[-1]:.4f}")
    vals = np.array(vals)
    print(f"  placebo mean={vals.mean():.4f} sd={vals.std():.4f} "
          f"| real={hf1(y, final_pred)[0]:.4f} "
          f"| gap={hf1(y, final_pred)[0]-vals.mean():+.4f}")
    res["T4"] = dict(placebo_mean=round(float(vals.mean()), 4),
                     placebo_sd=round(float(vals.std()), 4),
                     real=round(float(hf1(y, final_pred)[0]), 4),
                     gap=round(float(hf1(y, final_pred)[0] - vals.mean()), 4))

    # ---------------- T5 quota sensitivity ------------------------------
    print("\n=== T5 sensitivity of the {2,6,8} rule ===")
    sens = {}
    for tag, q in [("exact_2_6_8", base_q),
                   ("all_flat_102/K", np.full(K, 102 // K, dtype=np.int64)),
                   ("swap_8_to_6", np.where(base_q == 8, 6, base_q)),
                   ("swap_2_to_4", np.where(base_q == 2, 4, base_q)),
                   ("+1_on_BFRB", np.where(base_q == 8, 9, base_q))]:
        p = solve(Pf, groups, folds, q)
        v = hf1(y, p)[0]
        sens[tag] = round(float(v), 4)
        print(f"  {tag:16s} sum={int(q.sum()):4d}  H-F1={v:.4f}")
    res["T5"] = sens

    json.dump(res, open(A_OUT / "audit_stats.json", "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    print(f"\n[written] {A_OUT / 'audit_stats.json'}")


if __name__ == "__main__":
    sys.exit(main())
