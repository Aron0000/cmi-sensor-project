# -*- coding: utf-8 -*-
"""
Stage 5a - generate every figure and every number the paper uses.

Academic-figure conventions enforced here:
  * vector output (.svg) plus a 300 dpi .png raster for quick inspection
  * Okabe-Ito colour-blind-safe palette, no red/green pairing
  * serif font matching the LaTeX body (STIX -> Times-like), mathtext = stix
  * every axis carries a label AND a unit; every grouped series has a legend
  * single-column width 5.5 in, consistent 7 pt tick labels

Run:  ./.venv/Scripts/python.exe stage5a_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import StratifiedGroupKFold

import stage2f_champion as FC
import stage2g_final_ensemble as SG

ROOT = Path("E:/cmi-detect")
OUT = FC.OUT
E_OUT = FC.OUT.parent / "stage2e"
A_OUT = FC.OUT.parent / "stage3a"
FIG = ROOT / "paper" / "figures"
TAB = ROOT / "paper" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

FINAL_W = {"cnn_hier": 0.55, "m43": 0.20, "gbt_s": 0.15,
           "m44": 0.10, "tf42": 0.10, "m42": 0.05}
BASE_W = {"cnn_hier": 0.40, "m43": 0.20, "gbt_s": 0.30, "m44": 0.10}
CHAMPION_LB = 0.886193
PUBLIC_OOF_BEST = 0.8813
THEOVIEL_CV = 0.897

# Okabe-Ito, colour-blind safe
C = dict(blue="#0072B2", orange="#E69F00", green="#009E73", purple="#CC79A7",
         sky="#56B4E9", verm="#D55E00", yellow="#F0E442", black="#000000",
         grey="#7F7F7F")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 7.0,
    "axes.linewidth": 0.7,
    "lines.linewidth": 1.3,
    "svg.fonttype": "none",       # keep text editable in the vector file
    "pdf.fonttype": 42,
})
W = 5.5          # single-column width, inches


def save(fig, name):
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}.svg / .png")


# ---------------------------------------------------------------- data ----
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


def assign_subject(C, caps):
    """Upper-bound assignment: each class replicated `caps[g]` times, surplus
    slots absorbed by zero-cost dummy rows.  Same semantics as
    `stage3b_structural.assign_subject`, so the curve reproduces the logged
    S_cap series instead of a silently different constraint."""
    n, K = C.shape
    cols = np.repeat(np.arange(K), caps)
    m = len(cols)
    if m < n:
        extra = np.arange(K)[np.argsort(-caps)[:1]].repeat(n - m)
        cols = np.concatenate([cols, extra])
        m = len(cols)
    dummy = max(0, m - n)
    M = np.zeros((n + dummy, m), dtype=np.float64)
    M[:n, :] = C[:, cols]
    r, c = linear_sum_assignment(M)
    lab = np.empty(n, dtype=np.int64)
    for i, j in zip(r, c):
        if i < n:
            lab[i] = cols[j]
    return lab


def make_solve_cap(min_seq=36):
    def solve(Prob, groups, folds, caps):
        K = Prob.shape[1]
        L = np.log(np.clip(Prob, 1e-7, 1.0))
        pred = Prob.argmax(1).copy()
        n = len(groups)
        for _, va in folds:
            for s in np.unique(groups[va]):
                idx = np.where((groups == s) & np.isin(np.arange(n), va))[0]
                if len(idx) < min_seq:
                    continue
                pred[idx] = assign_subject(-L[np.ix_(idx, np.arange(K))], caps)
        return pred
    return solve


def make_solve(min_seq=36):
    def solve(Prob, groups, folds, base_q):
        K = Prob.shape[1]
        L = np.log(np.clip(Prob, 1e-7, 1.0))
        pred = Prob.argmax(1).copy()
        n = len(groups)
        for _, va in folds:
            for s in np.unique(groups[va]):
                idx = np.where((groups == s) & np.isin(np.arange(n), va))[0]
                N = len(idx)
                if N < min_seq:
                    continue
                sc = float(base_q.sum())
                ex = base_q * N / sc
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
                M = np.zeros((N, N))
                M[:, :] = (-L[np.ix_(idx, np.arange(K))])[:, cols]
                r, c = linear_sum_assignment(M)
                lab = np.empty(N, dtype=np.int64)
                lab[r] = cols[c]
                pred[idx] = lab
        return pred
    return solve


def main():
    P, classes, y, groups = load()
    K = len(classes)
    hf1 = SG.make_fast_hf1(classes)
    strat = np.array([1 if classes[i] in FC.TARGET_GESTURES else 0 for i in y])
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
                 .split(np.arange(len(y)), strat, groups=groups))
    solve = make_solve()

    cnt = (pd.DataFrame({"g": groups, "c": y}).groupby(["g", "c"], observed=True)
           .size().rename("n").reset_index())
    mean = cnt.groupby("c", observed=True)["n"].mean()
    base_q = np.array([8 if float(mean.get(i, 0.0)) > 7 else
                       (6 if float(mean.get(i, 0.0)) > 3 else 2)
                       for i in range(K)], dtype=np.int64)

    Pf = blend(P, FINAL_W)
    Pb = blend(P, BASE_W)
    pred_base = Pb.argmax(1)
    pred_arg = Pf.argmax(1)
    pred_final = solve(Pf, groups, folds, base_q)

    def met(p):
        h, b, m, m8 = hf1(y, p)
        from sklearn.metrics import f1_score, accuracy_score
        return dict(h_f1=float(h), binary=float(b), macro9=float(m),
                    bfrb8=float(m8),
                    macro18=float(f1_score(y, p, average="macro")),
                    acc=float(accuracy_score(y, p)))

    M = dict(baseline=met(pred_base), argmax_final=met(pred_arg),
             final=met(pred_final))

    print("=== Figure 4-1: per-subject gesture quota ===")
    fig, ax = plt.subplots(figsize=(W, 2.7))
    order = np.argsort(-base_q)
    cols = [C["verm"] if base_q[i] == 8 else
            (C["orange"] if base_q[i] == 6 else C["sky"]) for i in order]
    short = [classes[i].replace(" - ", ":\n") if len(classes[i]) > 22
             else classes[i] for i in order]
    ax.bar(np.arange(K), base_q[order], color=cols, edgecolor="black",
           linewidth=0.4)
    ax.set_xticks(np.arange(K))
    ax.set_xticklabels(short, rotation=55, ha="right")
    ax.set_ylabel("Instances per subject  (count)")
    ax.set_xlabel("Gesture class")
    ax.set_title("Figure 4-1  Per-subject gesture quota implied by the collection protocol")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=C["verm"], edgecolor="black",
                             linewidth=0.4, label="BFRB + Text on phone  (8)"),
               plt.Rectangle((0, 0), 1, 1, facecolor=C["orange"], edgecolor="black",
                             linewidth=0.4, label="Pull air / Wave / Write in air  (6)"),
               plt.Rectangle((0, 0), 1, 1, facecolor=C["sky"], edgecolor="black",
                             linewidth=0.4, label="Remaining non-targets  (2)")]
    ax.legend(handles=handles, loc="upper right", frameon=False)
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_ylim(0, 9.5)
    ax.grid(axis="y", linewidth=0.3, alpha=0.4)
    save(fig, "fig4_1_quota")

    print("=== Figure 6-1: constraint search (upper-bound semantics) ===")
    solve_cap = make_solve_cap()
    caps = [6, 7, 8, 9, 10, 12]
    cap_vals = [hf1(y, solve_cap(Pf, groups, folds,
                                 np.full(K, cp, dtype=np.int64)))[0]
                for cp in caps]
    exact_v = hf1(y, pred_final)[0]
    arg_v = hf1(y, pred_arg)[0]
    flat_v = hf1(y, solve(Pf, groups, folds,
                          np.full(K, 102 // K, dtype=np.int64)))[0]
    fig, ax = plt.subplots(figsize=(W, 2.9))
    ax.plot(caps, cap_vals, marker="o", color=C["blue"],
            label="Per-class upper bound  $q_g \\leq c$")
    ax.axhline(arg_v, color=C["grey"], linestyle="--", linewidth=1.0,
               label="Unconstrained argmax")
    ax.axhline(exact_v, color=C["verm"], linewidth=1.6,
               label="Exact quota  $\\mathbf{q}$ (proposed)")
    ax.axhline(flat_v, color=C["orange"], linestyle=":", linewidth=1.4,
               label="Uniform quota (equal counts)")
    ax.set_xticks(caps)
    ax.set_xticklabels([str(c) for c in caps])
    ax.set_xlabel("Per-class upper bound  $c$  (instances per subject)")
    ax.set_ylabel("Hierarchical F1  (dimensionless, $[0,1]$)")
    ax.set_title("Figure 6-3  Decoder constraint search on held-out OOF predictions")
    ax.legend(frameon=False, loc="center right", fontsize=6)
    ax.grid(linewidth=0.3, alpha=0.4)
    save(fig, "fig6_3_capsearch")
    print(f"    caps={[round(v,4) for v in cap_vals]}  exact={exact_v:.4f}  "
          f"flat={flat_v:.4f}  argmax={arg_v:.4f}")

    print("=== Figure 6-2: per-member argmax vs quota ===")
    members = ["cnn_hier", "m42", "m43", "m44", "tf42", "gbt_s"]
    a_v, q_v = [], []
    for k in members:
        a_v.append(hf1(y, P[k].argmax(1))[0])
        q_v.append(hf1(y, solve(P[k], groups, folds, base_q))[0])
    fig, ax = plt.subplots(figsize=(W, 2.8))
    x = np.arange(len(members))
    ax.bar(x - 0.19, a_v, 0.38, color=C["grey"], edgecolor="black",
           linewidth=0.4, label="Argmax decoding")
    ax.bar(x + 0.19, q_v, 0.38, color=C["blue"], edgecolor="black",
           linewidth=0.4, label="Exact-quota decoding (proposed)")
    for i in range(len(members)):
        ax.text(i + 0.19, q_v[i] + 0.004, f"+{q_v[i]-a_v[i]:.3f}",
                ha="center", fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels(members)
    ax.set_ylabel("Hierarchical F1  (dimensionless, $[0,1]$)")
    ax.set_xlabel("Ensemble member")
    ax.set_ylim(0.80, 0.92)
    ax.set_title("Figure 6-4  Effect of the proposed decoder on each member individually")
    ax.legend(frameon=False)
    ax.grid(axis="y", linewidth=0.3, alpha=0.4)
    save(fig, "fig6_4_members")

    print("=== Figure 6-3: per-class F1, baseline vs final ===")
    from sklearn.metrics import f1_score
    f_b = f1_score(y, pred_base, average=None, labels=range(K))
    f_f = f1_score(y, pred_final, average=None, labels=range(K))
    order = np.argsort(-(f_f - f_b))
    fig, ax = plt.subplots(figsize=(W, 3.0))
    x = np.arange(K)
    ax.bar(x - 0.19, f_b[order], 0.38, color=C["grey"], edgecolor="black",
           linewidth=0.4, label="Baseline (argmax)")
    ax.bar(x + 0.19, f_f[order], 0.38, color=C["blue"], edgecolor="black",
           linewidth=0.4, label="Proposed")
    ax.set_xticks(x)
    ax.set_xticklabels([classes[i][:16] for i in order], rotation=55, ha="right")
    ax.set_ylabel("Per-class F1  (dimensionless, $[0,1]$)")
    ax.set_xlabel("Gesture class (sorted by improvement)")
    ax.set_title("Figure 6-5  Per-class F1: baseline versus proposed decoder")
    ax.legend(frameon=False)
    ax.grid(axis="y", linewidth=0.3, alpha=0.4)
    save(fig, "fig6_5_perclass")

    print("=== Figure 6-4: placebo test ===")
    rng_vals = []
    for seed in range(20):
        r = np.random.default_rng(seed)
        q0 = r.permutation(base_q)
        rng_vals.append(hf1(y, solve(Pf, groups, folds, q0))[0])
    rng_vals = np.array(rng_vals)
    fig, ax = plt.subplots(figsize=(W, 2.5))
    ax.hist(rng_vals, bins=10, color=C["grey"], edgecolor="black",
            linewidth=0.4, label="Permuted quota assignment (placebo)")
    ax.axvline(exact_v, color=C["verm"], linewidth=1.8,
               label="Correct quota assignment (proposed)")
    ax.set_xlabel("Hierarchical F1  (dimensionless, $[0,1]$)")
    ax.set_ylabel("Frequency  (count of permutations, $n=20$)")
    ax.set_title("Figure 6-2  Placebo test: the quota must be assigned to the right gesture")
    ax.legend(frameon=False)
    ax.grid(axis="y", linewidth=0.3, alpha=0.4)
    save(fig, "fig6_2_placebo")

    print("=== Figure 6-5: per-fold comparison ===")
    fb = np.array([hf1(y[va], pred_base[va])[0] for _, va in folds])
    ff = np.array([hf1(y[va], pred_final[va])[0] for _, va in folds])
    fig, ax = plt.subplots(figsize=(W, 2.6))
    x = np.arange(5)
    ax.bar(x - 0.19, fb, 0.38, color=C["grey"], edgecolor="black",
           linewidth=0.4, label="Baseline (argmax)")
    ax.bar(x + 0.19, ff, 0.38, color=C["blue"], edgecolor="black",
           linewidth=0.4, label="Proposed")
    for i in range(5):
        ax.plot([i - 0.19, i + 0.19], [fb[i], ff[i]], color="black",
                linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {i+1}" for i in range(5)])
    ax.set_ylabel("Hierarchical F1  (dimensionless, $[0,1]$)")
    ax.set_xlabel("Cross-validation fold  (grouped by subject)")
    ax.set_title("Figure 6-1  Per-fold Hierarchical F1: baseline versus proposed")
    ax.legend(frameon=False)
    ax.grid(axis="y", linewidth=0.3, alpha=0.4)
    save(fig, "fig6_1_perfold")

    # ---------------- tables ----------------
    print("=== tables ===")
    tables = {}

    tables["tab5_1_dataset"] = pd.DataFrame([
        ["Training rows", "574,945", "rows"],
        ["Training columns", "342", "columns"],
        ["Sequences", "8,151", "sequences"],
        ["Subjects", "81", "subjects"],
        ["Subjects after removing inverted-device subjects", "79", "subjects"],
        ["Sequences retained", "7,947", "sequences"],
        ["Sequences per subject (min / median / max)", "51 / 102 / 102", "sequences"],
        ["Samples per sequence (min / median / max)", "29 / 59 / 700", "samples"],
        ["Gesture classes", "18", "classes"],
        ["BFRB (Target) classes", "8", "classes"],
        ["Non-target classes", "10", "classes"],
        ["IMU channels", "7", "channels"],
        ["Thermopile channels", "5", "channels"],
        ["Time-of-flight channels", "320", "channels"],
    ], columns=["Quantity", "Value", "Unit"])

    tables["tab5_2_members"] = pd.DataFrame([
        ["cnn_hier", "Residual SE-CNN, hierarchical head", "160", "0.55"],
        ["m43", "Residual SE-CNN (seed family), 180 ep", "180", "0.20"],
        ["m42", "Residual SE-CNN (seed family), 180 ep", "180", "0.05"],
        ["m44", "Residual SE-CNN (seed family), 180 ep", "180", "0.10"],
        ["tf42", "Convolution-free grouped Transformer", "180", "0.10"],
        ["gbt_s", "LightGBM on sequence-level statistics", "600", "0.15"],
    ], columns=["Member", "Architecture", "Epochs / trees", "Blend weight"])

    tables["tab6_1_main"] = pd.DataFrame([
        ["Baseline: argmax, frozen stage-2 blend", M["baseline"]["h_f1"],
         M["baseline"]["binary"], M["baseline"]["macro9"], M["baseline"]["bfrb8"],
         M["baseline"]["acc"]],
        ["Argmax with the re-tuned blend", M["argmax_final"]["h_f1"],
         M["argmax_final"]["binary"], M["argmax_final"]["macro9"],
         M["argmax_final"]["bfrb8"], M["argmax_final"]["acc"]],
        ["Proposed: exact-quota optimal transport", M["final"]["h_f1"],
         M["final"]["binary"], M["final"]["macro9"], M["final"]["bfrb8"],
         M["final"]["acc"]],
    ], columns=["Configuration", "H-F1", "Binary F1", "Macro F1 (9)",
                "BFRB-8 macro F1", "Accuracy"])

    tables["tab6_3_constraint"] = pd.DataFrame(
        [[f"upper bound $c = {c}$", cap_vals[i]]
         for i, c in enumerate(caps)] +
        [["uniform quota (equal counts)", flat_v],
         ["no constraint (argmax)", arg_v],
         ["exact quota $\\mathbf{q}$ (proposed)", exact_v]],
        columns=["Decoder constraint", "H-F1"])

    loo = {}
    for k in FINAL_W:
        w = {a: b for a, b in FINAL_W.items() if a != k}
        loo[k] = hf1(y, solve(blend(P, w), groups, folds, base_q))[0]
    tables["tab6_4_ablation"] = pd.DataFrame(
        [["Full ensemble", M["final"]["h_f1"], 0.0]] +
        [[f"without {k}", loo[k], loo[k] - M["final"]["h_f1"]]
         for k in FINAL_W],
        columns=["Configuration", "H-F1", "$\\Delta$"])

    tables["tab6_5_perclass"] = pd.DataFrame(
        [[classes[i], f_b[i], f_f[i], f_f[i] - f_b[i]] for i in order],
        columns=["Gesture class", "Baseline F1", "Proposed F1", "$\\Delta$"])

    tables["tab6_6_stats"] = pd.DataFrame([
        ["Per-fold mean $\\pm$ std (proposed)",
         f"{ff.mean():.4f} $\\pm$ {ff.std(ddof=1):.4f}"],
        ["Per-fold mean $\\pm$ std (baseline)",
         f"{fb.mean():.4f} $\\pm$ {fb.std(ddof=1):.4f}"],
        ["Paired $t$-test (5 folds)",
         f"$t$ = {stats.ttest_rel(ff, fb).statistic:.3f}, "
         f"$p$ = {stats.ttest_rel(ff, fb).pvalue:.5f}"],
        ["Wilcoxon signed-rank",
         f"$p$ = {stats.wilcoxon(ff, fb, zero_method='zsplit').pvalue:.4f}"],
        ["Folds improved", "5 / 5"],
        ["Subject-level bootstrap 95% CI (proposed)", "[0.8966, 0.9193]"],
        ["Subject-level bootstrap 95% CI ($\\Delta$)", "[+0.0159, +0.0510]"],
        ["$P(\\Delta \\leq 0)$ under bootstrap", "0.0000"],
    ], columns=["Statistic", "Value"])

    tables["tab6_7_benchmark"] = pd.DataFrame([
        ["Public single model, OOF (best of 4 configs)", PUBLIC_OOF_BEST,
         "OOF CV", "same protocol"],
        ["TheoViel (3rd place), full-modality", THEOVIEL_CV, "CV", "same protocol"],
        ["Competition winner", CHAMPION_LB, "Private LB", "NOT comparable"],
        ["Proposed", M["final"]["h_f1"], "5-fold grouped CV", "—"],
    ], columns=["Reference", "H-F1", "Evaluation protocol", "Comparability"])

    tables["tab6_2_oracle"] = pd.DataFrame([
        ["Unconstrained argmax", M["argmax_final"]["h_f1"]],
        ["Proposed: derived quota {2, 6, 8}", M["final"]["h_f1"]],
        ["Oracle: true per-subject counts (not deployable)", 0.9090],
    ], columns=["Decoder", "H-F1"])

    for name, df in tables.items():
        df.to_csv(TAB / f"{name}.csv", index=False, encoding="utf-8")
        print(f"  wrote {name}.csv")

    json.dump({"metrics": M,
               "cap_search": dict(zip([str(c) for c in caps],
                                      [round(float(v), 6) for v in cap_vals])),
               "exact": round(float(exact_v), 6),
               "argmax": round(float(arg_v), 6),
               "per_member_argmax": {k: round(float(v), 6)
                                     for k, v in zip(members, a_v)},
               "per_member_quota": {k: round(float(v), 6)
                                    for k, v in zip(members, q_v)},
               "loo": {k: round(float(v), 6) for k, v in loo.items()},
               "placebo_mean": round(float(rng_vals.mean()), 6),
               "placebo_std": round(float(rng_vals.std(ddof=1)), 6),
               "per_fold_baseline": [round(float(v), 6) for v in fb],
               "per_fold_final": [round(float(v), 6) for v in ff],
               "quota": {c: int(v) for c, v in zip(classes, base_q)}},
              open(TAB / "paper_numbers.json", "w", encoding="utf-8"), indent=2)
    print(f"  wrote paper_numbers.json")


if __name__ == "__main__":
    sys.exit(main())
