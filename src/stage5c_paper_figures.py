# -*- coding: utf-8 -*-
"""
Stage 5c - redraw every paper figure to a single ICLR-compliant house style,
and add the three figures the review identified as missing:
  * an overview / pipeline schematic of the method
  * a sensor time-series schematic (IMU / thermopile / ToF, with missingness)
  * a quota-perturbation robustness curve

House style (from the retrieved ICLR guidance):
  - ICLR is single column; text width = 5.5 in
  - body font Times -> figure font must be serif/Times, sizes 7-9 pt at final size
  - vector output: PDF with embedded TrueType (pdf.fonttype = 42) + SVG
  - Okabe-Ito colour-blind-safe palette; at most 3-4 hues in a data figure
  - series additionally distinguished by line style / marker, not colour alone
  - no top/right spines; hairline grid

Run:  ./.venv/Scripts/python.exe stage5c_paper_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpat
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score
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

FINAL_W = {"cnn_hier": 0.55, "m43": 0.20, "gbt_s": 0.15,
           "m44": 0.10, "tf42": 0.10, "m42": 0.05}
BASE_W = {"cnn_hier": 0.40, "m43": 0.20, "gbt_s": 0.30, "m44": 0.10}

# ----------------------------- house style -------------------------------
C = dict(blue="#0072B2", orange="#E69F00", green="#009E73", purple="#CC79A7",
         sky="#56B4E9", verm="#D55E00", black="#000000", grey="#666666",
         light="#BDBDBD")
W = 5.5                      # ICLR single-column text width, inches

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 9.0,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "lines.linewidth": 1.5,
    "lines.markersize": 4.5,
    "grid.alpha": 0.18,
    "grid.linewidth": 0.6,
    "patch.edgecolor": "black",
    "patch.linewidth": 0.4,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,        # embed TrueType -> passes camera-ready validators
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}.pdf/.svg/.png")


def style(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, linewidth=0.6, alpha=0.18)
    ax.set_axisbelow(True)


# ------------------------------- data ------------------------------------
def load():
    src = {"cnn_hier": OUT / "cnn_hier_oof_full.npy",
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


def scale(base, N):
    s = float(base.sum())
    ex = base * N / s
    q = np.floor(ex).astype(np.int64)
    rem = N - int(q.sum())
    if rem > 0:
        for i in np.argsort(-(ex - q))[:rem]:
            q[i] += 1
    return q


def assign_cap(Cm, caps):
    n, K = Cm.shape
    cols = np.repeat(np.arange(K), caps)
    m = len(cols)
    if m < n:
        cols = np.concatenate([cols, np.arange(K)[np.argsort(-caps)[:1]]
                              .repeat(n - m)])
        m = len(cols)
    M = np.zeros((n + max(0, m - n), m))
    M[:n, :] = Cm[:, cols]
    r, c = linear_sum_assignment(M)
    lab = np.empty(n, dtype=np.int64)
    for i, j in zip(r, c):
        if i < n:
            lab[i] = cols[j]
    return lab


def solve_cap(Prob, groups, folds, caps, min_seq=36):
    """Upper-bound decoding: each class replicated `caps[g]` times, surplus
    slots absorbed by zero-cost dummy rows (stage3b semantics)."""
    K = Prob.shape[1]
    L = np.log(np.clip(Prob, 1e-7, 1.0))
    pred = Prob.argmax(1).copy()
    n = len(groups)
    caps = np.asarray(caps, dtype=np.int64)
    for _, va in folds:
        for s in np.unique(groups[va]):
            idx = np.where((groups == s) & np.isin(np.arange(n), va))[0]
            if len(idx) < min_seq:
                continue
            pred[idx] = assign_cap(-L[np.ix_(idx, np.arange(K))], caps)
    return pred


def solve(Prob, groups, folds, quota_of, min_seq=36):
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
            q = np.asarray(quota_of(s, N), dtype=np.int64)
            if int(q.sum()) != N:
                q = q.copy()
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


def main():
    P, classes, y, groups = load()
    K = len(classes)
    hf1 = SG.make_fast_hf1(classes)
    strat = np.array([1 if classes[i] in FC.TARGET_GESTURES else 0 for i in y])
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
                 .split(np.arange(len(y)), strat, groups=groups))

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
    pred_final = solve(Pf, groups, folds, lambda s, N: scale(base_q, N))
    h_arg, h_fin = hf1(y, pred_arg)[0], hf1(y, pred_final)[0]

    # ================= Figure 4-1: method overview ======================
    print("=== Figure 4-1 method overview ===")
    fig, ax = plt.subplots(figsize=(W, 2.55))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    def box(x, y, w, h, fc, txt, fs=7.2, tc="black"):
        ax.add_patch(mpat.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
                                         facecolor=fc, edgecolor="black", linewidth=0.7))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center",
                fontsize=fs, color=tc, zorder=3)

    def arrow(x1, y, x2, label=None):
        ax.annotate("", xy=(x2, y), xytext=(x1, y),
                    arrowprops=dict(arrowstyle="-|>", lw=1.0, color="black",
                                    shrinkA=0, shrinkB=0))
        if label:
            ax.text((x1 + x2) / 2, y + 2.2, label, ha="center", fontsize=6.4)

    # stage 1: raw sequences of one subject
    box(1, 24, 20, 13, "#EAF3FA",
        "Subject $s$: $N_s$ sequences\nIMU (7 ch) $\\cdot$ THM (5 ch) "
        "$\\cdot$ ToF (320 ch)", 6.8)
    for i in range(6):
        ax.add_patch(mpat.Rectangle((2.5 + i * 3.0, 26.5), 2.2, 1.5,
                                    facecolor=C["sky"], edgecolor="black",
                                    linewidth=0.4))
    ax.text(12.5, 24.8, "$\\ldots$", ha="center", fontsize=7)

    # stage 2: ensemble
    box(26, 24, 22, 13, "#FFF2E0",
        "6-member ensemble\n(out-of-fold posteriors)\n$P \\in \\mathbb{R}^{N_s "
        "\\times 18}$", 6.8)

    # stage 3: exact-quota OT
    box(53, 24, 22, 13, "#E8F5EE",
        "Exact-quota optimal transport\n$\\max \\sum_i \\log P_{i,\\,y_i}$\n"
        "Hungarian, exact in $O(N_s^3)$", 6.8)

    # stage 4: output
    box(80, 24, 19, 13, "#F5EAF1",
        "Decoded labels $\\hat{y}$\n(one per sequence,\ncardinalities fixed)", 6.8)

    arrow(21, 30.5, 25.5)
    arrow(48, 30.5, 52.5)
    arrow(75, 30.5, 79.5)

    # constraint bar
    ax.add_patch(mpat.FancyBboxPatch((8, 8), 84, 11,
                                     boxstyle="round,pad=0.6,rounding_size=1.2",
                                     facecolor="#FBFBFB", edgecolor=C["verm"],
                                     linewidth=1.0, linestyle="-"))
    ax.text(50, 16.2, "Structural constraint (from the acquisition protocol, "
            "no labels used)", ha="center", fontsize=7.4, weight="bold")
    ax.text(50, 12.4,
            "$|\\{ i : \\hat{y}_i = g \\}| = q_g \\;\\; \\forall g, "
            "\\qquad \\mathbf{q} = (\\,8{\\times}9,\\; 6{\\times}3,\\; "
            "2{\\times}6\\,), \\;\\; \\sum_g q_g = 102$",
            ha="center", fontsize=8.2)
    ax.text(50, 9.6, "scaled by largest remainder when $N_s \\neq 102$",
            ha="center", fontsize=6.6, style="italic")
    ax.annotate("", xy=(50, 19.2), xytext=(50, 23.6),
                arrowprops=dict(arrowstyle="-|>", lw=1.0, color=C["verm"]))
    ax.text(51.5, 21.2, "constrains", fontsize=6.6, color=C["verm"])
    save(fig, "fig4_1_overview")

    # ================= Figure 4-2: quota ================================
    print("=== Figure 4-2 quota ===")
    fig, ax = plt.subplots(figsize=(W, 1.95))
    order = np.argsort(-base_q)
    cols = [C["verm"] if base_q[i] == 8 else
            (C["orange"] if base_q[i] == 6 else C["sky"]) for i in order]
    short = [classes[i].replace(" - ", ": ") if len(classes[i]) > 20
             else classes[i] for i in order]
    ax.bar(np.arange(K), base_q[order], color=cols, edgecolor="black",
           linewidth=0.4)
    ax.set_xticks(np.arange(K))
    ax.set_xticklabels(short, rotation=40, ha="right", fontsize=6.2)
    ax.set_ylabel("Instances per subject (count)")
    ax.set_xlabel("Gesture class  $g$")
    ax.set_ylim(0, 9.5)
    style(ax)
    handles = [mpat.Patch(facecolor=C["verm"], edgecolor="black", linewidth=0.4,
                          label="8 — BFRB (8 classes) + Text on phone"),
               mpat.Patch(facecolor=C["orange"], edgecolor="black", linewidth=0.4,
                          label="6 — Pull air / Wave hello / Write name in air"),
               mpat.Patch(facecolor=C["sky"], edgecolor="black", linewidth=0.4,
                          label="2 — remaining non-targets")]
    ax.legend(handles=handles, loc="upper right", fontsize=6.8)
    save(fig, "fig4_2_quota")

    # ================= Figure 5-1: sensor time series ===================
    print("=== Figure 5-1 sensor signals ===")
    df = pd.read_parquet(OUT.parent / "stage1" / "train_cache.parquet")
    df = df.loc[~df["subject"].isin(FC.BAD_SUBJECTS)]
    # pick a BFRB sequence of moderate length that exhibits ToF missingness
    tof1 = [c for c in df.columns if c.startswith("tof_1_")]
    cand = df[df["sequence_type"] == "Target"].groupby("sequence_id").agg(
        n=("row_id", "size"),
        miss=("tof_1_v0", lambda s: float((s == -1).mean())))
    cand = cand[(cand.n >= 55) & (cand.n <= 90) & (cand.miss > 0.05)]
    sid = cand.index[0]
    g = df[df["sequence_id"] == sid]
    print(f"    sequence {sid}, gesture={g['gesture'].iloc[0]}, "
          f"T={len(g)}, ToF missing={cand.loc[sid,'miss']:.2f}")

    fig, axes = plt.subplots(3, 1, figsize=(W, 4.3), sharex=False)
    t = g["sequence_counter"].to_numpy()

    ax = axes[0]
    for ch, col, ls in [("acc_x", C["blue"], "-"), ("acc_y", C["orange"], "--"),
                        ("acc_z", C["green"], "-.")]:
        ax.plot(t, g[ch].to_numpy(), linestyle=ls, color=col,
                label=ch.replace("acc_", "$a_{") + "}$")
    ax.set_ylabel("Acceleration (m s$^{-2}$)")
    ax.set_xlabel("Sample index within sequence")
    ax.legend(ncol=3, loc="upper right", fontsize=6.8)
    ax.set_title(f"(a) IMU triaxial acceleration — {g['gesture'].iloc[0]}",
                 loc="left", fontsize=8.5)
    style(ax)

    ax = axes[1]
    for i in range(5):
        ax.plot(t, g[f"thm_{i+1}"].to_numpy(),
                linestyle=["-", "--", "-.", ":", (0, (3, 1, 1, 1))][i],
                color=[C["blue"], C["orange"], C["green"], C["purple"], C["verm"]][i],
                label=f"thm$_{i+1}$")
    ax.set_ylabel("Temperature ($^\\circ$C)")
    ax.set_xlabel("Sample index within sequence")
    ax.legend(ncol=5, loc="upper right", fontsize=6.8)
    ax.set_title("(b) Thermopile array (5 channels)", loc="left", fontsize=8.5)
    style(ax)

    ax = axes[2]
    T = np.zeros((len(g), 64))
    for j, c in enumerate(tof1):
        T[:, j] = g[c].to_numpy()
    Tm = np.ma.masked_where(T <= -1, T)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="#D0D0D0")
    im = ax.imshow(Tm.T, aspect="auto", origin="lower", cmap=cmap,
                   interpolation="nearest",
                   extent=[t[0], t[-1], 0, 64])
    cb = fig.colorbar(im, ax=ax, pad=0.012)
    cb.set_label("ToF value (uncalibrated, 0–249)", fontsize=7.5)
    cb.ax.tick_params(labelsize=6.8)
    ax.set_ylabel("ToF pixel index")
    ax.set_xlabel("Sample index within sequence")
    ax.set_title("(c) Time-of-flight sensor 1 (64 pixels); grey = no response "
                 "($-1$ sentinel)", loc="left", fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig5_1_signals")

    # ================= Figure 6-1: per-fold =============================
    print("=== Figure 6-1 per-fold ===")
    fb = np.array([hf1(y[va], pred_base[va])[0] for _, va in folds])
    ff = np.array([hf1(y[va], pred_final[va])[0] for _, va in folds])
    fig, ax = plt.subplots(figsize=(W, 2.5))
    x = np.arange(5)
    ax.bar(x - 0.19, fb, 0.38, color=C["grey"], edgecolor="black",
           linewidth=0.4, label="Baseline (argmax)")
    ax.bar(x + 0.19, ff, 0.38, color=C["blue"], edgecolor="black",
           linewidth=0.4, label="Proposed (exact-quota OT)")
    for i in range(5):
        ax.plot([i - 0.19, i + 0.19], [fb[i], ff[i]], color="black",
                linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {i+1}" for i in range(5)])
    ax.set_ylabel("Hierarchical F1")
    ax.set_xlabel("Cross-validation fold (grouped by subject)")
    ax.set_ylim(0.83, 0.95)
    ax.legend(loc="lower left")
    style(ax)
    save(fig, "fig6_1_perfold")

    # ================= Figure 6-2: placebo ==============================
    print("=== Figure 6-2 placebo ===")
    vals = []
    for seed in range(20):
        r = np.random.default_rng(seed)
        q0 = r.permutation(base_q)
        vals.append(hf1(y, solve(Pf, groups, folds, lambda s, N, q0=q0: scale(q0, N)))[0])
    vals = np.array(vals)
    fig, ax = plt.subplots(figsize=(W, 2.3))
    ax.hist(vals, bins=10, color=C["grey"], edgecolor="black", linewidth=0.4,
            label=f"Permuted quota assignment ($n = {len(vals)}$)")
    ax.axvline(h_fin, color=C["verm"], linewidth=1.8,
               label="Correct quota assignment (proposed)")
    ax.axvline(h_arg, color=C["blue"], linewidth=1.2, linestyle="--",
               label="Unconstrained argmax")
    ax.set_xlabel("Hierarchical F1")
    ax.set_ylabel("Frequency (count)")
    ax.legend(fontsize=6.8)
    style(ax)
    save(fig, "fig6_2_placebo")

    # ================= Figure 6-3: constraint + robustness ==============
    print("=== Figure 6-3 two-panel: constraint search & robustness ===")
    caps = [6, 7, 8, 9, 10, 12]
    cap_vals = [hf1(y, solve_cap(Pf, groups, folds,
                                 np.full(K, c, dtype=np.int64)))[0]
                for c in caps]
    print(f"    cap curve {[round(v,4) for v in cap_vals]}")
    flat_v = hf1(y, solve(Pf, groups, folds,
                          lambda s, N: scale(np.full(K, 102 // K,
                                                     dtype=np.int64), N)))[0]
    print(f"    flat {flat_v:.4f}  argmax {h_arg:.4f}  proposed {h_fin:.4f}")
    extra = json.load(open(A_OUT / "audit_extra_exp.json", encoding="utf-8"))
    rob = extra["X3_robustness"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W, 2.45))
    ax1.plot(caps, cap_vals, marker="o", color=C["blue"],
             label="upper bound $q_g \\leq c$")
    ax1.axhline(h_fin, color=C["verm"], linewidth=1.5, label="exact quota")
    ax1.axhline(h_arg, color=C["grey"], linestyle="--", linewidth=1.0,
                label="argmax")
    ax1.axhline(flat_v, color=C["orange"], linestyle=":", linewidth=1.2,
                label="uniform quota")
    ax1.set_xticks(caps)
    ax1.set_xlabel("Per-class upper bound $c$ (count)")
    ax1.set_ylabel("Hierarchical F1")
    ax1.set_title("(a) Constraint strength", loc="left", fontsize=8.5)
    ax1.legend(fontsize=6.2, loc="lower right")
    style(ax1)

    rhos = sorted(float(k) for k in rob)
    rm = [rob[str(r)][0] for r in rhos]
    rs = [rob[str(r)][1] for r in rhos]
    ax2.errorbar(rhos, rm, yerr=rs, marker="s", color=C["verm"],
                 capsize=2.5, linewidth=1.3)
    ax2.axhline(h_arg, color=C["grey"], linestyle="--", linewidth=1.0,
                label="argmax reference")
    ax2.axhline(h_fin, color=C["blue"], linestyle=":", linewidth=1.2,
                label="proposed ($\\rho = 0$)")
    ax2.set_xlabel("Fraction $\\rho$ of subjects with a corrupted quota")
    ax2.set_ylabel("Hierarchical F1")
    ax2.set_ylim(0.70, 0.93)
    ax2.set_title("(b) Robustness to quota error", loc="left", fontsize=8.5)
    ax2.legend(fontsize=6.2, loc="lower left")
    style(ax2)
    fig.tight_layout()
    save(fig, "fig6_3_constraint_robust")

    # ================= Figure 6-4: members ==============================
    print("=== Figure 6-4 members ===")
    members = ["cnn_hier", "m42", "m43", "m44", "tf42", "gbt_s"]
    a_v = [hf1(y, P[k].argmax(1))[0] for k in members]
    q_v = [hf1(y, solve(P[k], groups, folds, lambda s, N: scale(base_q, N)))[0]
           for k in members]
    fig, ax = plt.subplots(figsize=(W, 2.5))
    x = np.arange(len(members))
    ax.bar(x - 0.19, a_v, 0.38, color=C["grey"], edgecolor="black",
           linewidth=0.4, label="Argmax")
    ax.bar(x + 0.19, q_v, 0.38, color=C["blue"], edgecolor="black",
           linewidth=0.4, label="Exact-quota OT")
    for i in range(len(members)):
        ax.text(i + 0.19, q_v[i] + 0.003, f"+{q_v[i]-a_v[i]:.3f}",
                ha="center", fontsize=6.2)
    ax.set_xticks(x)
    ax.set_xticklabels(members)
    ax.set_ylabel("Hierarchical F1")
    ax.set_xlabel("Ensemble member")
    ax.set_ylim(0.80, 0.92)
    ax.legend(loc="lower left")
    style(ax)
    save(fig, "fig6_4_members")

    # ================= Figure 6-5: per class ============================
    print("=== Figure 6-5 per class ===")
    f_b = f1_score(y, pred_base, average=None, labels=range(K))
    f_f = f1_score(y, pred_final, average=None, labels=range(K))
    order = np.argsort(-(f_f - f_b))
    fig, ax = plt.subplots(figsize=(W, 2.15))
    x = np.arange(K)
    ax.bar(x - 0.19, f_b[order], 0.38, color=C["grey"], edgecolor="black",
           linewidth=0.4, label="Baseline (argmax)")
    ax.bar(x + 0.19, f_f[order], 0.38, color=C["blue"], edgecolor="black",
           linewidth=0.4, label="Proposed")
    ax.set_xticks(x)
    ax.set_xticklabels([classes[i][:15] for i in order], rotation=40,
                       ha="right", fontsize=6.2)
    ax.set_ylabel("Per-class F1")
    ax.set_xlabel("Gesture class (ordered by improvement)")
    ax.legend(loc="lower left")
    style(ax)
    save(fig, "fig6_5_perclass")

    # ---------------- numbers for the text ------------------------------
    subs = np.unique(groups)
    dev_f, dev_a = [], []
    for s in subs:
        m = groups == s
        true = np.bincount(y[m], minlength=K)
        dev_f.append(np.abs(np.bincount(pred_final[m], minlength=K) - true).sum())
        dev_a.append(np.abs(np.bincount(pred_arg[m], minlength=K) - true).sum())
    numbers = dict(argmax=round(float(h_arg), 4), proposed=round(float(h_fin), 4),
                   baseline=round(float(hf1(y, pred_base)[0]), 4),
                   flat=round(float(flat_v), 4),
                   caps={str(c): round(float(v), 4) for c, v in zip(caps, cap_vals)},
                   placebo_mean=round(float(vals.mean()), 4),
                   placebo_std=round(float(vals.std(ddof=1)), 4),
                   count_l1_proposed=round(float(np.mean(dev_f)), 2),
                   count_l1_argmax=round(float(np.mean(dev_a)), 2),
                   per_fold_baseline=[round(float(v), 4) for v in fb],
                   per_fold_proposed=[round(float(v), 4) for v in ff],
                   seq_shown=str(sid), seq_gesture=str(g["gesture"].iloc[0]),
                   seq_len=int(len(g)),
                   seq_tof_missing=round(float(cand.loc[sid, "miss"]), 3))
    numbers.update({k: v for k, v in extra.items()})
    json.dump(numbers, open(TAB / "paper_numbers_review.json", "w",
                            encoding="utf-8"), indent=2)
    print(f"  wrote paper_numbers_review.json")
    print(f"  count L1: argmax {numbers['count_l1_argmax']} vs "
          f"proposed {numbers['count_l1_proposed']}")


if __name__ == "__main__":
    sys.exit(main())
