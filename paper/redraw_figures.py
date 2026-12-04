# -*- coding: utf-8 -*-
"""ICLR-style redraw of all paper figures.

All plotted numbers are reverse-engineered from the published SVG vectors
(verified against the paper text/tables) so that the science is unchanged;
only typography, layout and legend placement are improved.

  * Figure 1  (fig4_1_overview): rounded-box formula no longer overflows;
              legend moved outside the bars; wider middle column.
  * Figure 2  (fig6_1_perfold):  larger markers/labels, legend clear of lines.
  * Figure 3  (fig6_5_perclass): legend above the axes (no bar occlusion).
  * Figure 4  (fig6_6_orisens):  legend clear of the curve and shaded band.
  * Figure A1 (fig4_3_cells):    unchanged data, cleaner cell annotations.
  * Figure A2 (fig6_7_oriacc):   unchanged data, cleaner labels.

Run:  ./.venv/Scripts/python.exe paper/redraw_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpat
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
DATA = json.load(open(ROOT / "figure_audit" / "bars_data.json", encoding="utf-8"))
RESULT = json.load(open(ROOT / "artifacts/stage6h/results/stage6h_freeze.json", encoding="utf-8"))

# ---- Okabe-Ito palette (colour-blind safe; ICLR-friendly) ----------------
C = dict(blue="#0072B2", orange="#E69F00", green="#009E73", verm="#D55E00",
         grey="#666666", light="#BDBDBD", black="#000000", darkgrey="#4D4D4D")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 9.5,
    "xtick.labelsize": 8.2, "ytick.labelsize": 8.2, "legend.fontsize": 8.2,
    "figure.dpi": 200, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.7, "axes.grid": True, "grid.linewidth": 0.4,
    "grid.color": "#E4E4E4", "grid.alpha": 0.9,
})

# Class list and short labels (identical to stage6g_figures.py)
CLASSES = [
    "Above ear - pull hair", "Cheek - pinch skin", "Drink from bottle/cup",
    "Eyebrow - pull hair", "Eyelash - pull hair",
    "Feel around in tray and pull out an object", "Forehead - pull hairline",
    "Forehead - scratch", "Glasses on/off", "Neck - pinch skin", "Neck - scratch",
    "Pinch knee/leg skin", "Pull air toward your face", "Scratch knee/leg skin",
    "Text on phone", "Wave hello", "Write name in air", "Write name on leg",
]
SHORT = {
    "Above ear - pull hair": "Above ear pull hair",
    "Cheek - pinch skin": "Cheek pinch skin",
    "Eyebrow - pull hair": "Eyebrow pull hair",
    "Eyelash - pull hair": "Eyelash pull hair",
    "Forehead - pull hairline": "Forehead pull hairline",
    "Forehead - scratch": "Forehead scratch",
    "Neck - pinch skin": "Neck pinch skin",
    "Neck - scratch": "Neck scratch",
    "Drink from bottle/cup": "Drink bottle/cup",
    "Feel around in tray and pull out an object": "Feel around in tray",
    "Glasses on/off": "Glasses on/off",
    "Pinch knee/leg skin": "Pinch knee/leg",
    "Pull air toward your face": "Pull air to face",
    "Scratch knee/leg skin": "Scratch knee/leg",
    "Text on phone": "Text on phone",
    "Wave hello": "Wave hello",
    "Write name in air": "Write name in air",
    "Write name on leg": "Write name on leg",
}
OSHORT = ["Lie on\nback", "Lie on side\n(ND)", "Seated lean ND\nface down", "Seated\nstraight"]
BFRB = {"Above ear - pull hair", "Cheek - pinch skin", "Eyebrow - pull hair",
        "Eyelash - pull hair", "Forehead - pull hairline", "Forehead - scratch",
        "Neck - pinch skin", "Neck - scratch"}


def save(fig, name):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight",
                    pad_inches=0.03, facecolor="white")
    plt.close(fig)
    print(f"  wrote {name}.{{pdf,svg,png}}")


# =========================================================== Figure 1 =====
def fig_overview():
    print("[1] fig4_1_overview")
    bars = DATA["overview_bars"]
    true = [v for _, v in sorted(bars["true"])]
    arg = [v for _, v in sorted(bars["argmax"])]
    ori = [v for _, v in sorted(bars["oriot"])]
    K = len(CLASSES)

    # Synthetic posterior matrices: schematic only (the original heatmaps are
    # illustrative, carry no numeric annotation and support no claim).
    rng = np.random.default_rng(7)
    quota = np.array([8 if c in BFRB or c == "Text on phone" else
                      (6 if c in {"Pull air toward your face", "Wave hello",
                                  "Write name in air"} else 2) for c in CLASSES])
    labels = np.repeat(np.arange(K), quota)[:102]
    Pm = np.full((len(labels), K), 0.02)
    for r, c in enumerate(labels):
        Pm[r, c] = 0.72 + rng.uniform(-0.12, 0.22)
    Pm = np.clip(Pm, 0, 1)
    Pom = np.zeros((len(labels), 4))
    for r in range(len(labels)):
        Pom[r, r % 4] = 0.82 + rng.uniform(-0.1, 0.14)

    fig = plt.figure(figsize=(7.8, 3.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.45, 2.55],
                          left=0.02, right=0.985, top=0.88, bottom=0.09,
                          wspace=0.36)

    # --- left: two posterior heatmaps ---
    left = gs[0].subgridspec(2, 1, hspace=0.42)
    a = fig.add_subplot(left[0])
    a.imshow(Pm, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    a.set_title("gesture posterior $P$", fontsize=9, pad=3)
    a.set_xticks([0, K - 1]); a.set_xticklabels(["1", "18"], fontsize=7.5)
    a.set_yticks([]); a.set_ylabel("one subject,\n$N_s=102$", fontsize=8)
    for s in a.spines.values(): s.set_visible(False)
    a = fig.add_subplot(left[1])
    a.imshow(Pom, aspect="auto", cmap="Oranges", vmin=0, vmax=1)
    a.set_title("posture posterior $P^{o}$", fontsize=9, pad=3)
    a.set_xticks([0, 3]); a.set_xticklabels(["1", "4"], fontsize=7.5)
    a.set_yticks([])
    for s in a.spines.values(): s.set_visible(False)

    # --- middle: slot multiset -> cost -> Hungarian ---
    a = fig.add_subplot(gs[1]); a.axis("off"); a.set_xlim(0, 1); a.set_ylim(0, 1)
    a.text(0.5, 0.97, "slot multiset", ha="center", va="top",
           fontsize=9.5, fontweight="bold")
    a.text(0.5, 0.86, "each realised $(g,o)$ pair\nreplicated by its count",
           ha="center", va="top", fontsize=8.2, linespacing=1.4)

    box = dict(boxstyle="round,pad=0.35,rounding_size=0.06",
               fc="#F7F7F7", ec=C["grey"], lw=0.8)
    a.text(0.5, 0.545, "cost", ha="center", va="center",
           fontsize=8.3, fontweight="bold")
    a.text(0.5, 0.455,
           r"$C_{i,s}=-\log P_{i,g_s}-\lambda\log P^{o}_{i,o_s}$",
           ha="center", va="center", fontsize=8.3,
           bbox=box, zorder=3)
    a.annotate("", xy=(0.5, 0.365), xytext=(0.5, 0.30),
               arrowprops=dict(arrowstyle="->", lw=0.9, color=C["black"]))
    a.text(0.5, 0.185, "Hungarian: exact balanced assignment",
           ha="center", va="center", fontsize=8.3,
           bbox=box, zorder=3)
    a.text(0.5, 0.085, r"$O(N_s^{3})$ per subject",
           ha="center", va="center", fontsize=8.0, color=C["darkgrey"])

    # --- right: decoded composition ---
    a = fig.add_subplot(gs[2])
    yt = np.arange(K); h = 0.27
    a.barh(yt + h, true, h, color=C["grey"], label="true")
    a.barh(yt, arg, h, color=C["verm"], label="argmax")
    a.barh(yt - h, ori, h, color=C["blue"], label="OriOT")
    a.set_yticks(yt)
    a.set_yticklabels([SHORT.get(c, c) for c in CLASSES], fontsize=8.0)
    a.tick_params(axis="y", pad=4, length=0)
    a.invert_yaxis()
    a.set_xlim(0, 11.2)
    a.set_xlabel("sequences assigned to the class (count)", fontsize=9)
    a.set_title("decoded composition (one subject)", fontsize=9.5, pad=22)
    a.grid(axis="y", visible=False)
    a.grid(axis="x", color="#E4E4E4", lw=0.4)
    # legend OUTSIDE the plotting area, above the axes (clear of the title)
    a.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.10),
             ncol=3, fontsize=8.2, handlelength=1.4, columnspacing=1.1)
    save(fig, "fig4_1_overview")


# =========================================================== Figure 2 =====
def fig_perfold():
    print("[2] fig6_1_perfold")
    s = RESULT["per_fold"]
    xs = np.arange(5)
    fig, a = plt.subplots(figsize=(6.2, 2.7))
    for nm, key, col, mk in [("argmax", "argmax", C["grey"], "o"),
                             ("Quota-OT", "quota_ot", C["orange"], "s"),
                             ("OriOT", "oriot", C["blue"], "^")]:
        a.plot(xs, s[key], marker=mk, color=col, lw=1.6, ms=6, label=nm, zorder=3)
    for i in xs:
        a.plot([i, i], [s["quota_ot"][i], s["oriot"][i]],
               color=C["blue"], lw=0.7, alpha=0.4, zorder=2)
    a.set_xticks(xs); a.set_xticklabels([f"fold {i+1}" for i in xs])
    a.set_ylabel("Hierarchical F1")
    a.set_ylim(0.835, 0.970)
    a.set_title("Per-fold Hierarchical F1 (subject-grouped 5-fold)", fontsize=10, pad=5)
    a.legend(frameon=False, loc="upper left", ncol=3, fontsize=8.2,
             bbox_to_anchor=(0, 1.02))
    save(fig, "fig6_1_perfold")


# =========================================================== Figure 3 =====
def fig_perclass():
    print("[3] fig6_5_perclass")
    raw = RESULT["per_class"]
    d = {key: [[i, raw[CLASSES[i]][key]] for i in range(len(CLASSES))]
         for key in ["argmax", "quota_ot", "oriot"]}
    order = sorted(range(len(CLASSES)),
                   key=lambda i: -(d["oriot"][i][1] - d["quota_ot"][i][1]))
    names = [SHORT[CLASSES[i]] for i in order]
    a_v = [d["argmax"][i][1] for i in order]
    b_v = [d["quota_ot"][i][1] for i in order]
    c_v = [d["oriot"][i][1] for i in order]
    xs = np.arange(len(names)); w = 0.27
    fig, a = plt.subplots(figsize=(7.4, 3.6))
    fig.subplots_adjust(top=0.76, bottom=0.34, left=0.09, right=0.985)
    a.bar(xs - w, a_v, w, color=C["light"], label="argmax")
    a.bar(xs, b_v, w, color=C["orange"], label="Quota-OT")
    a.bar(xs + w, c_v, w, color=C["blue"], label="OriOT")
    # light separator between BFRB (left) and non-target (right)
    n_bfrb = sum(CLASSES[i] in BFRB for i in order)
    a.axvline(n_bfrb - 0.5, color=C["darkgrey"], lw=0.8, ls="--", alpha=0.6, zorder=0)
    a.set_xticks(xs)
    a.set_xticklabels(names, rotation=45, ha="right", rotation_mode="anchor",
                      fontsize=7.4)
    a.set_ylabel("per-class F1")
    a.set_ylim(0.5, 1.02)
    a.grid(axis="x", visible=False)
    a.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.24),
             ncol=3, fontsize=8.2, handlelength=1.4, columnspacing=1.1)
    fig.text(0.5, 0.955, "Per-class F1 under identical out-of-fold posteriors",
             ha="center", va="top", fontsize=10)
    save(fig, "fig6_5_perclass")


# =========================================================== Figure 4 =====
def fig_orisens():
    print("[4] fig6_6_orisens")
    sens = RESULT["sensitivity"]
    sx = np.array([float(k) for k in sens])
    sy = np.array([sens[k] for k in sens])
    fig, a = plt.subplots(figsize=(6.2, 2.7))
    a.plot(sx, sy, marker="o", color=C["blue"], lw=1.8, ms=6,
           label="OriOT, soft fusion", zorder=4)
    a.axhline(RESULT["info"]["hard_bucket_true"], color=C["orange"], ls="--", lw=1.4,
              label="hard bucket, oracle posture", zorder=3)
    a.axhline(RESULT["headline"]["quota_ot"]["h_f1"], color=C["grey"], ls=":", lw=1.4,
              label="Quota-OT", zorder=3)
    a.axvspan(0, 0.0716, color=C["green"], alpha=0.10, zorder=1)
    a.text(0.076, 0.905, "achieved\nerror 7.16%", fontsize=7.6,
           color=C["green"], va="bottom")
    a.set_xlabel("posture-label error rate")
    a.set_ylabel("Hierarchical F1")
    a.set_xlim(-0.008, 0.208); a.set_ylim(0.855, 0.960)
    a.set_title("Sensitivity to posture-prediction error", fontsize=10, pad=5)
    # legend INSIDE axes, upper-right: empty region above the descending curve.
    leg = a.legend(loc="upper right", fontsize=7.8, frameon=True,
                   framealpha=0.92, facecolor="white", edgecolor="#CCCCCC",
                   handlelength=1.6, borderpad=0.5)
    leg.get_frame().set_linewidth(0.5)
    save(fig, "fig6_6_orisens")


# ========================================================== Figure A1 =====
def fig_cells():
    print("[5] fig4_3_cells")
    # Protocol structure: every realised (gesture, posture) cell has mean 2.
    realised = {
        "Above ear - pull hair": [1, 3], "Cheek - pinch skin": [0, 2],
        "Drink from bottle/cup": [0, 3], "Eyebrow - pull hair": [1, 3],
        "Eyelash - pull hair": [1, 2],
        "Feel around in tray and pull out an object": [0, 3],
        "Forehead - pull hairline": [1, 2], "Forehead - scratch": [1, 2],
        "Glasses on/off": [0, 3], "Neck - pinch skin": [0, 2],
        "Neck - scratch": [2, 3], "Pinch knee/leg skin": [0, 2],
        "Pull air toward your face": [2, 3], "Scratch knee/leg skin": [0, 3],
        "Text on phone": [0, 3], "Wave hello": [2, 3],
        "Write name in air": [2, 3], "Write name on leg": [0, 2],
    }
    M = np.full((len(CLASSES), 4), np.nan)
    for g, cols in realised.items():
        M[CLASSES.index(g), cols] = 2.0
    fig, a = plt.subplots(figsize=(7.0, 2.9))
    im = a.imshow(M, aspect="auto", cmap="Blues", vmin=0, vmax=2.4)
    a.set_xticks(range(4)); a.set_xticklabels(OSHORT, fontsize=8)
    a.set_yticks(range(len(CLASSES)))
    a.set_yticklabels([SHORT.get(c, c) for c in CLASSES], fontsize=7.6)
    a.set_title("Mean sequences per (gesture, posture) cell", fontsize=10, pad=5)
    for i in range(len(CLASSES)):
        for j in range(4):
            if np.isnan(M[i, j]):
                a.text(j, i, "\u2014", ha="center", va="center",
                       fontsize=9, color=C["grey"])
            else:
                a.text(j, i, "2.0", ha="center", va="center",
                       fontsize=8, color="white", fontweight="bold")
    cb = fig.colorbar(im, ax=a, fraction=0.025, pad=0.02)
    cb.ax.tick_params(labelsize=8); cb.set_label("sequences", fontsize=9)
    a.grid(False)
    save(fig, "fig4_3_cells")


# ========================================================== Figure A2 =====
def fig_oriacc():
    print("[6] fig6_7_oriacc")
    rec = DATA["posture_recall"]
    cnt = [1860, 1855, 1880, 2352]
    xs = np.arange(4)
    fig, a = plt.subplots(figsize=(6.2, 2.2))
    a.bar(xs, rec, 0.55, color=C["blue"])
    for i, (r, n) in enumerate(zip(rec, cnt)):
        a.text(i, r + 0.015, f"{r:.3f}", ha="center", fontsize=8.5)
        a.text(i, 0.035, f"n={n}", ha="center", fontsize=8, color="white")
    a.set_xticks(xs); a.set_xticklabels(OSHORT, fontsize=8)
    a.set_ylabel("recall")
    a.set_ylim(0, 1.06)
    a.grid(axis="x", visible=False)
    a.set_title("Posture classifier: per-class recall (overall accuracy 0.9284)",
                fontsize=10, pad=5)
    save(fig, "fig6_7_oriacc")


if __name__ == "__main__":
    # Only the four main-text figures are redrawn. The two appendix figures
    # (fig4_3_cells, fig6_7_oriacc) had no overflow and keep their original
    # vectors; do NOT regenerate them here (their exact cell matrix depends on
    # stage2/6 data that is no longer present).
    fig_overview()
    fig_perfold()
    fig_perclass()
    fig_orisens()
    print("\n[done] main-text figures redrawn")
