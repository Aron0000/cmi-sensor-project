# -*- coding: utf-8 -*-
"""Redraw Figure 4-1 (Quota-OT overview) with no text overflow."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42, "svg.fonttype": "none"})

W, H = 5.5, 2.30
C = ["#D6E8F7", "#FFF3D6", "#DFF3DF", "#F2E4F5"]
CONS_C = "#FBE9DC"; EDGE = "#555555"; VERM = "#D55E00"

fig, ax = plt.subplots(figsize=(W, H))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

def box(x0, y0, w, h, fc, lines, fs=7.0, lw=0.8, ec=EDGE):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h,
        boxstyle="round,pad=0.004,rounding_size=0.012",
        facecolor=fc, edgecolor=ec, linewidth=lw, mutation_aspect=W/H))
    n = len(lines)
    for k, s in enumerate(lines):
        ax.text(x0 + w/2, y0 + h/2 + (n-1)*0.036 - k*0.072, s,
                ha="center", va="center", fontsize=fs)

def arrow(x1, y1, x2, y2, color="#333333"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                 mutation_scale=8, linewidth=0.9, color=color))

y0, bh = 0.42, 0.52
cols = [(0.015, 0.222), (0.280, 0.205), (0.538, 0.222), (0.808, 0.177)]
box(cols[0][0], y0, cols[0][1], bh, C[0],
    ["Subject $s$", "$N_s$ sequences", "IMU/THM/ToF"])
box(cols[1][0], y0, cols[1][1], bh, C[1],
    ["6-member ensemble", "OOF posteriors", "$P \\in \\mathbb{R}^{N_s \\times 18}$"])
box(cols[2][0], y0, cols[2][1], bh, C[2],
    ["Exact-quota OT", "$\\max \\sum_i \\log P_{i,y_i}$",
     "Hungarian, $O(N_s^3)$"])
box(cols[3][0], y0, cols[3][1], bh, C[3],
    ["Decoded labels $\\tilde{y}$", "one per sequence",
     "counts match quota"])
for k in range(3):
    arrow(cols[k][0]+cols[k][1]+0.004, y0+bh/2, cols[k+1][0]-0.004, y0+bh/2)

px, pw, py, ph = 0.095, 0.810, 0.055, 0.255
ax.add_patch(FancyBboxPatch((px, py), pw, ph,
    boxstyle="round,pad=0.004,rounding_size=0.012",
    facecolor=CONS_C, edgecolor=VERM, linewidth=1.0, mutation_aspect=W/H))
ax.text(px+pw/2, py+ph-0.046,
    "Structural constraint from the acquisition protocol (no labels)",
    ha="center", va="center", fontsize=7.5, fontweight="bold")
ax.text(px+pw/2, py+ph/2-0.028,
    "$|\\{i : \\tilde{y}_i = g\\}| = q_g \\;\\; \\forall g, \\qquad "
    "\\mathbf{q} = (8{\\times}9,\\; 6{\\times}3,\\; 2{\\times}6), \\qquad "
    "\\sum_g q_g = 102$", ha="center", va="center", fontsize=7.5)
ax.text(px+pw/2, py+0.048,
    "scaled by largest remainder when $N_s \\neq 102$",
    ha="center", va="center", fontsize=6.8, style="italic")

cx = cols[2][0]+cols[2][1]/2
arrow(cx, py+ph+0.004, cx, y0-0.004, color=VERM)
ax.text(cx+0.012, (py+ph+y0)/2, "constrains",
        ha="left", va="center", fontsize=6.8, color=VERM)

for ext in ("pdf", "svg", "png"):
    fig.savefig(f"paper/figures/fig4_1_overview.{ext}", dpi=300,
                bbox_inches="tight", pad_inches=0.02, facecolor="white")
print("saved fig4_1_overview pdf/svg/png")
