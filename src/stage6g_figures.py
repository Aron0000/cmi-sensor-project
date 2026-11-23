# -*- coding: utf-8 -*-
"""
Stage 6g - figures for the orientation-aware paper (v3).

Redraws the figures that changed and adds the ones the new method needs,
in the same ICLR house style as stage5c (Times/serif 7-9 pt, Okabe-Ito
palette, no top/right spine, PDF with embedded TrueType + SVG).

  fig4_1_overview   OriOT pipeline (replaces the Quota-OT overview)
  fig4_3_cells      realised (gesture, orientation) cell structure
  fig6_1_perfold    per-fold H-F1, argmax / Quota-OT / OriOT
  fig6_5_perclass   per-class F1, three decoders
  fig6_6_orisens    sensitivity to orientation-prediction error
  fig6_7_oriacc     orientation classifier: per-class recall

Run:  ./.venv/Scripts/python.exe stage6g_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpat
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

import stage6b_decoder as SB

ROOT = Path("E:/cmi-detect")
S2C = ROOT / "outputs/stage2c"
S2E = ROOT / "outputs/stage2e"
S6 = ROOT / "outputs/stage6"
FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
TARGET = SB.TARGET
MEMBERS = ["cnn_hier", "m43", "m44", "m42", "tf42", "gbt_s"]
SRC = {k: S2C / f"{k}_oof_full.npy" for k in MEMBERS}
SRC["gbt_s"] = S2E / "gbt_slevel_oof.npy"
LAM = 0.75

C = dict(blue="#0072B2", orange="#E69F00", green="#009E73", purple="#CC79A7",
         sky="#56B4E9", verm="#D55E00", black="#000000", grey="#666666",
         light="#BDBDBD")
W = 5.5

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 9.0, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "figure.dpi": 200,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "axes.grid": True, "grid.linewidth": 0.35,
    "grid.color": "#DDDDDD", "grid.alpha": 0.8,
})


def save(fig, name):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight",
                    transparent=(ext == "pdf"))
    plt.close(fig)
    print(f"  wrote {name}.{{pdf,svg,png}}")


def blend(P, ws):
    tot = sum(ws.values())
    out = np.zeros_like(next(iter(P.values())))
    for k, w in ws.items():
        if w:
            out += w * P[k]
    return out / max(tot, 1e-9)


def load_all():
    classes = json.load(open(S2C / "tf42_classes.json"))
    y = np.load(S2C / "tf42_y.npy")
    groups = np.load(S2C / "tf42_groups.npy", allow_pickle=True).astype(str)
    P = {k: np.load(f) for k, f in SRC.items()}
    ometa = json.load(open(S6 / "orientation_meta.json"))
    Po_full = np.load(S6 / "orientation_oof_proba.npy")
    ids = list(np.load(S2C / "chan_clean.npz", allow_pickle=True)["ids"])
    pos = {s: i for i, s in enumerate(ometa["seq_ids"])}
    Po = Po_full[[pos[i] for i in ids]]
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
    return classes, y, groups, P, Po, ometa, ids, seq, cell, folds


SHORT = {
    "Above ear - pull hair": "Above ear - pull hair",
    "Cheek - pinch skin": "Cheek - pinch skin",
    "Eyebrow - pull hair": "Eyebrow - pull hair",
    "Eyelash - pull hair": "Eyelash - pull hair",
    "Forehead - pull hairline": "Forehead - pull hairline",
    "Forehead - scratch": "Forehead - scratch",
    "Neck - pinch skin": "Neck - pinch skin",
    "Neck - scratch": "Neck - scratch",
    "Drink from bottle/cup": "Drink from bottle/cup",
    "Feel around in tray and pull out an object": "Feel around in tray",
    "Glasses on/off": "Glasses on/off",
    "Pinch knee/leg skin": "Pinch knee/leg skin",
    "Pull air toward your face": "Pull air toward face",
    "Scratch knee/leg skin": "Scratch knee/leg skin",
    "Text on phone": "Text on phone",
    "Wave hello": "Wave hello",
    "Write name in air": "Write name in air",
    "Write name on leg": "Write name on leg",
}
OSHORT = ["Lie on back", "Lie on side (ND)", "Seated lean ND\nface down",
          "Seated straight"]


def main():
    classes, y, groups, P, Po, ometa, ids, seq, cell, folds = load_all()
    hf1 = SB.make_hf1(classes)
    # ---- WEIGHTS FROZEN at the prior-report configuration --------------
    Pb_new = blend(P, dict(SB.W))
    qvec = np.array([8 if c in TARGET + ["Text on phone"] else
                     (6 if c in ["Pull air toward your face", "Wave hello",
                                 "Write name in air"] else 2) for c in classes])
    p_arg = Pb_new.argmax(1)
    p_qot = SB.dec_gesture_quota(Pb_new, groups, folds, qvec)
    p_ori = np.load(S6 / "stage6h_freeze_pred.npy")
    stats = json.load(open(S6 / "stage6h_freeze.json"))
    conf = stats
    ori_classes = ometa["classes"]
    oi = {c: i for i, c in enumerate(ori_classes)}
    o_pred = np.load(S6 / "orientation_oof_pred.npy")
    o_true_s = seq["orientation"].astype(str).values
    o_true = np.array([oi[o] for o in o_true_s])

    print("[0] count-allocation diagnostic (mean L1 instances per subject)")
    def l1_inst(p):
        tot = []
        for s in np.unique(groups):
            m = groups == s
            a = np.bincount(y[m], minlength=len(classes))
            b = np.bincount(p[m], minlength=len(classes))
            tot.append(np.abs(a - b).sum())
        return float(np.mean(tot))
    for nm, p in [("argmax", p_arg), ("Quota-OT", p_qot), ("OriOT", p_ori)]:
        print(f"    {nm:10s} {l1_inst(p):.4f}")

    # ================================================================ 4-1
    print("[1] fig4_1_overview")
    subj = None
    for s in np.unique(groups):
        if (groups == s).sum() == 102:
            subj = s
            break
    idx = np.where(groups == subj)[0]
    order = np.argsort(y[idx], kind="stable")
    Pm = Pb_new[idx][order]
    Pom = Po[idx][order]
    fig = plt.figure(figsize=(W, 3.05))

    ax = fig.add_axes([0.015, 0.50, 0.155, 0.44])
    ax.imshow(Pm, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_title("gesture posterior $P$", fontsize=7.5, pad=3)
    ax.set_xticks([0, 17]); ax.set_xticklabels(["1", "18"], fontsize=6)
    ax.set_ylabel(f"sequences of one subject\n($N_s={len(idx)}$)", fontsize=6.5)
    ax.set_yticks([]); ax.grid(False)

    ax = fig.add_axes([0.015, 0.20, 0.155, 0.16])
    ax.imshow(Pom, aspect="auto", cmap="Oranges", vmin=0, vmax=1)
    ax.set_title("orientation posterior $P^{o}$", fontsize=7.5, pad=3)
    ax.set_xticks([0, 3]); ax.set_xticklabels(["1", "4"], fontsize=6)
    ax.set_yticks([]); ax.grid(False)
    for a in fig.axes:
        for sp in ("top", "right", "left", "bottom"):
            a.spines[sp].set_visible(False)

    # centre: cost construction
    cx, cy, cw, ch = 0.205, 0.16, 0.215, 0.78
    ax = fig.add_axes([cx, cy, cw, ch]); ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0.5, 0.99, "slot multiset", ha="center", va="top", fontsize=7.5,
            fontweight="bold")
    ax.text(0.5, 0.855,
            "every realised pair $(g,o)$\nreplicated by its count",
            ha="center", va="top", fontsize=6.6, linespacing=1.45)
    ax.add_patch(mpat.FancyBboxPatch((0.08, 0.38), 0.84, 0.25,
                                     boxstyle="round,pad=0.02,rounding_size=0.03",
                                     fc="#F2F2F2", ec=C["grey"], lw=0.6))
    ax.text(0.5, 0.545, "cost", ha="center", va="center", fontsize=6.8)
    ax.text(0.5, 0.445,
            r"$C_{i,s}=-\log P_{i,g_s}-\lambda\,\log P^{o}_{i,o_s}$",
            ha="center", va="center", fontsize=7.0)
    ax.add_patch(mpat.FancyBboxPatch((0.08, 0.06), 0.84, 0.21,
                                     boxstyle="round,pad=0.02,rounding_size=0.03",
                                     fc="#F2F2F2", ec=C["grey"], lw=0.6))
    ax.text(0.5, 0.175, "Hungarian, exact", ha="center", va="center",
            fontsize=6.8)
    ax.text(0.5, 0.10, r"balanced assignment, $O(N_s^{3})$",
            ha="center", va="center", fontsize=6.8)
    ax.annotate("", xy=(0.5, 0.64), xytext=(0.5, 0.70),
                arrowprops=dict(arrowstyle="->", lw=0.7, color=C["black"]))
    ax.annotate("", xy=(0.5, 0.29), xytext=(0.5, 0.36),
                arrowprops=dict(arrowstyle="->", lw=0.7, color=C["black"]))
    ax.annotate("", xy=(0.215, 0.56), xytext=(0.03, 0.56),
                xycoords="figure fraction",
                arrowprops=dict(arrowstyle="->", lw=0.7, color=C["black"],
                                connectionstyle="arc3,rad=0.0"))

    # right: composition
    ax = fig.add_axes([0.665, 0.10, 0.325, 0.80])
    K = len(classes)
    yt = np.arange(K)
    a_true = np.bincount(y[idx], minlength=K)
    a_arg = np.bincount(p_arg[idx], minlength=K)
    a_ori = np.bincount(p_ori[idx], minlength=K)
    h = 0.27
    ax.barh(yt + h, a_true, h, color=C["grey"], label="true")
    ax.barh(yt, a_arg, h, color=C["verm"], label="argmax")
    ax.barh(yt - h, a_ori, h, color=C["blue"], label="OriOT")
    ax.set_yticks(yt)
    ax.set_yticklabels([SHORT.get(c, c) for c in classes], fontsize=6.2)
    ax.invert_yaxis()
    ax.set_xlabel("sequences assigned to the class (count)", fontsize=7)
    ax.set_xlim(0, 9.5)
    ax.set_title("decoded composition\n(one subject)", fontsize=7.5, pad=3)
    ax.legend(loc="lower right", frameon=False, fontsize=6.0)
    ax.grid(axis="y", visible=False)
    save(fig, "fig4_1_overview")

    # ================================================================ 4-3
    print("[2] fig4_3_cells")
    g2i = {c: i for i, c in enumerate(classes)}
    M = np.full((K, len(ori_classes)), np.nan)
    meancell = cell.groupby(level=[1, 2]).mean()
    for (g, o), v in meancell.items():
        M[g2i[g], oi[o]] = v
    fig, ax = plt.subplots(figsize=(W, 2.5))
    im = ax.imshow(M, aspect="auto", cmap="Blues", vmin=0, vmax=2.4)
    ax.set_xticks(range(len(ori_classes)))
    ax.set_xticklabels(OSHORT, fontsize=6.3)
    ax.set_yticks(range(K))
    ax.set_yticklabels([SHORT.get(c, c) for c in classes], fontsize=6.2)
    ax.set_title("mean sequences per (gesture, orientation) cell",
                 fontsize=8.5, pad=4)
    for i in range(K):
        for j in range(len(ori_classes)):
            if np.isnan(M[i, j]):
                ax.text(j, i, "—", ha="center", va="center", fontsize=5.5,
                        color=C["grey"])
            else:
                ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center",
                        fontsize=5.3,
                        color="white" if M[i, j] > 1.3 else C["black"])
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.ax.tick_params(labelsize=6.5)
    cb.set_label("sequences", fontsize=7)
    ax.grid(False)
    save(fig, "fig4_3_cells")

    # ================================================================ 6-1
    print("[3] fig6_1_perfold")
    pf = stats["per_fold"]
    xs = np.arange(5)
    fig, ax = plt.subplots(figsize=(W, 2.35))
    for nm, key, col, mk in [("argmax", None, C["grey"], "o"),
                             ("Quota-OT", "quota_ot", C["orange"], "s"),
                             ("OriOT", "oriot", C["blue"], "^")]:
        if key is None:
            v = [hf1(y[va], p_arg[va])[0] for _, va in folds]
        else:
            v = pf[key]
        ax.plot(xs, v, marker=mk, color=col, lw=1.1, ms=5, label=nm)
    for i in xs:
        ax.plot([i, i], [pf["quota_ot"][i], pf["oriot"][i]],
                color=C["blue"], lw=0.6, alpha=0.45)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"fold {i+1}" for i in xs])
    ax.set_ylabel("Hierarchical F1")
    ax.set_ylim(0.840, 0.975)
    ax.legend(frameon=False, loc="lower left")
    ax.set_title("Per-fold Hierarchical F1 (subject-grouped 5-fold)",
                 fontsize=9, pad=4)
    save(fig, "fig6_1_perfold")

    # ================================================================ 6-5
    print("[4] fig6_5_perclass")
    pc = conf["per_class"]
    items = sorted(pc.items(), key=lambda kv: -(kv[1]["oriot"] - kv[1]["quota_ot"]))
    names = [SHORT.get(k, k) for k, _ in items]
    a = [v["argmax"] for _, v in items]
    b = [v["quota_ot"] for _, v in items]
    c = [v["oriot"] for _, v in items]
    xs = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(W, 3.0))
    w = 0.27
    ax.bar(xs - w, a, w, color=C["light"], label="argmax")
    ax.bar(xs, b, w, color=C["orange"], label="Quota-OT")
    ax.bar(xs + w, c, w, color=C["blue"], label="OriOT")
    ax.set_xticks(xs)
    ax.set_xticklabels(names, rotation=52, ha="right", fontsize=6.2)
    ax.set_ylabel("per-class F1")
    ax.set_ylim(0.5, 1.02)
    ax.legend(frameon=False, loc="lower left")
    ax.grid(axis="x", visible=False)
    ax.set_title("Per-class F1 under identical out-of-fold posteriors",
                 fontsize=9, pad=4)
    save(fig, "fig6_5_perclass")

    # ================================================================ 6-6
    print("[5] fig6_6_orisens")
    sens = stats["sensitivity"]
    ks = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20]
    vs = [sens[str(k)] for k in ks]
    fig, ax = plt.subplots(figsize=(W, 2.35))
    ax.plot(ks, vs, marker="o", color=C["blue"], lw=1.2, ms=5,
            label="OriOT, soft fusion")
    ax.axhline(conf["info"]["hard_bucket_true"], color=C["orange"], ls="--",
               lw=1.0, label="hard bucket, oracle orientation")
    ax.axhline(conf["headline"]["quota_ot"]["h_f1"],
               color=C["grey"], ls=":", lw=1.0, label="Quota-OT")
    ax.axvspan(0.0, 0.0716, color=C["green"], alpha=0.10)
    ax.text(0.072, 0.884, "achieved\nerror 7.16 %", fontsize=6.3,
            color=C["green"], va="bottom")
    ax.set_xlabel("orientation-label error rate")
    ax.set_ylabel("Hierarchical F1")
    ax.set_ylim(0.855, 0.96)
    ax.legend(frameon=False, loc="lower left", fontsize=6.8)
    ax.set_title("Sensitivity to orientation-prediction error", fontsize=9,
                 pad=4)
    save(fig, "fig6_6_orisens")

    # ================================================================ 6-7
    print("[6] fig6_7_oriacc")
    rec = [float((o_pred[o_true == j] == j).mean()) for j in range(len(ori_classes))]
    cnt = [int((o_true == j).sum()) for j in range(len(ori_classes))]
    xs = np.arange(len(ori_classes))
    fig, ax = plt.subplots(figsize=(W, 1.85))
    ax.bar(xs, rec, 0.55, color=C["blue"])
    for i, (r, n) in enumerate(zip(rec, cnt)):
        ax.text(i, r + 0.012, f"{r:.3f}", ha="center", fontsize=6.5)
        ax.text(i, 0.03, f"n={n}", ha="center", fontsize=6, color="white")
    ax.set_xticks(xs); ax.set_xticklabels(OSHORT, fontsize=6.5)
    ax.set_ylabel("recall")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="x", visible=False)
    ax.set_title(f"Posture classifier: per-class recall "
                 f"(overall accuracy {ometa['oof_accuracy']:.4f})",
                 fontsize=8.5, pad=3)
    save(fig, "fig6_7_oriacc")

    print("\n[done]")


if __name__ == "__main__":
    main()
