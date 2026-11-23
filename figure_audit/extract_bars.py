# -*- coding: utf-8 -*-
"""Extract bar heights from matplotlib-generated SVG, preserving exact values."""
import re, json
from pathlib import Path
FIG = Path("E:/cmi-detect/paper/figures")

def txt(n): return (FIG / f"{n}.svg").read_text(encoding="utf-8")

def axes_rect(t, idx=2):
    m = re.search(r'<g id="patch_%d">\s*<path d="M ([\d.\-]+) ([\d.\-]+)\s*L ([\d.\-]+) ([\d.\-]+)\s*L ([\d.\-]+) ([\d.\-]+)\s*L ([\d.\-]+) ([\d.\-]+)' % idx, t)
    return dict(x0=float(m.group(1)), yb=float(m.group(2)),
                x1=float(m.group(3)), yt=float(m.group(6)))

def get_bars(t, idx_from=3, color_filter=None):
    """Return list of bounding boxes (x0,y0,x1,y1,fill) for patch_N rects."""
    out = []
    for m in re.finditer(r'<g id="patch_(\d+)">\s*<path d="([^"]+?)"\s*clip-path[^>]*?style="fill: (#[0-9a-f]{6})"', t, re.S):
        idx = int(m.group(1))
        if idx < idx_from: continue
        fill = m.group(3)
        if color_filter and fill not in color_filter: continue
        nums = list(map(float, re.findall(r'[\d.\-]+', m.group(2))))
        xs, ys = nums[0::2], nums[1::2]
        out.append(dict(idx=idx, x0=min(xs), x1=max(xs), y0=min(ys), y1=max(ys), fill=fill))
    return out

def vmap(y, yt, yb, lo, hi):
    return lo + (yb - y)/(yb - yt)*(hi - lo)

res = {}

# ---- fig6_5 per-class vertical bars ----
t = txt("fig6_5_perclass"); ax = axes_rect(t, 2)
bars = get_bars(t, 3, {"#bdbdbd", "#e69f00", "#0072b2"})
name = {"#bdbdbd": "argmax", "#e69f00": "quota_ot", "#0072b2": "oriot"}
groups = {k: [] for k in name.values()}
for b in bars:
    groups[name[b["fill"]]].append((round((b["x0"]+b["x1"])/2, 2),
                                    round(vmap(b["y0"], ax["yt"], ax["yb"], 0.5, 1.02), 4)))
for k in groups: groups[k].sort()
res["per_class"] = groups
res["per_class_n"] = {k: len(v) for k, v in groups.items()}

# ---- fig6_7 posture recall ----
t = txt("fig6_7_oriacc"); ax = axes_rect(t, 2)
bars = get_bars(t, 3, {"#0072b2"})
res["posture_recall"] = [round(vmap(b["y0"], ax["yt"], ax["yb"], 0.0, 1.05), 4) for b in sorted(bars, key=lambda b:b["x0"])]

# ---- fig4_1 overview horizontal bars: 3 series x 18 classes ----
t = txt("fig4_1_overview")
# axes for composition is axes_3 (third); find all axes_ rects
rects = []
for m in re.finditer(r'<g id="axes_(\d+)">\s*<g id="patch_\d+">\s*<path d="M ([\d.\-]+) ([\d.\-]+)\s*L ([\d.\-]+) ([\d.\-]+)\s*L ([\d.\-]+) ([\d.\-]+)\s*L ([\d.\-]+) ([\d.\-]+)', t):
    rects.append(dict(axes=int(m.group(1)), x0=float(m.group(2)), yb=float(m.group(3)),
                      x1=float(m.group(4)), yt=float(m.group(6))))
res["overview_axes"] = rects
comp = [r for r in rects if r["axes"] == 4][0]
# redo axes_rect with CORRECT group(6) for top y
cm = re.search(r'<g id="axes_4">\s*<g id="patch_\d+">\s*<path d="M ([\d.\-]+) ([\d.\-]+)\s*L ([\d.\-]+) ([\d.\-]+)\s*L ([\d.\-]+) ([\d.\-]+)\s*L ([\d.\-]+) ([\d.\-]+)', t)
x0, yb, x1, yt = float(cm.group(1)), float(cm.group(2)), float(cm.group(3)), float(cm.group(6))
bars = get_bars(t, 9, {"#666666", "#d55e00", "#0072b2"})
bars = [b for b in bars if b["x0"] >= x0-1 and b["y0"] >= yt-1 and b["y1"] <= yb+1]
cmap = {"#666666": "true", "#d55e00": "argmax", "#0072b2": "oriot"}
g = {k: [] for k in cmap.values()}
for b in bars:
    length = (b["x1"] - x0)/(x1 - x0)*9.5  # x axis 0..9.5
    yc = (b["y0"]+b["y1"])/2
    frac = (yc - yt)/(yb - yt)  # 0 at top row -> class index 0
    g[cmap[b["fill"]]].append((round(frac*18), round(length,3), round(yc,2)))
for k in g: g[k].sort(key=lambda z: z[2])
res["overview_bars"] = {k: [[a, b] for a, b, _ in v] for k, v in g.items()}
res["overview_bar_n"] = {k: len(v) for k, v in g.items()}
res["overview_axes4"] = dict(x0=x0, x1=x1, yt=yt, yb=yb)

out = Path("E:/cmi-detect/.thesis_read/bars_data.json")
out.write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps(res, indent=2))
