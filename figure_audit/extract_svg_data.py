# -*- coding: utf-8 -*-
"""Reverse-engineer plotted numbers from the published figures' SVG vectors.
Goal: redraw figures with better styling while keeping every value identical.
"""
import re, json
from pathlib import Path

FIG = Path("E:/cmi-detect/paper/figures")

def read(n):
    return (FIG / f"{n}.svg").read_text(encoding="utf-8")

def viewbox(t):
    m = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', t)
    return float(m.group(1)), float(m.group(2))

def axes_rect(t, idx=2):
    # axes patch_2 is the white plot-area rectangle: M x0 y0 L x1 y0 L x1 y1 L x0 y1
    m = re.search(r'<g id="patch_%d">\s*<path d="M ([\d.\-]+) ([\d.\-]+)\s*L ([\d.\-]+) ([\d.\-]+)\s*L ([\d.\-]+) ([\d.\-]+)\s*L ([\d.\-]+) ([\d.\-]+)' % idx, t)
    x0, y_svg_bottom = float(m.group(1)), float(m.group(2))
    y_svg_top = float(m.group(6))  # third vertex y (M x0 y0 L x1 y0 L x1 y1)
    x1 = float(m.group(3))
    return x0, x1, y_svg_top, y_svg_bottom

def marker_points(t, mid, color=None):
    pat = r'xlink:href="#%s" x="([\d.\-]+)" y="([\d.\-]+)"([^/]*)' % mid
    out = []
    for x, y, tail in re.findall(pat, t):
        if color and color not in tail:
            continue
        out.append((float(x), float(y)))
    return out

def lin(val_at_bottom, val_at_top, y_svg, y_top, y_bottom):
    """map svg y -> data value; axes y_top is data maximum, y_bottom is minimum"""
    frac = (y_bottom - y_svg) / (y_bottom - y_top)
    return val_at_bottom + frac * (val_at_top - val_at_bottom)

res = {}

# ----------------------------- fig6_1 per-fold ----------------------------
t = read("fig6_1_perfold")
_, _, y_top, y_bottom = axes_rect(t)
# ylim in stage6g: 0.840 .. 0.975 ; ticks 0.84..0.96 -> y positions verify
ylo, yhi = 0.840, 0.975
series = {}
for mid, name, col in [("ma427b1fef3", "argmax", "#666666"),
                       ("m5499af4944", "quota_ot", "#e69f00"),
                       ("mf9a44d2e2e", "oriot", "#0072b2")]:
    pts = marker_points(t, mid, col)
    if not pts:
        pts = marker_points(t, mid)  # in case style is on parent g
    vals = [round(lin(ylo, yhi, y, y_top, y_bottom), 4) for _, y in pts]
    series[name] = vals[:5]  # 5 folds only; any extra is a legend marker
res["per_fold_from_svg"] = series
res["axes_fig6_1"] = dict(y_top=y_top, y_bottom=y_bottom)

# ----------------------------- fig6_6 sensitivity -------------------------
t = read("fig6_6_orisens")
_, _, y_top, y_bottom = axes_rect(t)
ylo, yhi = 0.855, 0.96
pts = marker_points(t, "me0e52ac302")
sens_x_svg = [p[0] for p in pts]
sens_y = [round(lin(ylo, yhi, y, y_top, y_bottom), 4) for _, y in pts]
# x axis ticks 0..0.2 evenly; svg x of tick 0 = 53.01166, tick .2 = 332.01166
x0, x1 = 53.01166, 332.01166
sens_x = [round((x - x0) / (x1 - x0) * 0.2, 4) for x in sens_x_svg]
keep = [i for i, x in enumerate(sens_x) if -0.001 <= x <= 0.201][:6]
res["sensitivity_from_svg"] = dict(x=[sens_x[i] for i in keep], y=[sens_y[i] for i in keep])

# ----------------------------- fig6_5 per-class ---------------------------
t = read("fig6_5_perclass")
_, _, y_top, y_bottom = axes_rect(t, 2)
ylo, yhi = 0.5, 1.02
# bars are patch_3..; color distinguishes decoder. Extract rect top y (min of the 4 corners).
bars = {"argmax": [], "quota_ot": [], "oriot": []}
col2name = {"#bdbdbd": "argmax", "#e69f00": "quota_ot", "#0072b2": "oriot"}
for m in re.finditer(r'<g id="patch_(\d+)">\s*<path d="M ([\d.\-]+) ([\d.\-]+)\s*L ([\d.\-]+) ([\d.\-]+)\s*L ([\d.\-]+) ([\d.\-]+)\s*L ([\d.\-]+) ([\d.\-]+)\s*z"\s*clip-path[^>]*?style="fill: (#[0-9a-f]{6})"', t):
    g = m.group(1); xs = [float(m.group(i)) for i in (2,4,6,8)]; ys = [float(m.group(i)) for i in (3,5,7,9)]
    col = m.group(10)
    if col in col2name:
        bars[col2name[col]].append((round((min(xs)+max(xs))/2,2), round(lin(ylo,yhi,min(ys),y_top,y_bottom),4)))
for k in bars: bars[k].sort()
res["per_class_from_svg"] = bars

# ----------------------------- fig6_7 posture recall ----------------------
t = read("fig6_7_oriacc")
_, _, y_top, y_bottom = axes_rect(t, 2)
ylo, yhi = 0.0, 1.05
bars = []
for m in re.finditer(r'<g id="patch_(\d+)">\s*<path d="M ([\d.\-]+) ([\d.\-]+)\s*L ([\d.\-]+) ([\d.\-]+)\s*L ([\d.\-]+) ([\d.\-]+)\s*L ([\d.\-]+) ([\d.\-]+)\s*z"[^>]*?style="fill: #0072b2"', t):
    xs = [float(m.group(i)) for i in (2,4,6,8)]; ys = [float(m.group(i)) for i in (3,5,7,9)]
    bars.append((round((min(xs)+max(xs))/2,2), round(lin(ylo,yhi,min(ys),y_top,y_bottom),4)))
res["posture_recall_from_svg"] = sorted(bars)

out = Path("E:/cmi-detect/.thesis_read/svg_data.json")
out.write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps(res, indent=2))
