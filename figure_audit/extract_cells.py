# -*- coding: utf-8 -*-
"""Recover exact (gesture,posture) cell matrix from ORIGINAL Figure A1 render.
The heatmap is a regular 4-col x 18-row grid; sample each cell centre."""
from PIL import Image
import numpy as np, json
p = "E:/cmi-detect/.thesis_read/render/fig4_3_cells.png"
img = np.array(Image.open(p).convert("RGB")).astype(int)
H, W, _ = img.shape
R, G, B = img[:, :, 0], img[:, :, 1], img[:, :, 2]
# a filled Blues cell (value 2.0) is medium/dark blue: B much greater than R
blue = (B - R > 30) & (B > 120)

# Find heatmap grid: for each column x, fraction of rows that are blue across
# the vertical span of the heatmap (y 40..305)
ys = slice(40, 306)
colfrac = blue[ys, :].mean(axis=0)
# 4 columns separated by thin white gaps. Detect contiguous blue-heavy bands.
mask = colfrac > 0.10
runs, s = [], None
for i, v in enumerate(mask):
    if v and s is None: s = i
    if not v and s is not None: runs.append((s, i-1)); s = None
if s is not None: runs.append((s, W-1))
bands = [r for r in runs if r[1]-r[0] > 40]
print("blue column bands:", bands)

# The grid itself: heatmap spans from first blue cell left edge to last right edge.
# Use fixed regular grid based on detected band extent.
if bands:
    gx0, gx1 = bands[0][0], bands[-1][1]
else:
    gx0, gx1 = 161, 822
# 4 equal columns
edges_x = np.linspace(gx0, gx1+1, 5)
# 18 rows: detect via horizontal blue extent / known regular spacing
gy0, gy1 = 42, 302
edges_y = np.linspace(gy0, gy1+1, 19)

M = []
for i in range(18):
    yc = int((edges_y[i]+edges_y[i+1])/2)
    line = []
    for j in range(4):
        xc = int((edges_x[j]+edges_x[j+1])/2)
        patch = blue[yc-4:yc+5, xc-15:xc+16]
        frac = patch.mean()
        line.append(1 if frac > 0.5 else 0)
    M.append(line)

print("grid x edges:", edges_x.astype(int))
print("matrix (#=present):")
for i, rowv in enumerate(M):
    print(f"{i+1:2d} " + "".join("#" if v else "." for v in rowv))
json.dump(M, open("E:/cmi-detect/.thesis_read/cells_matrix.json", "w"))
print("saved cells_matrix.json")
