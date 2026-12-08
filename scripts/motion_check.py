"""Estimate belt direction and per-frame displacement from label centroids (no images needed)."""
import numpy as np, pathlib, sys
from visualize import load_polys
def cents(path):
    return {i: (cid, p.mean(0)) for i, (cid, p) in enumerate(load_polys(path))}
base = pathlib.Path("data/raw/a1/train/labels"); fr = list(range(396, 546)); W, H = 3840, 2160
dx, dy = [], []
for f in fr[:-1]:
    a = cents(base / f"a1_train4_{f:05d}.txt"); b = cents(base / f"a1_train4_{f+1:05d}.txt")
    A = np.array([c for _, c in a.values()]) * [W, H]; B = np.array([c for _, c in b.values()]) * [W, H]
    for pa in A:
        d = B - pa; j = np.argmin(np.hypot(d[:, 0], d[:, 1])); 
        if np.hypot(*d[j]) < 150: dx.append(d[j, 0]); dy.append(d[j, 1])
dx, dy = np.array(dx), np.array(dy)
print(f"matches: {len(dx)}  median dx={np.median(dx):.1f}px  dy={np.median(dy):.1f}px  (per frame, 3840x2160 coords)")
print(f"dx IQR: {np.percentile(dx,25):.1f}..{np.percentile(dx,75):.1f}   dy IQR: {np.percentile(dy,25):.1f}..{np.percentile(dy,75):.1f}")
allc = []
for f in fr: allc += [c for _, c in cents(base / f"a1_train4_{f:05d}.txt").values()]
allc = np.array(allc) * [W, H]; print("centroid x range: %.0f..%.0f   y range: %.0f..%.0f" % (allc[:,0].min(), allc[:,0].max(), allc[:,1].min(), allc[:,1].max()))
