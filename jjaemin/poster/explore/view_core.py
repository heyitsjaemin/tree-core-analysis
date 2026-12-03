"""Zoomed annotation (white) vs prediction (magenta) for ducts of one exported core stretch."""
import sys
from pathlib import Path
import cv2, numpy as np
from scipy import ndimage
D = Path.home() / "tree-core-analysis/logs/fullcore/stretch"
core, run = sys.argv[1], sys.argv[2]
img = cv2.cvtColor(cv2.imread(str(D / f"{core}__image.jpg")), cv2.COLOR_BGR2RGB)
gt = cv2.imread(str(D / f"{core}__duct_gt.png"), cv2.IMREAD_UNCHANGED)
prob = cv2.imread(str(D / f"{core}__{run}__duct.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
g = gt == 1; lg, n = ndimage.label(g); cents = ndimage.center_of_mass(g, lg, np.arange(1, n + 1)); areas = np.bincount(lg.ravel())[1:]
p = prob > 0.5; lp, npred = ndimage.label(p); pa = np.bincount(lp.ravel())
Z, half = 10, 24
tiles, ratios = [], []
for i in range(0, n, max(n // 12, 1)):
    cy, cx = cents[i]
    if not (half < cy < gt.shape[0] - half and half < cx < gt.shape[1] - half):
        continue
    ids = set(np.unique(lp[lg == i + 1])) - {0}
    r = sum(pa[j] for j in ids) / areas[i] if ids else 0.0
    sl = (slice(int(cy) - half, int(cy) + half), slice(int(cx) - half, int(cx) + half))
    big = cv2.resize(img[sl], None, fx=Z, fy=Z, interpolation=cv2.INTER_CUBIC)
    for m, col, th in ((g[sl].astype(np.float32), (255, 255, 255), 4), (prob[sl], (230, 0, 126), 4)):
        mm = cv2.resize(m, None, fx=Z, fy=Z, interpolation=cv2.INTER_CUBIC) > 0.5
        cs, _ = cv2.findContours(mm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(big, cs, -1, col, th, cv2.LINE_AA)
    cv2.putText(big, f"gt {areas[i]}px  pred/gt {r:.2f}", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    tiles.append(np.pad(big, ((3, 3), (3, 3), (0, 0)), constant_values=255)); ratios.append(r)
    if len(tiles) == 12: break
rows = [np.hstack(tiles[j:j + 4]) for j in range(0, len(tiles) - len(tiles) % 4, 4)]
sheet = cv2.resize(np.vstack(rows), None, fx=0.8, fy=0.8, interpolation=cv2.INTER_AREA)
out = Path(__file__).resolve().parent / f"_view_{core}.jpg"
cv2.imwrite(str(out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
allr = []
for i in range(n):
    ids = set(np.unique(lp[lg == i + 1])) - {0}
    if ids: allr.append(sum(pa[j] for j in ids) / areas[i])
print(core, "GT ducts", n, "median gt area", np.median(areas), "| matched", len(allr), "median pred/gt area", round(float(np.median(allr)), 2), "| wrote", out, sheet.shape)
