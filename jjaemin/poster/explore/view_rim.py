"""Zoomed views of a CSV-labelled core: label disc (white), ignore annulus (grey tint), raw prediction (magenta),
and the components the evaluator sees after masking the annulus (filled: green = touches a label, red = counted as false positive)."""
import json, sys
from pathlib import Path
import cv2, numpy as np
from scipy import ndimage
D = Path.home() / "tree-core-analysis/logs/fullcore/rimcheck"
core, run = sys.argv[1], "random_segformer_s1"
img = cv2.cvtColor(cv2.imread(str(D / f"{core}__image.jpg")), cv2.COLOR_BGR2RGB)
gt = cv2.imread(str(D / f"{core}__duct_gt.png"), cv2.IMREAD_UNCHANGED)
prob = cv2.imread(str(D / f"{core}__{run}__duct.png"), cv2.IMREAD_UNCHANGED)
raw = prob > 127; g = gt == 1
dp = raw & (gt != 255); lp, n = ndimage.label(dp)
sizes = ndimage.sum(dp, lp, np.arange(1, n + 1)); keep = np.isin(lp, np.flatnonzero(sizes >= 10) + 1)
lp, n = ndimage.label(keep)
touch = np.zeros(n + 1, bool); touch[np.unique(lp[g & keep])] = True; touch[0] = False
fp_mask = keep & ~touch[lp]; tp_mask = keep & touch[lp]
lg, ng = ndimage.label(g); cents = ndimage.center_of_mass(g, lg, np.arange(1, ng + 1))
Z, half = 8, 36
picks = [int(x) for x in sys.argv[2:]] or list(range(0, ng, max(ng // 12, 1)))[:12]
tiles = []
for i in picks:
    cy, cx = cents[i]; y0, x0 = max(int(cy) - half, 0), max(int(cx) - half, 0)
    sl = (slice(y0, y0 + 2 * half), slice(x0, x0 + 2 * half))
    t = img[sl].astype(np.float32)
    ig = gt[sl] == 255
    t[ig] = t[ig] * 0.55 + 70
    t[tp_mask[sl]] = t[tp_mask[sl]] * 0.45 + np.array([0, 150, 60]) * 0.55
    t[fp_mask[sl]] = t[fp_mask[sl]] * 0.35 + np.array([230, 30, 30]) * 0.65
    big = cv2.resize(t.clip(0, 255).astype(np.uint8), None, fx=Z, fy=Z, interpolation=cv2.INTER_NEAREST)
    for mask, col, th in ((g[sl], (255, 255, 255), 3), (raw[sl], (230, 0, 126), 3)):
        cs, _ = cv2.findContours(cv2.resize(mask.astype(np.uint8), None, fx=Z, fy=Z, interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(big, cs, -1, col, th, cv2.LINE_AA)
    if big.shape[:2] != (2 * half * Z, 2 * half * Z):
        continue
    tiles.append(np.pad(big, ((4, 4), (4, 4), (0, 0)), constant_values=255))
rows = [np.hstack(tiles[j:j + 4]) for j in range(0, len(tiles) - len(tiles) % 4, 4)]
sheet = np.vstack(rows); sheet = cv2.resize(sheet, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
out = Path(__file__).resolve().parent / f"_rim_{core}.jpg"
cv2.imwrite(str(out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88]); print("wrote", out, sheet.shape, "GT", ng, "pred comps", n, "FP comps", int((~touch[1:]).sum()))
