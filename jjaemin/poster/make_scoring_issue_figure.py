"""Evidence figure for the team (not for the poster): how the ignore ring around CSV-derived duct labels
turns one correctly predicted duct into a 'miss' and/or a 'false positive' under the current scoring."""
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

D = Path.home() / "tree-core-analysis/logs/fullcore/rimcheck"
HERE = Path(__file__).resolve().parent
core, run = "PLS0106A", "random_segformer_s1"
PICKS = [(0, "label hit, as intended"), (32, "inner piece under 10 px: duct counted as missed,\nouter piece counted as a false positive"),
         (112, "hit, plus an outer piece counted as a false positive"), (80, "one prediction over two labels: hit + false positive")]
img = cv2.cvtColor(cv2.imread(str(D / f"{core}__image.jpg")), cv2.COLOR_BGR2RGB)
gt = cv2.imread(str(D / f"{core}__duct_gt.png"), cv2.IMREAD_UNCHANGED)
raw = cv2.imread(str(D / f"{core}__{run}__duct.png"), cv2.IMREAD_UNCHANGED) > 127
g = gt == 1
dp = raw & (gt != 255); lp, n = ndimage.label(dp)
keep = np.isin(lp, np.flatnonzero(ndimage.sum(dp, lp, np.arange(1, n + 1)) >= 10) + 1); lp, n = ndimage.label(keep)
touch = np.zeros(n + 1, bool); touch[np.unique(lp[g & keep])] = True; touch[0] = False
fp, tp = keep & ~touch[lp], keep & touch[lp]
lg, ng = ndimage.label(g); cents = ndimage.center_of_mass(g, lg, np.arange(1, ng + 1))
Z, half = 12, 26
tiles = []
for i, _ in PICKS:
    cy, cx = cents[i]; y0, x0 = int(cy) - half, int(cx) - half
    sl = (slice(y0, y0 + 2 * half), slice(x0, x0 + 2 * half))
    t = img[sl].astype(np.float32)
    ig = gt[sl] == 255; t[ig] = t[ig] * 0.5 + 75
    t[tp[sl]] = t[tp[sl]] * 0.4 + np.array([0, 150, 60]) * 0.6
    t[fp[sl]] = t[fp[sl]] * 0.3 + np.array([230, 30, 30]) * 0.7
    big = cv2.resize(t.clip(0, 255).astype(np.uint8), None, fx=Z, fy=Z, interpolation=cv2.INTER_NEAREST)
    for mask, col, th in ((g[sl], (255, 255, 255), 4), (raw[sl], (230, 0, 126), 4)):
        cs, _ = cv2.findContours(cv2.resize(mask.astype(np.uint8), None, fx=Z, fy=Z, interpolation=cv2.INTER_NEAREST),
                                 cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(big, cs, -1, col, th, cv2.LINE_AA)
    tiles.append(big)
T = tiles[0].shape[0]; pad, cap_h, head_h = 16, 86, 150
W = 4 * T + 5 * pad
im = Image.new("RGB", (W, head_h + T + cap_h + pad), "#ffffff"); d = ImageDraw.Draw(im)
B = ImageFont.truetype("/usr/share/fonts/urw-base35/NimbusSans-Bold.otf", 34)
R = ImageFont.truetype("/usr/share/fonts/urw-base35/NimbusSans-Regular.otf", 27)
d.text((pad, 14), f"CSV-labelled core {core}: how the current scoring splits one predicted duct", font=B, fill="#0b0b0b")
keys = [("#ffffff", "label disc (CSV centroid + area, radius r-2)"), ("#9c9c9c", "ignore ring (r-2 .. r+2)"), ("#e6007e", "predicted duct"),
        ("#00963c", "scored as hit"), ("#e61e1e", "scored as false positive")]
x = pad
for col, lab in keys:
    d.rectangle([x, 74, x + 34, 100], fill=col, outline="#555555"); d.text((x + 44, 71), lab, font=R, fill="#0b0b0b")
    x += 44 + d.textlength(lab, font=R) + 34
for j, (t, (_, cap)) in enumerate(zip(tiles, PICKS)):
    x0 = pad + j * (T + pad)
    im.paste(Image.fromarray(t), (x0, head_h))
    d.multiline_text((x0, head_h + T + 8), cap, font=R, fill="#0b0b0b", spacing=4)
im = im.resize((im.width // 2, im.height // 2), Image.LANCZOS)
im.save(HERE / "scoring_issue_csv_cores.png"); print("wrote", HERE / "scoring_issue_csv_cores.png", im.size)
