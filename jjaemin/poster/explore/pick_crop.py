"""Find crops where the same ducts are found by the three Tversky settings, to show the size effect."""
import json, sys
from pathlib import Path
import cv2, numpy as np
from scipy import ndimage

D = Path.home() / "tree-core-analysis/logs/fullcore/stretch"
RUNS = [("a30", "random_segformer_tv_a30b70_s0"), ("a70", "random_segformer_s1"), ("a90", "random_segformer_tv_a90b10_s0")]

def load(core):
    img = cv2.cvtColor(cv2.imread(str(D / f"{core}__image.jpg")), cv2.COLOR_BGR2RGB)
    gt = cv2.imread(str(D / f"{core}__duct_gt.png"), cv2.IMREAD_UNCHANGED)
    pr = {k: cv2.imread(str(D / f"{core}__{r}__duct.png"), cv2.IMREAD_UNCHANGED) > 127 for k, r in RUNS}
    return img, gt, pr

if __name__ == "__main__":
    core, win, hwin = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); MIN_D = int(sys.argv[4])
    img, gt, pr = load(core)
    H, W = gt.shape
    g = gt == 1
    lg, n = ndimage.label(g)
    cents = ndimage.center_of_mass(g, lg, np.arange(1, n + 1))
    areas = np.bincount(lg.ravel())[1:]
    print(core, img.shape, "GT ducts", n, "median area", np.median(areas))
    cands = []
    for x0 in range(0, W - win, 20):
        for y0 in range(0, max(H - hwin, 1), 20):
            ids = [i + 1 for i, (cy, cx) in enumerate(cents) if x0 + 14 <= cx < x0 + win - 14 and y0 + 14 <= cy < y0 + hwin - 14]
            if len(ids) < MIN_D:
                continue
            sl = (slice(y0, y0 + hwin), slice(x0, x0 + win))
            if (gt[sl] == 255).mean() > 0.02:
                continue
            ok, ratios = True, {}
            for k in pr:
                p = pr[k][sl]; gg = lg[sl]
                found = len(set(np.unique(gg[p])) - {0})
                lp, npred = ndimage.label(p)
                if found < len(set(np.unique(gg)) - {0}) or npred != found:    # every duct found, no extra blobs
                    ok = False; break
                ratios[k] = p.sum() / max(g[sl].sum(), 1)
            if ok:
                cands.append((ratios["a90"] - ratios["a30"] - 2 * abs(ratios["a70"] - 1.0), len(ids), x0, y0, ratios))
    cands.sort(reverse=True)
    seen, top = [], []
    for c in cands:
        if all(abs(c[2] - s[2]) > win * 0.6 or abs(c[3] - s[3]) > hwin * 0.6 for s in seen):
            seen.append(c); top.append(c)
        if len(top) == 8:
            break
    for c in top:
        print("x0 %5d y0 %4d ducts %d  area ratio a30 %.2f  a70 %.2f  a90 %.2f" % (c[2], c[3], c[1], c[4]["a30"], c[4]["a70"], c[4]["a90"]))
    # contact sheet: rows = candidates, cols = annotation + 3 settings
    rows = []
    for c in top[:6]:
        x0, y0 = c[2], c[3]; sl = (slice(y0, y0 + hwin), slice(x0, x0 + win))
        tiles = []
        for mask in [g[sl]] + [pr[k][sl] for k in pr]:
            t = img[sl].copy()
            cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            big = cv2.resize(t, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            cs3, _ = cv2.findContours(cv2.resize(mask.astype(np.uint8), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(big, cs3, -1, (255, 0, 255), 2)
            tiles.append(big)
        rows.append(np.hstack([np.pad(t, ((4, 4), (4, 4), (0, 0)), constant_values=255) for t in tiles]))
    if rows:
        sheet = np.vstack(rows)
        out = Path(__file__).resolve().parent / f"_candidates_{core}.jpg"
        cv2.imwrite(str(out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print("wrote", out, sheet.shape)
