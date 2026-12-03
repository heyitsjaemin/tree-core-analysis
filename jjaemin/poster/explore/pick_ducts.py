"""Candidate single ducts for the 'size dial' figure: nested outlines of the three Tversky settings."""
import sys
from pathlib import Path
import cv2, numpy as np
from scipy import ndimage

D = Path.home() / "tree-core-analysis/logs/fullcore/stretch"
RUNS = [("a30", "random_segformer_tv_a30b70_s0", (255, 203, 5)), ("a70", "random_segformer_s1", (230, 0, 126)),
        ("a90", "random_segformer_tv_a90b10_s0", (20, 60, 160))]
Z = 10

def load(core):
    img = cv2.cvtColor(cv2.imread(str(D / f"{core}__image.jpg")), cv2.COLOR_BGR2RGB)
    gt = cv2.imread(str(D / f"{core}__duct_gt.png"), cv2.IMREAD_UNCHANGED)
    pr = {k: cv2.imread(str(D / f"{core}__{r}__duct.png"), cv2.IMREAD_UNCHANGED) for k, r, _ in RUNS}
    return img, gt, pr

def outline(canvas, soft, color, thick):
    big = cv2.resize(soft.astype(np.float32), None, fx=Z, fy=Z, interpolation=cv2.INTER_CUBIC)
    cs, _ = cv2.findContours((big > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(canvas, cs, -1, color, thick, cv2.LINE_AA)

def render(img, gt, pr, cy, cx, half=30):
    y0, x0 = int(cy) - half, int(cx) - half
    sl = (slice(y0, y0 + 2 * half), slice(x0, x0 + 2 * half))
    big = cv2.resize(img[sl], None, fx=Z, fy=Z, interpolation=cv2.INTER_CUBIC)
    outline(big, (gt[sl] == 1), (255, 255, 255), 5)
    for k, r, col in RUNS:
        outline(big, pr[k][sl] / 255.0, col, 4)
    return big

if __name__ == "__main__":
    core = sys.argv[1]
    img, gt, pr = load(core)
    g = gt == 1; lg, n = ndimage.label(g)
    cents = ndimage.center_of_mass(g, lg, np.arange(1, n + 1)); areas = np.bincount(lg.ravel())[1:]
    lps = {k: ndimage.label(pr[k] > 127)[0] for k in pr}
    cands = []
    for i, (cy, cx) in enumerate(cents, start=1):
        if not (40 < cy < gt.shape[0] - 40 and 40 < cx < gt.shape[1] - 40):
            continue
        rat = {}
        for k in pr:
            ids = set(np.unique(lps[k][lg == i])) - {0}
            if len(ids) != 1:
                break
            comp = lps[k] == ids.pop()
            if len(set(np.unique(lg[comp])) - {0}) != 1:      # the blob covers this duct only
                break
            rat[k] = comp.sum() / areas[i - 1]
        else:
            cands.append((abs(rat["a70"] - 1.0) + abs(rat["a30"] - 0.6) + abs(rat["a90"] - 1.3), i, cy, cx, rat))
    cands.sort()
    print(core, "ducts", n, "usable", len(cands))
    tiles = []
    for score, i, cy, cx, rat in cands[:12]:
        print("duct %3d  y %4d x %5d  gt area %4d  ratio a30 %.2f a70 %.2f a90 %.2f" % (i, cy, cx, areas[i - 1], rat["a30"], rat["a70"], rat["a90"]))
        t = render(img, gt, pr, cy, cx)
        cv2.putText(t, f"{i}", (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3, cv2.LINE_AA)
        tiles.append(np.pad(t, ((4, 4), (4, 4), (0, 0)), constant_values=255))
    rows = [np.hstack(tiles[j:j + 4]) for j in range(0, len(tiles) - len(tiles) % 4, 4)]
    sheet = np.vstack(rows)
    out = Path(__file__).resolve().parent / f"_ducts_{core}.jpg"
    cv2.imwrite(str(out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88]); print("wrote", out, sheet.shape)
