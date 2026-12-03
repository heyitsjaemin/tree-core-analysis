"""Discussion panel figure: the same ducts outlined by three duct-loss settings (nested outlines) and the annotation.

Crops come from validation core PIMOpilot_p02_t12 (stitched whole-core predictions exported by the GPU job).
usage: python poster/make_size_dial.py [--opaque] [--ratios 0.60,1.02,1.31]
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.patches import FancyBboxPatch
from scipy import ndimage

HERE = Path(__file__).resolve().parent
D = Path.home() / "tree-core-analysis/logs/fullcore/stretch"
CORE = "PIMOpilot_p02_t12"
DUCTS = [31, 33, 2]                     # component ids in the annotation of the exported stretch
HALF = 21                               # crop half-size in px
# validated on the wood tone (#d8b78f): CVD separation 10.6, all hard checks pass; identity also by label + nesting
SERIES = [("a30", "random_segformer_tv_a30b70_s0", "#1c4fb5", r"$\alpha/\beta$ = 0.3/0.7"),
          ("a70", "random_segformer_s1", "#e6007e", r"0.7/0.3 (ours)"),
          ("a90", "random_segformer_tv_a90b10_s0", "#006300", r"0.9/0.1")]
INK, INK2, WOOD = "#0b0b0b", "#3f4854", "#d8b78f"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surface", default="#e5ebf3")
    ap.add_argument("--opaque", action="store_true")
    ap.add_argument("--ratios", default="0.60,1.02,1.31", help="validation area ratio of the three settings")
    ap.add_argument("--tag", default="", help="suffix for the output file name, e.g. _corrected")
    ap.add_argument("--note", default="area = predicted ÷ annotated, validation")
    a = ap.parse_args()
    ratios = a.ratios.split(",")
    img = cv2.cvtColor(cv2.imread(str(D / f"{CORE}__image.jpg")), cv2.COLOR_BGR2RGB)
    gt = cv2.imread(str(D / f"{CORE}__duct_gt.png"), cv2.IMREAD_UNCHANGED)
    pr = {k: cv2.imread(str(D / f"{CORE}__{r}__duct.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
          for k, r, _, _ in SERIES}
    g = gt == 1
    lg, n = ndimage.label(g)
    cents = ndimage.center_of_mass(g, lg, np.arange(1, n + 1))

    plt.rcParams.update({"font.family": ["Nimbus Sans", "DejaVu Sans"], "mathtext.fontset": "dejavusans"})
    W, H = 12.5, 2.62
    fig = plt.figure(figsize=(W, H), dpi=300)
    fig.patch.set_facecolor(a.surface); fig.patch.set_alpha(1.0 if a.opaque else 0.0)
    side = 2.34 / W; gap = 0.10 / W; x0 = 0.012; y0 = (H - 2.34) / 2 / H; hh = 2.34 / H
    for j, d in enumerate(DUCTS):
        cy, cx = (int(round(v)) for v in cents[d - 1])
        sl = (slice(cy - HALF, cy + HALF), slice(cx - HALF, cx + HALF))
        ax = fig.add_axes([x0 + j * (side + gap), y0, side, hh])
        ax.imshow(img[sl], interpolation="bicubic", extent=(0, 2 * HALF, 2 * HALF, 0))
        UP = 6                                                  # contour on a 6x finer grid for smooth outlines
        fine = lambda m: cv2.resize(m.astype(np.float32), None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC)
        yy, xx = (np.mgrid[0:2 * HALF * UP, 0:2 * HALF * UP] + 0.5) / UP
        soft = fine(ndimage.gaussian_filter(g[sl].astype(np.float32), 0.8))
        c = ax.contour(xx, yy, soft, levels=[0.5], colors="white", linewidths=3.0)
        c.set_path_effects([pe.Stroke(linewidth=5.2, foreground="#000000", alpha=0.55), pe.Normal()])
        for k, _, col, _ in SERIES:
            ax.contour(xx, yy, fine(ndimage.gaussian_filter(pr[k][sl], 0.5)), levels=[0.5], colors=col, linewidths=3.0)
        ax.set_xlim(0, 2 * HALF); ax.set_ylim(2 * HALF, 0)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if j == 0:                                              # 0.1 mm at 2400 dpi = 9.45 px
            bx, by = 3.0, 2 * HALF - 3.4
            ax.plot([bx, bx + 9.45], [by, by], color="white", lw=3.2, solid_capstyle="butt",
                    path_effects=[pe.Stroke(linewidth=5.2, foreground="#000000", alpha=0.55), pe.Normal()])
            ax.text(bx + 4.7, by - 1.5, "0.1 mm", color="white", fontsize=13.5, ha="center", va="bottom",
                    path_effects=[pe.withStroke(linewidth=2.6, foreground="#000000", alpha=0.6)])

    # legend: keys drawn on a wood-coloured swatch so every line looks as it does in the crops
    lx = x0 + 3 * side + 2 * gap + 0.022
    fig.text(lx, 0.895, "Same ducts, three loss settings", fontsize=18.5, fontweight="bold", color=INK, va="center")
    rows = [("white", "annotation", None)] + [(col, lab, r) for (_, _, col, lab), r in zip(SERIES, ratios)]
    kw, kh = 0.56 / W, 0.29 / H
    for i, (col, lab, r) in enumerate(rows):
        yc = 0.705 - i * 0.172
        fig.patches.append(FancyBboxPatch((lx, yc - kh / 2), kw, kh, boxstyle="round,pad=0,rounding_size=0.004",
                                          transform=fig.transFigure, facecolor=WOOD, edgecolor="none"))
        ln = plt.Line2D([lx + 0.006, lx + kw - 0.006], [yc, yc], transform=fig.transFigure, color=col, lw=3.0,
                        solid_capstyle="round")
        if col == "white":
            ln.set_path_effects([pe.Stroke(linewidth=5.2, foreground="#000000", alpha=0.55), pe.Normal()])
        fig.lines.append(ln)
        txt = lab if r is None else f"{lab}:  {r}× area"
        fig.text(lx + kw + 0.011, yc, txt, fontsize=16.5, color=INK, va="center_baseline",
                 fontweight="bold" if "ours" in lab else "normal")
    fig.text(lx, 0.04, a.note, fontsize=13.5, color=INK2, va="bottom")
    out = HERE / f"size_dial{a.tag}{'_opaque' if a.opaque else ''}.png"
    fig.savefig(out, dpi=300, transparent=not a.opaque, facecolor=fig.get_facecolor() if a.opaque else "none")
    print("wrote", out)


if __name__ == "__main__":
    main()
