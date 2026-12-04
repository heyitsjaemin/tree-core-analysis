"""Does a per-core duct threshold fix the per-core size error?

For every held-out core with outlined ducts (validation + test), the duct probability map of a run is stitched once
(whole core, 512-px tiles, stride 384, Hann blending) and its duct-labelled stretch is saved. Each core is then cut
into two halves at a column that touches no annotated duct. A threshold is chosen on one half so that predicted duct
area matches the annotated area there, and it is applied to the OTHER half; both directions are pooled. Two kinds
of correction are tried: (a) the probability threshold, (b) an outline offset in pixels (the mask at threshold 0.5 is
grown or shrunk by a signed distance, in steps of 0.25 px). Three ways of choosing the value: from 5 outlined ducts,
from 10 outlined ducts (windows around randomly chosen ducts, 5 draws each), or from every duct in the half.
The baseline is the fixed threshold 0.5 with no offset on exactly the same halves.
Scores are those of eval_objects.py (tile_counts): any-overlap detection, one-to-one IoU >= 0.5, area ratio.

usage: python size_calibration.py OUT RUN [RUN ...]            stitch + analyse   (environment: RUNS, PROCESSED)
       python size_calibration.py --analyze OUT RUN [RUN ...]   analyse again from the saved maps
"""
import csv
import json
import os
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

import duct_matching as om
from eval_objects import tile_counts

GRID_T = [round(0.05 * i, 2) for i in range(2, 20)]        # thresholds 0.10 .. 0.95
GRID_O = [round(-3 + 0.25 * i, 2) for i in range(25)]      # outline offsets -3 .. +3 px (positive = grow)
PAD, WIN, REPS, MIN_PX = 64, 12, 5, 10
BASE = "fixed 0.5"
MODES = [BASE] + [f"{m}: {k}" for m in ("threshold", "offset") for k in ("5 ducts", "10 ducts", "half core")]


def export(out, runs):
    import torch
    from compare_runs import load_run
    from infer_core import stitch
    from tcseg.data import CoreStore
    from tcseg.data.splits import load_split
    from tcseg.train import _resolve
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    maps = out / "maps"; maps.mkdir(parents=True, exist_ok=True)
    meta = {}
    for run in runs:
        model, cfg, epoch = load_run(Path(os.environ["RUNS"]) / run, dev)
        split = load_split(_resolve(cfg["data"]["split"]))
        for part in ("val", "test"):
            store = CoreStore(os.environ["PROCESSED"], cores=split[part])
            for name in store.names:
                c = store[name]
                if c.duct_kind != "roi":
                    continue
                duct = np.asarray(c.duct)
                known = duct != 255
                ys = np.flatnonzero(known.any(axis=1)); xs = np.flatnonzero(known.any(axis=0))
                y0, y1 = max(int(ys[0]) - PAD, 0), min(int(ys[-1]) + 1 + PAD, duct.shape[0])
                x0, x1 = max(int(xs[0]) - PAD, 0), min(int(xs[-1]) + 1 + PAD, duct.shape[1])
                prob, nt = stitch(model, np.asarray(c.image), dev, cfg["data"]["crop"], 384)
                cv2.imwrite(str(maps / f"{name}__{run}__duct.png"), np.round(prob[0, y0:y1, x0:x1] * 255).astype(np.uint8))
                cv2.imwrite(str(maps / f"{name}__duct_gt.png"), np.ascontiguousarray(duct[y0:y1, x0:x1]))
                meta[name] = dict(species=c.species, split=part, bbox=[y0, y1, x0, x1])
                print(f"stitched {run} {part} {name}: {nt} tiles (epoch {epoch}, {dev.type})", flush=True)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    (out / "cores.json").write_text(json.dumps(meta, indent=1))


def area_ratio(lab, score, th):
    """Predicted / annotated duct pixels on the scored part of lab, specks under MIN_PX dropped (as in tile_counts)."""
    dp = (score > th) & (lab != 255)
    lp, n = ndimage.label(dp)
    if n:
        keep = np.bincount(lp.ravel(), minlength=n + 1) >= MIN_PX; keep[0] = False
        dp = keep[lp]
    g = int((lab == 1).sum())
    return dp.sum() / g if g else float("nan")


def pick(grid, ratios):
    err = [abs(np.log(r)) if r > 0 else np.inf for r in ratios]
    return grid[int(np.argmin(err))]


def analyse_core(name, gt, prob):
    g = gt == 1
    lg, n = ndimage.label(g)
    cx = np.array([c[1] for c in ndimage.center_of_mass(g, lg, np.arange(1, n + 1))])
    boxes = ndimage.find_objects(lg)
    near_duct = ndimage.binary_dilation(g.any(axis=0), iterations=WIN)
    cand = np.flatnonzero(~near_duct & (gt != 255).any(axis=0))
    xs = int(cand[np.argmin(np.abs(cand - np.median(cx)))])                 # split column: touches no annotated duct
    # two "scores" that tile_counts can threshold: the probability itself, and the signed distance to the outline of the
    # 0.5 mask (positive inside). score > -offset grows the mask by `offset` px; offset 0 is the 0.5 mask itself.
    base = prob > 0.5
    sdist = np.where(base, ndimage.distance_transform_edt(base) - 0.5,
                     -(ndimage.distance_transform_edt(~base) - 0.5)).astype(np.float32)
    methods = {"threshold": (prob, GRID_T, lambda v: v), "offset": (sdist, GRID_O, lambda v: -v)}   # value -> cut on score
    halves = []
    for side in (0, 1):                                                    # 0 = left of the split, 1 = right
        lab = gt.copy()
        if side == 0:
            lab[:, xs:] = 255
        else:
            lab[:, :xs] = 255
        halves.append((lab, [i + 1 for i in range(n) if (cx[i] >= xs) == bool(side)]))
    res = {m: [] for m in MODES}                                           # per mode: counts on the half NOT used to choose
    chosen = {m: [] for m in MODES}
    for side in (0, 1):
        lab_cal, ids_cal = halves[side]
        lab_ev = halves[1 - side][0]
        cols = np.flatnonzero((lab_cal != 255).any(axis=0)); slc = (slice(None), slice(int(cols[0]), int(cols[-1]) + 1))
        cols = np.flatnonzero((lab_ev != 255).any(axis=0)); sle = (slice(None), slice(int(cols[0]), int(cols[-1]) + 1))
        rng = np.random.default_rng(zlib.crc32(f"{name}-{side}".encode()))
        draws = {k: [rng.choice(ids_cal, size=min(k, len(ids_cal)), replace=False) for _ in range(REPS)] for k in (5, 10)}
        picks = {BASE: [("threshold", 0.5)]}
        for mname, (score, grid, cut) in methods.items():
            picks[f"{mname}: half core"] = [(mname, pick(grid, [area_ratio(lab_cal[slc], score[slc], cut(v)) for v in grid]))]
            for k in (5, 10):
                picks[f"{mname}: {k} ducts"] = []
                for ids in draws[k]:
                    wins = [(slice(max(boxes[i - 1][0].start - WIN, 0), boxes[i - 1][0].stop + WIN),
                             slice(max(boxes[i - 1][1].start - WIN, 0), boxes[i - 1][1].stop + WIN)) for i in ids]
                    gpx = sum(int((lab_cal[w] == 1).sum()) for w in wins)
                    picks[f"{mname}: {k} ducts"].append((mname, pick(grid, [
                        sum(int(((score[w] > cut(v)) & (lab_cal[w] != 255)).sum()) for w in wins) / gpx for v in grid])))
        cache = {}
        for mode, pl in picks.items():
            for mname, v in pl:
                if (mname, v) not in cache:
                    score, _, cut = methods[mname]
                    c = tile_counts(lab_ev[sle], score[sle], cut(v), MIN_PX, [0.5], 0.5, om)
                    cache[(mname, v)] = dict(tp=c["oo"][0.5][0], fp=c["oo"][0.5][1], fn=c["oo"][0.5][2], found=c["ao"][0],
                                             useful=c["ao"][1], n_gt=c["ao"][2], n_pred=c["ao"][3], gt_px=c["gt_px"], pr_px=c["pr_px"])
                res[mode].append(cache[(mname, v)]); chosen[mode].append(v)
    # duct-level size pairs at the fixed threshold: annotated duct <-> the one predicted blob that covers it and nothing else
    dp = base & (gt != 255)
    lp, n_p = ndimage.label(dp)
    if n_p:
        keep = np.bincount(lp.ravel(), minlength=n_p + 1) >= MIN_PX; keep[0] = False
        lp, n_p = ndimage.label(keep[lp])
    both = (lg > 0) & (lp > 0)
    links = np.unique(np.stack([lg[both], lp[both]], axis=1), axis=0) if both.any() else np.zeros((0, 2), int)
    g_deg = np.bincount(links[:, 0], minlength=n + 1); p_deg = np.bincount(links[:, 1], minlength=n_p + 1)
    ga = np.bincount(lg.ravel(), minlength=n + 1); pa = np.bincount(lp.ravel(), minlength=n_p + 1)
    inter = np.bincount(lg[both] * (n_p + 1) + lp[both], minlength=(n + 1) * (n_p + 1)).reshape(n + 1, n_p + 1) if both.any() else None
    pairs = [[int(ga[i]), int(pa[j]), float(inter[i, j] / (ga[i] + pa[j] - inter[i, j]))]
             for i, j in links if g_deg[i] == 1 and p_deg[j] == 1]
    return dict(n_gt=int(n), split_col=xs, ducts_left=len(halves[0][1]), ducts_right=len(halves[1][1]),
                n_missed=int((g_deg[1:] == 0).sum()), pairs=pairs,
                median_width=float(np.sqrt(4 * np.median(np.bincount(lg.ravel())[1:]) / np.pi)),
                chosen=chosen, counts=res,
                area_vs_threshold={str(v): area_ratio(gt, prob, v) for v in GRID_T},
                area_vs_offset={str(v): area_ratio(gt, sdist, -v) for v in GRID_O})


def pooled(items):
    s = {k: sum(c[k] for c in items) for k in items[0]}
    p = s["tp"] / (s["tp"] + s["fp"]) if s["tp"] + s["fp"] else 0.0
    r = s["tp"] / (s["tp"] + s["fn"]) if s["tp"] + s["fn"] else 0.0
    dp = s["useful"] / s["n_pred"] if s["n_pred"] else 0.0
    dr = s["found"] / s["n_gt"] if s["n_gt"] else 0.0
    return dict(inst_F1=2 * p * r / (p + r) if p + r else 0.0, det_F1=2 * dp * dr / (dp + dr) if dp + dr else 0.0,
                area_ratio=s["pr_px"] / s["gt_px"] if s["gt_px"] else float("nan"))


def analyse(out, runs):
    meta = json.loads((out / "cores.json").read_text())
    rows, full = [], {}
    for run in runs:
        full[run] = {}
        for name, m in meta.items():
            gt = cv2.imread(str(out / "maps" / f"{name}__duct_gt.png"), cv2.IMREAD_UNCHANGED)
            prob = cv2.imread(str(out / "maps" / f"{name}__{run}__duct.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
            r = analyse_core(name, gt, prob)
            full[run][name] = dict(species=m["species"], split=m["split"], **r)
            for mode in MODES:
                rows.append(dict(run=run, core=name, species=m["species"], split=m["split"], n_gt=r["n_gt"],
                                 median_width=round(r["median_width"], 1), mode=mode,
                                 chosen_mean=round(float(np.mean(r["chosen"][mode])), 3), **pooled(r["counts"][mode])))
            print(f"{run} {name}: half-core threshold {r['chosen']['threshold: half core']}, offset {r['chosen']['offset: half core']} px", flush=True)
    (out / "size_calibration.json").write_text(json.dumps(full, indent=1))
    with open(out / "size_calibration_per_core.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary = []
    for run in runs:
        for part in ("val", "test", "val+test"):
            cores = [n for n, m in meta.items() if m["split"] in part.split("+")]
            if not cores:
                continue
            for mode in MODES:
                items = [c for n in cores for c in full[run][n]["counts"][mode]]
                per = [pooled(full[run][n]["counts"][mode])["area_ratio"] for n in cores]
                width = [full[run][n]["median_width"] for n in cores]
                summary.append(dict(run=run, cores=part, n_cores=len(cores), mode=mode, **pooled(items),
                                    core_area_min=min(per), core_area_max=max(per),
                                    core_area_mean_abs_log=float(np.mean(np.abs(np.log(per)))),
                                    r_width_vs_area=float(np.corrcoef(width, per)[0, 1]) if len(cores) > 2 else float("nan")))
    with open(out / "size_calibration_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    print(f"\n{'run':22s} {'cores':9s} {'correction chosen from':22s} | det F1  inst F1  area | per-core area: min   max  mean|log|  r(width, area)")
    for s in summary:
        print(f"{s['run']:22s} {s['cores']:9s} {s['mode']:22s} | {s['det_F1']:.3f}   {s['inst_F1']:.3f}   {s['area_ratio']:.2f} |"
              f"                {s['core_area_min']:.2f}  {s['core_area_max']:.2f}   {s['core_area_mean_abs_log']:.3f}     {s['r_width_vs_area']:+.2f}")


if __name__ == "__main__":
    args = sys.argv[1:]
    only = args[0] == "--analyze"
    if only:
        args = args[1:]
    out = Path(args[0]).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if not only:
        export(out, args[1:])
    analyse(out, args[1:])
