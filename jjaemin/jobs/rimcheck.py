"""Do the ignore rims around CSV-derived duct circles split predictions into extra 'false positives'?

CSV-only ducts are labelled as a disc of radius r-2 (duct) inside an ignore annulus out to r+2 (labels.py, RIM = 2).
The evaluator drops predicted pixels on ignore before labelling components, so the part of a predicted duct that
reaches past the annulus becomes its own component and cannot touch any annotated duct.
For each core: standard counts, the number of unmatched predicted components that belong to the same raw
predicted blob as an annotated duct (rim fragments), and the any-overlap scores when blobs are labelled before
the rim is masked (rim-aware). Also writes the stretch (image, labels, probability) for a visual check.

usage: python rimcheck.py OUT RUN CORE [CORE ...]        (environment: RUNS, PROCESSED)
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import ndimage

from compare_runs import load_run
from infer_core import stitch
from tcseg.data import CoreStore

RUNS = Path(os.environ["RUNS"]); PROCESSED = os.environ["PROCESSED"]
out = Path(sys.argv[1]).expanduser(); out.mkdir(parents=True, exist_ok=True)
run, cores = sys.argv[2], sys.argv[3:]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, cfg, epoch = load_run(RUNS / run, dev)
store = CoreStore(PROCESSED, cores=cores)
S8 = np.ones((3, 3), bool)
res = {}
for name in cores:
    c = store[name]
    img = np.asarray(c.image); duct = np.asarray(c.duct)
    prob, nt = stitch(model, img, dev, 512, 384)
    raw = prob[0] > 0.5
    gt = duct == 1
    lg, n_g = ndimage.label(gt)
    # rim = ignore pixels close to an annotated duct (the annulus), as opposed to ignore outside the stretch
    rim = (duct == 255) & ndimage.binary_dilation(gt, structure=S8, iterations=6)
    # --- standard protocol (what eval_objects.py does)
    dp = raw & (duct != 255)
    lp, n_p = ndimage.label(dp)
    sizes = ndimage.sum(dp, lp, np.arange(1, n_p + 1)) if n_p else np.zeros(0)
    keep = np.flatnonzero(sizes >= 10) + 1
    dp = np.isin(lp, keep); lp, n_p = ndimage.label(dp)
    touch_gt = np.zeros(n_p + 1, bool); touch_gt[np.unique(lp[gt & dp])] = True; touch_gt[0] = False
    found = np.zeros(n_g + 1, bool); found[np.unique(lg[gt & dp])] = True; found[0] = False
    useful, n_found = int(touch_gt.sum()), int(found.sum())
    # --- raw blobs: predicted pixels inside the stretch, rim included (so a duct stays one blob)
    rawv = raw & ((duct != 255) | rim)
    lr, n_r = ndimage.label(rawv)
    blob_has_gt = np.zeros(n_r + 1, bool); blob_has_gt[np.unique(lr[gt & rawv])] = True; blob_has_gt[0] = False
    # blob of every standard component (take the blob id at one of its pixels)
    comp_blob = np.zeros(n_p + 1, np.int64)
    idx = ndimage.maximum_position(dp, lp, np.arange(1, n_p + 1)) if n_p else []
    for k, (y, x) in enumerate(idx, start=1):
        comp_blob[k] = lr[y, x]
    fp = ~touch_gt; fp[0] = False
    frag = fp & blob_has_gt[comp_blob]
    area = np.bincount(lp.ravel(), minlength=n_p + 1)
    # --- rim-aware any-overlap: one predicted object per raw blob with >= 10 valid px
    valid_px = np.bincount(lr[dp | (rawv & (duct != 255))].ravel(), minlength=n_r + 1)
    blobs = np.flatnonzero(valid_px >= 10); blobs = blobs[blobs > 0]
    useful_r = int(blob_has_gt[blobs].sum()); n_pr = len(blobs)
    f1 = lambda p, r: 2 * p * r / (p + r) if p + r else 0.0
    P, R = useful / max(n_p, 1), n_found / max(n_g, 1)
    Pr = useful_r / max(n_pr, 1)
    r = dict(core=name, species=c.species, kind=c.duct_kind, run=run, epoch=int(epoch), tiles=nt,
             n_gt=int(n_g), n_pred=int(n_p), found=n_found, useful=useful, P=P, R=R, F1=f1(P, R),
             fp=int(fp.sum()), fp_rim_fragments=int(frag.sum()), fp_free=int(fp.sum() - frag.sum()),
             fragment_px=int(area[frag].sum()), free_fp_px=int(area[fp & ~frag].sum()),
             gt_px=int(gt.sum()), pred_px=int(dp.sum()), rim_px=int(rim.sum()), pred_px_on_rim=int((raw & rim).sum()),
             n_pred_rimaware=n_pr, P_rimaware=Pr, F1_rimaware=f1(Pr, R),
             gt_area_median=float(np.median(np.bincount(lg.ravel())[1:])) if n_g else float("nan"))
    res[name] = r
    print(json.dumps(r), flush=True)
    known = duct != 255
    ys = np.flatnonzero((known | rim).any(axis=1)); xs = np.flatnonzero(known.any(axis=0))
    y0, y1, x0, x1 = max(int(ys[0]) - 32, 0), int(ys[-1]) + 33, max(int(xs[0]) - 32, 0), int(xs[-1]) + 33
    cv2.imwrite(str(out / f"{name}__image.jpg"), cv2.cvtColor(np.ascontiguousarray(img[y0:y1, x0:x1]), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(out / f"{name}__duct_gt.png"), np.ascontiguousarray(duct[y0:y1, x0:x1]))
    cv2.imwrite(str(out / f"{name}__{run}__duct.png"), np.round(prob[0, y0:y1, x0:x1] * 255).astype(np.uint8))
    (out / f"{name}__meta.json").write_text(json.dumps(dict(core=name, species=c.species, kind=c.duct_kind,
                                                            bbox=[y0, y1, x0, x1], shape=list(duct.shape))))
(out / f"rimcheck_{run}.json").write_text(json.dumps(res, indent=1))
