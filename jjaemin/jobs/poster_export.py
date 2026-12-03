"""Poster helpers that need the processed data (run inside a Slurm job, never on the login node).

  stats  OUT                         -> OUT/label_stats.csv: annotated duct sizes per core, all splits
  export OUT CORE=RUN[,RUN...] ...   -> per core: <core>__image.jpg, __duct_gt.png, __ring_gt.png, __meta.json
                                        per run:  <core>__<run>__duct.png, __ring.png (stitched probability, uint8)
Only the bounding box of the duct-labelled stretch (+ pad) is written. Environment: RUNS, PROCESSED.
"""
import csv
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
from tcseg.data.splits import load_split
from tcseg.train import _resolve

RUNS = Path(os.environ["RUNS"])
PROCESSED = os.environ["PROCESSED"]


def stats(out: Path):
    split = load_split(_resolve("splits/split_v1.json"))
    where = {c: s for s in ("train", "val", "test") for c in split[s]}
    rows = []
    for c in CoreStore(PROCESSED):
        duct = np.asarray(c.duct)
        lab, n = ndimage.label(duct == 1)
        a = np.bincount(lab.ravel())[1:].astype(np.float64) if n else np.zeros(0)
        q = (lambda p: float(np.percentile(a, p))) if n else (lambda p: float("nan"))
        rows.append(dict(core=c.name, species=c.species, kind=c.duct_kind, split=where.get(c.name, "-"),
                         H=duct.shape[0], W=duct.shape[1], labelled_px=int((duct != 255).sum()),
                         n_ducts=int(n), duct_px=int(a.sum()), area_p10=q(10), area_median=q(50),
                         area_p90=q(90), area_mean=float(a.mean()) if n else float("nan"),
                         diam_median=float(np.sqrt(4 * q(50) / np.pi)) if n else float("nan")))
        print(rows[-1], flush=True)
    with open(out / "label_stats.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def export(out: Path, specs: list[str], pad: int = 64):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    by_run: dict[str, list[str]] = {}
    for s in specs:
        core, runs = s.split("=")
        for r in runs.split(","):
            by_run.setdefault(r, []).append(core)
    saved = set()
    for r, cores in by_run.items():
        model, cfg, epoch = load_run(RUNS / r, dev)
        store = CoreStore(PROCESSED, cores=cores)
        for name in cores:
            c = store[name]
            img = np.asarray(c.image); duct = np.asarray(c.duct); ring = np.asarray(c.ring)
            known = duct != 255
            ys = np.flatnonzero(known.any(axis=1)); xs = np.flatnonzero(known.any(axis=0))
            y0, y1 = max(int(ys[0]) - pad, 0), min(int(ys[-1]) + 1 + pad, duct.shape[0])
            x0, x1 = max(int(xs[0]) - pad, 0), min(int(xs[-1]) + 1 + pad, duct.shape[1])
            prob, nt = stitch(model, img, dev, 512, 384)
            for k, tag in ((0, "duct"), (1, "ring")):
                cv2.imwrite(str(out / f"{name}__{r}__{tag}.png"),
                            np.round(prob[k, y0:y1, x0:x1] * 255).astype(np.uint8))
            if name not in saved:
                bgr = cv2.cvtColor(np.ascontiguousarray(img[y0:y1, x0:x1]), cv2.COLOR_RGB2BGR)
                if max(bgr.shape[:2]) < 65000:
                    cv2.imwrite(str(out / f"{name}__image.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
                else:
                    cv2.imwrite(str(out / f"{name}__image.png"), bgr)
                cv2.imwrite(str(out / f"{name}__duct_gt.png"), np.ascontiguousarray(duct[y0:y1, x0:x1]))
                cv2.imwrite(str(out / f"{name}__ring_gt.png"), np.ascontiguousarray(ring[y0:y1, x0:x1]))
                (out / f"{name}__meta.json").write_text(json.dumps(dict(
                    core=name, species=c.species, kind=c.duct_kind, bbox=[y0, y1, x0, x1],
                    shape=list(duct.shape), pad=pad)))
                saved.add(name)
            print(f"exported {name} / {r} (epoch {epoch}): {nt} tiles, stretch {y1 - y0} x {x1 - x0} px", flush=True)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    mode, out = sys.argv[1], Path(sys.argv[2]).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    stats(out) if mode == "stats" else export(out, sys.argv[3:])
