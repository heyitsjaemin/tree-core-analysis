"""Whole-core duct scores under two component rules, from one inference pass per core.

standard   upstream eval_objects.py --full-core: predicted pixels on ignore are dropped BEFORE components are
           labelled, so the ignore annulus around a CSV-derived duct circle (labels.py, RIM = 2) cuts a predicted
           duct into an inner piece and outer pieces; the outer pieces count as false positives and an inner
           piece under 10 px is discarded as a speck (the duct then counts as missed).
rim-aware  components are labelled with the annulus kept (ignore pixels within RIM_REACH px of an annotated duct),
           the 10-px speck filter uses the whole blob, blobs without any scored pixel are dropped, and overlap /
           IoU / pixel sums are still taken on scored (non-ignore) pixels only.

usage: python eval_rimaware.py --out DIR --splits val test --runs RUNS/a [RUNS/b ...]
writes DIR/<split>/<run>_rim.json: {"standard": {group: scores}, "rim": {group: scores}, "cores": {...}}
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

import duct_matching as om
from compare_runs import load_run
from eval_objects import Acc, tile_counts
from infer_core import stitch
from tcseg.data import CoreStore
from tcseg.data.splits import load_split
from tcseg.train import _resolve

S8 = np.ones((3, 3), bool)
RIM_REACH = 6                         # px: the annulus spans r-2 .. r+2 around a disc of radius r-2


def rim_counts(duct, prob, th, min_px, thrs, main_thr):
    dg = duct == 1
    scored = duct != 255
    rim = (~scored) & ndimage.binary_dilation(dg, structure=S8, iterations=RIM_REACH)
    conn = (prob > th) & (scored | rim)
    lc, n_c = ndimage.label(conn)
    if n_c:
        size = np.bincount(lc.ravel(), minlength=n_c + 1)
        n_scored = np.bincount(lc[scored], minlength=n_c + 1)
        keep = (size >= min_px) & (n_scored > 0); keep[0] = False
        remap = np.zeros(n_c + 1, np.int32); remap[keep] = np.arange(1, int(keep.sum()) + 1)
        lp = remap[lc]; n_p = int(keep.sum())
    else:
        lp, n_p = lc, 0
    lp = np.where(scored, lp, 0)                                   # score on non-ignore pixels only
    dp = lp > 0
    lg, n_g = ndimage.label(dg)
    found, useful, _ = om.any_overlap(lg, n_g, lp, n_p)
    oo, pairs = {}, []
    for t in thrs:
        tp, fp, fn, pr = om.match_one(lg, n_g, lp, n_p, t)
        oo[t] = (tp, fp, fn)
        if t == main_thr:
            pairs = pr
    return {"oo": oo, "pairs": pairs, "ao": (found, useful, n_g, n_p),
            "gt_px": int(dg.sum()), "pr_px": int(dp.sum()),
            "inter": int((dg & dp).sum()), "union": int((dg | dp).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--splits", nargs="+", default=["val"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=384)
    a = ap.parse_args()
    thrs = [0.1, 0.3, 0.5, 0.7]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for run in map(Path, a.runs):
        model, cfg, epoch = load_run(run, dev)
        th, min_px, C = cfg["val"]["threshold"], cfg["val"]["min_duct_px"], cfg["data"]["crop"]
        processed = Path(os.environ.get("PROCESSED") or _resolve(cfg["data"]["processed"]))
        split_def = load_split(_resolve(cfg["data"]["split"]))
        for split in a.splits:
            out = Path(a.out).expanduser() / split; out.mkdir(parents=True, exist_ok=True)
            store = CoreStore(processed, cores=split_def[split])
            groups = {p: {} for p in ("standard", "rim")}
            cores = {}
            for name in store.names:
                c = store[name]
                prob, nt = stitch(model, np.asarray(c.image), dev, C, a.stride)
                duct = np.asarray(c.duct)
                cnt = {"standard": tile_counts(duct, prob[0], th, min_px, thrs, 0.5, om),
                       "rim": rim_counts(duct, prob[0], th, min_px, thrs, 0.5)}
                cores[name] = {"species": c.species, "kind": c.duct_kind}
                for p, k in cnt.items():
                    for g in ("all", f"{c.duct_kind} cores", f"species {c.species}"):
                        groups[p].setdefault(g, Acc(thrs)).update(k)
                    one = Acc(thrs); one.update(k)
                    cores[name][p] = one.result(0.5, om.prf)
            res = {p: {g: acc.result(0.5, om.prf) for g, acc in gs.items()} for p, gs in groups.items()}
            (out / f"{run.name}_rim.json").write_text(json.dumps(
                {"run": str(run), "epoch": epoch, "split": split, "threshold": th, "min_px": min_px,
                 "rim_reach": RIM_REACH, **res, "cores": cores}, indent=1))
            for p in ("standard", "rim"):
                for g in ("all", "roi cores", "csv cores"):
                    r = res[p].get(g)
                    if r:
                        print(f"{run.name:32s} {split:4s} {p:8s} {g:10s} gt {r['n_gt']:4d} pred {r['n_pred']:4d} | "
                              f"det P {r['ao_P']:.3f} R {r['ao_R']:.3f} F1 {r['ao_F1']:.3f} | inst F1 {r['oo_F1']:.3f} | "
                              f"area {r['area_ratio']:.3f}", flush=True)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
