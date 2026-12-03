"""Collect every run's scores under the poster's protocol into one table.

Duct scores: whole-core evaluation (Amritha's eval_objects.py --full-core, upstream 5c7be33):
each core is stitched from 512-px tiles at stride 384 with Hann blending and matched once.
Ring scores: the training metric (ring F1, 3 px tolerance, validation tiles, at the selected
epoch) and the stricter skeleton F1 at 1 px from compare_runs.py.

usage: python poster/build_tables.py            -> poster/ablation_val.csv, poster/ablation_test.csv + printed tables
"""
import csv
import json
import re
from pathlib import Path

LOGS = Path.home() / "tree-core-analysis/logs"
RUNS = Path("/scratch/eecs542f26s001_class_root/eecs542f26s001_class/jjaemin/data/runs")
OUT = Path(__file__).resolve().parent

# display name, factor, run names (seeds).  "ours" = SegFormer decoder, random crops, Focal Tversky 0.7/0.3, lambda 1/1.
VARIANTS = [
    ("ours", "Ours", ["random_segformer_s1", "random_segformer_s2"]),
    ("unet", "U-Net decoder", ["random_unet_s1", "random_unet_s2"]),
    ("sliding", "Sliding-grid crops", ["sliding_segformer_s1", "sliding_segformer_s2"]),
    ("lr05", "lambda_ring 0.5", ["random_segformer_lr05_s0"]),
    ("lr2", "lambda_ring 2", ["random_segformer_lr2_s0"]),
    ("ld2", "lambda_duct 2", ["random_segformer_ld2_s0"]),
    ("ductonly", "Duct head only", ["random_segformer_ductonly_s0"]),
    ("ringonly", "Ring head only", ["random_segformer_ringonly_s0"]),
    ("bcedice", "BCE + Dice duct loss", ["random_segformer_bcedice_s0"]),
    ("g100", "Focal gamma 1.0", ["random_segformer_tv_g100_s0"]),
    ("a50", "Tversky 0.5/0.5", ["random_segformer_tv_a50b50_s0"]),
    ("a30", "Tversky 0.3/0.7", ["random_segformer_tv_a30b70_s0"]),
    ("a90", "Tversky 0.9/0.1", ["random_segformer_tv_a90b10_s0"]),
]
# Amritha's seed 0 of "ours" (random_segformer_s0), as printed on the poster / in the shared doc.
AMRITHA_S0 = dict(run="random_segformer_s0 (Amritha)", variant="ours", label="Ours", seed=0, epoch=10,
                  n_gt=586, det_F1=0.81, inst_F1=0.65, area_ratio=1.01, ring_F1=0.937, ring_skel1=0.904)


KEEP = Path.home() / "tcseg-runs"          # runs trained while the class scratch had no free files (best.pt only)


def run_dir(run):
    return KEEP / run if (KEEP / run).exists() else RUNS / run


def ring_skeleton():
    res = {}
    for d in ("compare_all14", "compare_singletask"):
        f = LOGS / d / "summary.txt"
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            m = re.match(r"(\S+)\s+best epoch\s+(\d+) \|.*ring F1 \(train metric\) ([\d.]+) \| "
                         r"ring skeleton F1 @1px ([\d.]+).*?ring skeleton F1 @3px ([\d.]+)", line)
            if m and m.group(1) not in res:
                res[m.group(1)] = dict(epoch=int(m.group(2)), ring_skel1=float(m.group(4)), ring_skel3=float(m.group(5)))
    return res


def duct_scores(run, split):
    """Whole-core duct scores under the Results-panel rule: eval_objects --full-core, or the 'standard' half of eval_rimaware."""
    f = LOGS / "eval_objects_fullcore" / split / f"{run}_fullcore.json"
    if f.exists():
        d = json.loads(f.read_text())
        return d["epoch"], d["groups"], "roi-annotated cores"
    f = LOGS / "eval_rimaware" / split / f"{run}_rim.json"
    if f.exists():
        d = json.loads(f.read_text())
        return d["epoch"], d["standard"], "roi cores"
    return None


def collect(split):
    skel = ring_skeleton() if split == "val" else {}
    rows = []
    for key, label, runs in VARIANTS:
        for run in runs:
            row = dict(run=run, variant=key, label=label, seed=int(run.rsplit("_s", 1)[1]))
            ds = duct_scores(run, split) if key != "ringonly" else None      # ring-only: the duct head is untrained
            if ds:
                epoch, groups, roi_name = ds
                g, roi = groups["all"], groups.get(roi_name, {})
                row.update(epoch=epoch, n_gt=g["n_gt"], n_pred=g["n_pred"],
                           det_P=g["ao_P"], det_R=g["ao_R"], det_F1=g["ao_F1"],
                           inst_P=g["oo_P"], inst_R=g["oo_R"], inst_F1=g["oo_F1"],
                           area_ratio=g["area_ratio"], pixel_iou=g["pixel_iou"],
                           roi_det_F1=roi.get("ao_F1"), roi_inst_F1=roi.get("oo_F1"), roi_area_ratio=roi.get("area_ratio"),
                           roi_n_gt=roi.get("n_gt"))
                for sp in ("PILA", "PIMO", "PICO", "PIBA"):
                    s = groups.get(f"species {sp}")
                    if s:
                        row.update({f"{sp}_n_gt": s["n_gt"], f"{sp}_det_F1": s["ao_F1"], f"{sp}_inst_F1": s["oo_F1"],
                                    f"{sp}_area_ratio": s["area_ratio"]})
            m = run_dir(run) / "metrics.csv"
            if split == "val" and m.exists():
                mrows = list(csv.DictReader(open(m)))
                if "epoch" not in row:                                    # no duct scores: take the checkpoint's epoch
                    sel = {"ringonly": "ring_F1", "ductonly": "duct_F1"}.get(key, "score")
                    row["epoch"] = skel.get(run, {}).get("epoch", int(max(mrows, key=lambda r: float(r[sel]))["epoch"]))
                for r in mrows:
                    if int(r["epoch"]) == row["epoch"]:
                        row.update(tile_det_F1=float(r["duct_F1"]), score=float(r["score"]))
                        if key != "ductonly":                             # duct-only: the ring head is untrained
                            row.update(ring_F1=float(r["ring_F1"]))
            if key != "ductonly" and run in skel:
                row.update(ring_skel1=skel[run]["ring_skel1"], ring_skel3=skel[run]["ring_skel3"])
            if len(row) > 4:
                rows.append(row)
    return rows


def fmt(v, nd=3):
    return "  -  " if v is None or v != v else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


if __name__ == "__main__":
    for split in ("val", "test"):
        rows = collect(split)
        if not rows:
            continue
        cols = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("run", "variant", "label", "seed", "epoch"), k))
        with open(OUT / f"ablation_{split}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader(); w.writerows(rows)
        print(f"\n=== {split}: whole cores, {next(r['n_gt'] for r in rows if 'n_gt' in r)} annotated ducts ===")
        head = ["run", "ep", "pred", "det P", "det R", "det F1", "inst F1", "area", "ROI det", "ROI inst", "ROI area", "ring F1", "skel@1"]
        print(f"{head[0]:32s} " + " ".join(f"{h:>8s}" for h in head[1:]))
        for r in rows:
            print(f"{r['run']:32s} " + " ".join(f"{fmt(r.get(k)):>8s}" for k in (
                "epoch", "n_pred", "det_P", "det_R", "det_F1", "inst_F1", "area_ratio", "roi_det_F1", "roi_inst_F1",
                "roi_area_ratio", "ring_F1", "ring_skel1")))
        sp_cols = [c for c in ("PILA", "PIMO", "PICO", "PIBA") if any(f"{c}_n_gt" in r for r in rows)]
        print("  per species (n ducts | det F1 / inst F1 / area ratio):")
        for r in rows:
            print(f"  {r['run']:32s} " + "   ".join(
                f"{c} {r.get(c + '_n_gt', '-')}: {fmt(r.get(c + '_det_F1'), 2)}/{fmt(r.get(c + '_inst_F1'), 2)}/{fmt(r.get(c + '_area_ratio'), 2)}"
                for c in sp_cols))
