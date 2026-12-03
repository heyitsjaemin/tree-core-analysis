"""Standard vs rim-aware whole-core scores for every run (from logs/eval_rimaware) -> poster/corrected_{val,test}.csv

Columns: detection F1 on all cores under both component rules; Instance F1 and area ratio on the ROI-outlined
cores (identical under both rules); the CSV-core detection numbers that explain the difference.
"""
import csv
import json
from pathlib import Path

from build_tables import VARIANTS

RIM = Path.home() / "tree-core-analysis/logs/eval_rimaware"
HERE = Path(__file__).resolve().parent


def collect(split):
    rows = []
    for key, label, runs in VARIANTS:
        for run in runs:
            f = RIM / split / f"{run}_rim.json"
            if not f.exists():
                continue
            d = json.loads(f.read_text()); s, r = d["standard"], d["rim"]
            rows.append(dict(run=run, variant=key, epoch=d["epoch"],
                             n_gt=s["all"]["n_gt"], n_gt_roi=s["roi cores"]["n_gt"], n_gt_csv=s["csv cores"]["n_gt"],
                             det_std=s["all"]["ao_F1"], det_rim=r["all"]["ao_F1"],
                             detP_std=s["all"]["ao_P"], detP_rim=r["all"]["ao_P"], detR_std=s["all"]["ao_R"], detR_rim=r["all"]["ao_R"],
                             inst_std_all=s["all"]["oo_F1"], area_std_all=s["all"]["area_ratio"],
                             det_roi_std=s["roi cores"]["ao_F1"], det_roi_rim=r["roi cores"]["ao_F1"],
                             inst_roi=s["roi cores"]["oo_F1"], inst_roi_rim=r["roi cores"]["oo_F1"],
                             area_roi=s["roi cores"]["area_ratio"], area_roi_rim=r["roi cores"]["area_ratio"],
                             det_csv_std=s["csv cores"]["ao_F1"], det_csv_rim=r["csv cores"]["ao_F1"],
                             pred_csv_std=s["csv cores"]["n_pred"], pred_csv_rim=r["csv cores"]["n_pred"]))
    return rows


if __name__ == "__main__":
    for split in ("val", "test"):
        rows = collect(split)
        if not rows:
            continue
        with open(HERE / f"corrected_{split}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        r0 = rows[0]
        print(f"\n=== {split}: {r0['n_gt']} ducts = {r0['n_gt_roi']} on ROI-outlined cores + {r0['n_gt_csv']} on CSV cores ===")
        print(f"{'run':32s} | det F1 all: std -> rim (P std->rim, R std->rim) | ROI cores: det std/rim  inst std/rim  area std/rim | CSV cores det std -> rim")
        for r in rows:
            print(f"{r['run']:32s} |   {r['det_std']:.3f} -> {r['det_rim']:.3f}  ({r['detP_std']:.3f}->{r['detP_rim']:.3f}, {r['detR_std']:.3f}->{r['detR_rim']:.3f}) |"
                  f"  {r['det_roi_std']:.3f}/{r['det_roi_rim']:.3f}  {r['inst_roi']:.3f}/{r['inst_roi_rim']:.3f}  {r['area_roi']:.3f}/{r['area_roi_rim']:.3f} |"
                  f"  {r['det_csv_std']:.3f} -> {r['det_csv_rim']:.3f}")
