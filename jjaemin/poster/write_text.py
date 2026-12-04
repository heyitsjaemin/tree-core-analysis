"""Write poster/poster_text.md from the result tables, so the wording and the numbers cannot drift apart.

usage: python poster/write_text.py
"""
import csv
import json
from pathlib import Path

from build_tables import AMRITHA_S0, VARIANTS
from poster_content import DISCUSSION

HERE = Path(__file__).resolve().parent
RIM = Path.home() / "tree-core-analysis/logs/eval_rimaware/val"
NAMES = {"ours": "Ours (SegFormer decoder, random crops, Tversky 0.7/0.3, λ 1/1)", "unet": "U-Net decoder",
         "sliding": "Sliding-grid crops", "lr05": "λ_ring = 0.5", "lr2": "λ_ring = 2", "ld2": "λ_duct = 2",
         "ductonly": "Duct head only (λ_ring = 0)", "ringonly": "Ring head only (λ_duct = 0)",
         "bcedice": "BCE + Dice duct loss", "g100": "Focal γ = 1.0", "a50": "Tversky 0.5/0.5",
         "a30": "Tversky 0.3/0.7", "a90": "Tversky 0.9/0.1"}


def f(v, nd=3):
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "—"


def main():
    rows = list(csv.DictReader(open(HERE / "ablation_val.csv")))
    det = [float(r["det_F1"]) for r in rows if r.get("det_F1")] + [AMRITHA_S0["det_F1"]]
    lo, hi = f"{min(det):.2f}", f"{max(det):.2f}"
    L = []
    L += ["# Poster content: Discussion and Ablation Study", "",
          "Everything here uses the protocol of the Results panel: validation, 9 whole cores, 586 ducts, "
          "stitched from 512-px tiles at stride 384 with Hann blending (`eval_objects.py --full-core`).", "",
          "## Ablation Study panel", "",
          "Insert `ablation_dotplot.png` and scale it to the panel width. It fills the panel body; the headline, "
          "the axis notes and the footnote are part of the image, so the panel needs no other text. "
          "The background is transparent, so the panel colour shows through.", "",
          "## Discussion panel", "",
          "1. Insert `size_dial.png` at the top of the panel, full width.",
          "2. Paste the three bullets under it, in the bullet style of the Method panel (bold lead-in, then regular text).", ""]
    for lead, body in DISCUSSION:
        L.append(f"- **{lead}** {body.format(det_lo=lo, det_hi=hi)}")
    L += ["", "`preview_panels.png` shows both panels at the poster's proportions with this content in place.", "",
          "## Numbers behind the two panels", "",
          "Validation, whole cores. Detection F1 = a prediction touches an annotated duct. Instance F1 = one-to-one "
          "matching at IoU ≥ 0.5. Area ratio = predicted ÷ annotated duct pixels. Ring F1 = training metric (3 px); "
          "ring skeleton F1 at 1 px is the number on the Results panel.", "",
          "| Setting | Seed | Best epoch | Detection F1 | Instance F1 | Area ratio | Ring F1 | Ring skeleton F1 |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |",
          f"| {NAMES['ours']} | 0 (Amritha) | {AMRITHA_S0['epoch']} | {AMRITHA_S0['det_F1']:.2f} | {AMRITHA_S0['inst_F1']:.2f} | "
          f"{AMRITHA_S0['area_ratio']:.2f} | {AMRITHA_S0['ring_F1']:.3f} | {AMRITHA_S0['ring_skel1']:.3f} |"]
    for r in rows:
        duct = r["variant"] != "ringonly"
        L.append(f"| {NAMES[r['variant']] if r['variant'] != 'ours' else 'Ours'} | {r['seed']} | {r['epoch']} | "
                 f"{f(r['det_F1']) if duct else '—'} | {f(r['inst_F1']) if duct else '—'} | {f(r['area_ratio'], 2) if duct else '—'} | "
                 f"{f(r.get('ring_F1')) if r['variant'] != 'ductonly' else '—'} | {f(r.get('ring_skel1')) if r['variant'] != 'ductonly' else '—'} |")
    L += ["", "The white band in the figure is a 95 % interval for one run around the mean of our three seeds. "
          "It uses the seed-to-seed standard deviation pooled over the three settings that have more than one seed "
          "(ours, U-Net, sliding), with a Student t factor.", ""]
    rc = Path.home() / "tree-core-analysis/logs/fullcore/rimcheck/rimcheck_random_segformer_s1.json"
    if rc.exists():
        d = json.loads(rc.read_text())
        L += ["## Scoring issue on the CSV-labelled cores (for the team, not for the poster)", "",
              "Ten of the 66 cores have duct labels built from the ImageJ measurement table: a disc of radius r − 2 inside "
              "an ignore ring out to r + 2. The scorer drops predicted pixels on ignore before it labels components, so a "
              "correctly predicted duct is cut at the ring. The part beyond the ring is counted as a false positive, and "
              "an inner part under 10 px is discarded, so that duct also counts as missed. "
              "`scoring_issue_csv_cores.png` shows four examples.", "",
              "Seed-1 model, whole cores, standard scoring versus components labelled before the ring is masked:", "",
              "| Core | Split | Labels | Ducts | False positives | of which ring pieces | Precision | Precision, ring kept |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        split = {"PLS0106A": "val", "PMN0607A": "val", "PLN0507A": "val", "PIMOpilot_p02_t09": "val", "PLS0113A": "test"}
        for n, r in d.items():
            L.append(f"| {n} | {split.get(n, '')} | {r['kind']} | {r['n_gt']} | {r['fp']} | {r['fp_rim_fragments']} | "
                     f"{r['P']:.2f} | {r['P_rimaware']:.2f} |")
        L += ["", "The two CSV cores hold 244 of the 586 validation ducts, so this lowers the Detection F1 on the Results "
              "panel. Instance F1 and area ratio are not meaningful on these cores under either rule, because the label "
              "disc is not an outline. The fix (`--rim-aware` for `eval_objects.py`, with unit tests) is open as "
              "https://github.com/amrithasp02/tree-core-analysis/pull/2.", ""]
    cf = HERE / "corrected_val.csv"
    if cf.exists():
        cr = list(csv.DictReader(open(cf))); ct = {r["run"]: r for r in csv.DictReader(open(HERE / "corrected_test.csv"))}
        dr = [float(r["det_rim"]) for r in cr]
        L += ["### If the team adopts the fix", "",
              "Proposed protocol: Detection F1 on all cores with the ring kept for connectivity; Instance F1 and area ratio "
              "on the cores whose ducts are outlined (7 of 9 validation cores, 342 of 586 ducts). The outlined cores score "
              "the same under both rules, so only the CSV cores change.", "",
              "- Ablation Study: use `ablation_dotplot_corrected.png` instead of `ablation_dotplot.png`.",
              "- Discussion: use `size_dial_corrected.png`. The three bullets stay as they are.",
              "- Results panel: Amritha's seed-0 model has to be re-scored with `--rim-aware` for the three tiles. "
              "My two seeds of the same setting give the values in the first two rows below.",
              "- `preview_panels_corrected.png` shows both panels with this version.", "",
              "| Setting | Seed | Detection F1 now | Detection F1 fixed | Instance F1, outlined cores | Area ratio, outlined cores | "
              "Test: Detection F1 fixed | Test: Instance F1 | Test: area ratio |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in cr:
            t = ct.get(r["run"], {})
            L.append(f"| {NAMES[r['variant']] if r['variant'] != 'ours' else 'Ours'} | {r['run'].rsplit('_s', 1)[1]} | {f(r['det_std'])} | "
                     f"{f(r['det_rim'])} | {f(r['inst_roi'])} | {f(r['area_roi'], 2)} | {f(t.get('det_rim'))} | {f(t.get('inst_roi'))} | "
                     f"{f(t.get('area_roi'), 2)} |")
        L += ["", "With the fix, Detection F1 is no longer flat across the Tversky weights: it rises slightly with α "
              "(0.88 at 0.3/0.7, 0.92 at 0.9/0.1) while the area ratio goes from 0.56 to 1.23. The ring pieces had hidden "
              "this, because larger outlines produced more of them.", ""]
    sc = Path.home() / "tree-core-analysis/logs/size_calibration/gpu/size_calibration_summary.csv"
    if sc.exists():
        import math
        rows_sc = [r for r in csv.DictReader(open(sc)) if r["cores"] in ("val", "test")]
        L += ["## Per-core size correction: first test (4 Dec)", "",
              "Question: can a few outlined ducts from a core remove that core's size error? Each of the 16 held-out cores with "
              "outlines (7 validation, 9 test) is cut into two halves. A correction is chosen on one half so that predicted duct "
              "area matches the annotation there, and it is applied to the other half. The correction is either the probability "
              "threshold or an outline offset in pixels. Script and results: `jobs/size_calibration.py`, `results/size_calibration/`.", "",
              "| Cores | Seed | Correction chosen from | Typical size error per core | Area ratio per core, min to max | Instance F1 | Detection F1 |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
        names = {"fixed 0.5": "none (fixed threshold 0.5)", "offset: 5 ducts": "outline offset, 5 ducts",
                 "offset: 10 ducts": "outline offset, 10 ducts", "threshold: 10 ducts": "threshold, 10 ducts"}
        for part in ("val", "test"):
            for r in rows_sc:
                if r["cores"] == part and r["mode"] in names:
                    L.append(f"| {part} | {r['run'][-1]} | {names[r['mode']]} | {100 * (math.exp(float(r['core_area_mean_abs_log'])) - 1):.0f} % | "
                             f"{float(r['core_area_min']):.2f} to {float(r['core_area_max']):.2f} | {float(r['inst_F1']):.3f} | {float(r['det_F1']):.3f} |")
        L += ["", "Reading: the outline offset removes most of the per-core size error with 10 outlined ducts, and detection does not "
              "change. Instance F1 changes by between -0.02 and +0.04, which is inside seed noise. The threshold has little reach, because the "
              "model's outlines are sharp: moving it all the way from 0.1 to 0.95 changes duct area by about a quarter, while one pixel of "
              "outline offset changes it by about a third. Inside a core, predicted and "
              "annotated duct area agree only loosely (correlation about 0.4), so a single correction per core cannot fix every duct. "
              "Whether that scatter is model error or annotation noise cannot be told from one annotation per duct.", ""]
    from poster_content import CHALLENGES, FUTURE
    L += ["## Duct-side lines for the Challenge and Future work panel", "", "Challenges:", ""] + [f"- {c}" for c in CHALLENGES]
    L += ["", "Future work:", ""] + [f"- {c}" for c in FUTURE] + [""]
    (HERE / "poster_text.md").write_text("\n".join(L) + "\n")
    print("wrote", HERE / "poster_text.md", f"(Detection F1 range {lo}-{hi}, {len(rows)} runs)")


if __name__ == "__main__":
    main()
