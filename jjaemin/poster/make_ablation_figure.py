"""Ablation Study panel figure: every ablation on the poster's validation protocol, one dot per trained model.

Four small multiples share the rows: three duct scores and the ring score, so the joint model is judged on both
tasks. The white band is the seed-noise interval for a single run around the mean of our seeds: pooled seed SD over
the configurations that have more than one seed, Student t, 95 %. Sized for the panel body of the poster
(aspect 1.7); the PNG is transparent so the panel colour shows through.

--protocol poster      duct numbers exactly as on the Results panel now: eval_objects.py --full-core, all 586 ducts
                       (ablation_val.csv from build_tables.py; Amritha's seed 0 = the values on the poster)
--protocol corrected   Detection F1 with rim-aware components on all cores; Instance F1 and area ratio on the 7 cores
                       whose ducts are outlined (~/tree-core-analysis/logs/eval_rimaware/val/*_rim.json)
Ring F1 (skeleton, 1 px) is the same under both protocols.

usage: python poster/make_ablation_figure.py [--protocol poster] [--opaque]
"""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from build_tables import AMRITHA_S0, VARIANTS

HERE = Path(__file__).resolve().parent
RIM = Path.home() / "tree-core-analysis/logs/eval_rimaware/val"
BLUE = "#2a78d6"                 # categorical slot 1, validated against the panel colour and the white band
INK, INK2 = "#0b0b0b", "#3f4854"
GRID, AXIS = "#d2dae5", "#aab5c3"

HEADLINE = "Joint training is nearly free. Only the duct loss matters."
OURS_NOTE = r"joint, random crops, $\alpha/\beta$ = 0.7/0.3, $\lambda$ = 1/1"
# (variant key, row label, group)
ROWS = [
    ("ours", "Ours ({n} seeds)", "ours"),
    ("unet", "U-Net decoder (2 seeds)", "decoder"),
    ("sliding", "Sliding-grid crops (2 seeds)", "sampler"),
    ("ductonly", "Duct head only", "single"),
    ("ringonly", "Ring head only", "single"),
    ("lr05", r"$\lambda_{\mathrm{ring}}$ = 0.5", "weights"),
    ("lr2", r"$\lambda_{\mathrm{ring}}$ = 2", "weights"),
    ("ld2", r"$\lambda_{\mathrm{duct}}$ = 2", "weights"),
    ("a90", r"Tversky $\alpha/\beta$ = 0.9/0.1", "loss"),
    ("a50", r"Tversky $\alpha/\beta$ = 0.5/0.5", "loss"),
    ("bcedice", "BCE + Dice, no Tversky", "loss"),
    ("a30", r"Tversky $\alpha/\beta$ = 0.3/0.7", "loss"),
]
KEYS = ("det_F1", "inst_F1", "area_ratio", "ring_skel1")
TITLES = {"det_F1": ("Detection F1", "touches a duct"), "inst_F1": ("Instance F1", "IoU ≥ 0.5"),
          "area_ratio": ("Area ratio", "predicted ÷ annotated"), "ring_skel1": ("Ring F1", "skeleton, 1 px")}


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load(protocol):
    rows = list(csv.DictReader(open(HERE / "ablation_val.csv")))
    data = {}
    for r in rows:
        d = {k: num(r.get(k)) for k in KEYS}
        if protocol == "corrected" and d["det_F1"] is not None:
            f = RIM / f"{r['run']}_rim.json"
            if not f.exists():
                continue
            j = json.loads(f.read_text())
            d.update(det_F1=j["rim"]["all"]["ao_F1"], inst_F1=j["standard"]["roi cores"]["oo_F1"],
                     area_ratio=j["standard"]["roi cores"]["area_ratio"])
        data.setdefault(r["variant"], []).append(d)
    s0 = {k: num(AMRITHA_S0.get(k)) for k in KEYS}
    if protocol == "corrected":                      # her seed 0 has not been re-scored: only its ring score is known
        s0.update(det_F1=None, inst_F1=None, area_ratio=None)
    data.setdefault("ours", []).insert(0, s0)
    return data


def values(data, vkey, key):
    return [d[key] for d in data.get(vkey, []) if d.get(key) is not None]


def seed_band(data, key):
    """Mean of our seeds and the half-width of a 95 % interval for one further run, from the pooled seed SD."""
    groups = [g for g in (values(data, v, key) for v in data) if len(g) > 1]
    dof = sum(len(g) - 1 for g in groups)
    ss = sum(sum((x - sum(g) / len(g)) ** 2 for x in g) for g in groups)
    sd = math.sqrt(ss / dof)
    ours = values(data, "ours", key)
    half = stats.t.ppf(0.975, dof) * sd * math.sqrt(1 + 1 / len(ours))
    return sum(ours) / len(ours), half, sd, dof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="poster", choices=["poster", "corrected"])
    ap.add_argument("--surface", default="#e5ebf3")
    ap.add_argument("--opaque", action="store_true", help="paint the panel colour instead of leaving it transparent")
    ap.add_argument("--no-headline", action="store_true", help="leave out the headline sentence (the poster states it as text)")
    a = ap.parse_args()
    data = load(a.protocol)
    n_ours = max(len(values(data, "ours", k)) for k in KEYS[:3])
    rows = [(k, lab.replace("{n}", str(n_ours)), g) for k, lab, g in ROWS if any(values(data, k, key) for key in KEYS)]
    allv = {k: [x for v in data for x in values(data, v, k)] for k in KEYS}
    bands = {k: seed_band(data, k) for k in KEYS}

    # the three F1 panels get the same span, so that "flat" and "moves" compare honestly
    f1_keys = ("det_F1", "inst_F1", "ring_skel1")
    lims = {k: (min(allv[k] + [bands[k][0] - bands[k][1]]), max(allv[k] + [bands[k][0] + bands[k][1]])) for k in f1_keys}
    span = max(0.14, math.ceil((max(hi - lo for lo, hi in lims.values()) + 0.03) / 0.02) * 0.02)
    panels = []
    for k in KEYS:
        if k in f1_keys:
            lo, hi = lims[k]
            x0 = (lo + hi) / 2 - span / 2
            ticks = [round(0.05 * i, 2) for i in range(0, 21) if x0 + 0.004 <= 0.05 * i + 1e-9 and 0.05 * i <= x0 + span - 0.004]
            panels.append((k, (x0, x0 + span), ticks, 2))
        else:
            lo, hi = min(allv[k]), max(allv[k])
            ticks = [round(0.2 + 0.4 * i, 1) for i in range(0, 8) if lo - 0.15 <= 0.2 + 0.4 * i <= hi + 0.15]
            panels.append((k, (lo - 0.56, hi + 0.56), ticks, 1))

    plt.rcParams.update({"font.family": ["Nimbus Sans", "DejaVu Sans"], "mathtext.fontset": "dejavusans"})
    W, H = 12.5, 7.35
    fig = plt.figure(figsize=(W, H), dpi=300)
    fig.patch.set_facecolor(a.surface); fig.patch.set_alpha(1.0 if a.opaque else 0.0)

    ys, y, prev = [], 0.0, None
    for key, label, grp in rows:
        if prev is not None:
            y += 1.0 + (0.85 if prev == "ours" else 0.34 if grp != prev else 0.0)
        ys.append(y); prev = grp
    top, bottom = -0.8, ys[-1] + 0.75

    left, right, gap = 0.305, 0.99, 0.02
    pw = (right - left - 3 * gap) / 4
    two_notes = a.protocol == "corrected"
    ax_y0 = 0.158 if two_notes else 0.118
    ax_h = (0.845 if a.no_headline else 0.785) - ax_y0
    for i, (key, xlim, ticks, nd) in enumerate(panels):
        title, sub = TITLES[key]
        ax = fig.add_axes([left + i * (pw + gap), ax_y0, pw, ax_h])
        ax.set_facecolor("none")
        mean, half, sd, dof = bands[key]
        ax.axvspan(mean - half, mean + half, color="#ffffff", alpha=0.9, lw=0, zorder=0)
        for t in ticks:
            ax.axvline(t, color=GRID, lw=0.8, zorder=1)
        ax.axvline(mean, color=INK2, lw=1.1, zorder=2)
        for (vkey, label, grp), yy in zip(rows, ys):
            vals = sorted(values(data, vkey, key))
            if not vals:
                continue
            ax.scatter(vals, [yy] * len(vals), s=150, color=BLUE, edgecolor=a.surface, linewidth=2.0, zorder=4,
                       clip_on=False)
            out = [v for v in vals if abs(v - mean) > half]
            if out and len(vals) == 1:                         # label only what leaves the seed-noise band
                v = out[0]; side = 1 if v > mean else -1
                room = 0.30 * (xlim[1] - xlim[0])              # a label needs just under a third of a panel
                if (side > 0 and v > xlim[1] - room) or (side < 0 and v < xlim[0] + room):
                    side = -side                               # no room outside: put the label on the inner side
                ax.annotate(f"{v:.2f}", (v, yy), xytext=(side * 10, 0), textcoords="offset points",
                            ha="left" if side > 0 else "right", va="center_baseline", fontsize=16.5, color=INK, zorder=5)
        ax.set_xlim(*xlim); ax.set_ylim(bottom, top)
        ax.set_xticks(ticks); ax.set_xticklabels([f"{t:.{nd}f}" for t in ticks], fontsize=16.5, color=INK2)
        ax.tick_params(axis="x", length=0, pad=6)
        ax.set_yticks(ys)
        if i == 0:
            ax.set_yticklabels([r[1] for r in rows], fontsize=19, color=INK)
            ax.get_yticklabels()[0].set_fontweight("bold")
            ax.tick_params(axis="y", length=0, pad=13)
            ax.annotate(OURS_NOTE, (0, ys[0] + 0.86), xycoords=("figure fraction", "data"),
                        xytext=(left * W * 72 - 13, 0), textcoords="offset points", ha="right", va="center",
                        fontsize=13.5, color=INK2, annotation_clip=False)
        else:
            ax.set_yticklabels([]); ax.tick_params(axis="y", length=0)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.text(0.5, 1.118, title, transform=ax.transAxes, ha="center", va="bottom", fontsize=20,
                fontweight="bold", color=INK)
        ax.text(0.5, 1.062, sub, transform=ax.transAxes, ha="center", va="bottom", fontsize=14.5, color=INK2)
        ax.annotate(f"{mean:.2f}", (mean, top), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=15.5, color=INK2, annotation_clip=False)
        print(f"{key}: ours mean {mean:.4f}, pooled seed SD {sd:.4f} ({dof} dof), band +-{half:.4f} "
              f"-> [{mean - half:.3f}, {mean + half:.3f}]; range over all models {min(allv[key]):.3f}-{max(allv[key]):.3f}")

    if not a.no_headline:
        fig.text(0.012, 0.978, HEADLINE, ha="left", va="top", fontsize=25.5, fontweight="bold", color=INK)
    last = "One dot = one trained model. White band = seed noise around Ours (95 %)."
    if two_notes:
        fig.text(0.012, 0.064, "Validation, 9 whole cores: detection on all 586 ducts; Instance F1 and area on the 342 outlined ducts.",
                 ha="left", va="bottom", fontsize=15, color=INK2)
        fig.text(0.012, 0.018, last, ha="left", va="bottom", fontsize=15, color=INK2)
    else:
        fig.text(0.012, 0.022, "Validation: 9 whole cores, 586 ducts. " + last, ha="left", va="bottom", fontsize=15, color=INK2)
    tag = "" if a.protocol == "poster" else "_corrected"
    out = HERE / f"ablation_dotplot{tag}{'_noheadline' if a.no_headline else ''}{'_opaque' if a.opaque else ''}.png"
    fig.savefig(out, dpi=300, transparent=not a.opaque, facecolor=fig.get_facecolor() if a.opaque else "none")
    print("wrote", out)


if __name__ == "__main__":
    main()
