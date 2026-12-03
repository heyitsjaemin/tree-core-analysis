"""Mock-up of the Discussion and Ablation Study panels at the poster's proportions (3x the screenshot scale),
to check that the figures and the text fit. Not a deliverable for the poster itself.

usage: python poster/make_preview.py [--det 0.79,0.83]
"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from poster_content import DISCUSSION

HERE = Path(__file__).resolve().parent
S = 3
PW, BODY_H, HEAD_H, GAP = 416 * S, 253 * S, 33 * S, 18 * S
NAVY, MAIZE, PANEL = "#052342", "#ffcb05", "#e5ebf3"
REG = "/usr/share/fonts/urw-base35/NimbusSans-Regular.otf"
BOLD = "/usr/share/fonts/urw-base35/NimbusSans-Bold.otf"
FS, PITCH = round(13.6 * S), round(17.6 * S)


def panel(title):
    im = Image.new("RGB", (PW, HEAD_H + BODY_H), PANEL)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, PW, HEAD_H], fill=NAVY)
    f = ImageFont.truetype(BOLD, round(15.5 * S))
    w = d.textlength(title, font=f)
    d.text(((PW - w) / 2, HEAD_H / 2), title, font=f, fill=MAIZE, anchor="lm")
    return im, d


def bullets(d, items, x, y, width):
    reg, bold = ImageFont.truetype(REG, FS), ImageFont.truetype(BOLD, FS)
    lines_total = 0
    for lead, body in items:
        d.text((x, y + PITCH / 2), "●", font=ImageFont.truetype(REG, round(FS * 0.62)), fill="#000000", anchor="lm")
        words = [(w, bold) for w in lead.split()] + [(w, reg) for w in body.split()]
        cx, cy = x + 17 * S, y
        for w, f in words:
            ww = d.textlength(w + " ", font=f)
            if cx + d.textlength(w, font=f) > x + width:
                cx, cy = x + 17 * S, cy + PITCH; lines_total += 1
            d.text((cx, cy + PITCH / 2), w, font=f, fill="#000000", anchor="lm")
            cx += ww
        y = cy + PITCH; lines_total += 1
    return y, lines_total


def paste_fit(im, fig, box):
    x0, y0, x1, y1 = box
    fig = Image.open(fig).convert("RGBA")
    k = min((x1 - x0) / fig.width, (y1 - y0) / fig.height)
    fig = fig.resize((round(fig.width * k), round(fig.height * k)), Image.LANCZOS)
    im.paste(fig, (x0 + (x1 - x0 - fig.width) // 2, y0), fig)
    return y0 + fig.height


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", default="0.79,0.83")
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    lo, hi = a.det.split(",")
    items = [(l, b.format(det_lo=lo, det_hi=hi)) for l, b in DISCUSSION]

    disc, d = panel("Discussion")
    y = paste_fit(disc, HERE / f"size_dial{a.suffix}.png", (5 * S, HEAD_H + 6 * S, PW - 5 * S, HEAD_H + BODY_H))
    y, n = bullets(d, items, 12 * S, y + 5 * S, PW - 24 * S)
    print(f"Discussion: {n} text lines, text ends at {round((y - HEAD_H) / S)} of {BODY_H // S} px")

    abl, d = panel("Ablation Study")
    paste_fit(abl, HERE / f"ablation_dotplot{a.suffix}.png", (3 * S, HEAD_H + 4 * S, PW - 3 * S, HEAD_H + BODY_H - 2 * S))

    out = Image.new("RGB", (PW + 2 * GAP, 2 * (HEAD_H + BODY_H) + 3 * GAP), "#ffffff")
    out.paste(disc, (GAP, GAP)); out.paste(abl, (GAP, 2 * GAP + HEAD_H + BODY_H))
    out.save(HERE / f"preview_panels{a.suffix}.png")
    print("wrote", HERE / f"preview_panels{a.suffix}.png", out.size)


if __name__ == "__main__":
    main()
