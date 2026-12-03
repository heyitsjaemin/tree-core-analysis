"""Text of the two panels (single source for the preview image and poster_text.md)."""

# (bold lead-in, rest of the bullet)
DISCUSSION = [
    ("One model, two tasks, almost no trade-off.",
     "Training ducts alone gains nothing; training rings alone gains 0.01 ring F1 and needs a second model."),
    ("Ducts: detection is stable, size is not.",
     "The duct loss is a size dial (\u03b1 > \u03b2 inflates every outline), and a 14-px duct whose outline is off by 3 px "
     "already falls below IoU 0.5."),
    ("The rest is free.",
     "Decoder and sampler stay within seed noise, so we keep the 6\u00d7 smaller all-MLP decoder."),
]

# Optional lines the team can use in "Challenge and Future work" (not placed by default).
CHALLENGES = [
    "Ducts are about 14 px wide, so Instance F1 is decided by 2-3 px of outline.",
    "Predicted size is right on average (1.0x) but ranges from 0.6x to 1.5x per core.",
    "10 of 66 cores have duct positions from measurement tables, not outlines: they can score detection, not size.",
    "9 validation cores and 1-3 seeds per setting: differences under about 0.03 F1 are noise.",
]
FUTURE = [
    "Size-aware training or per-core calibration of the duct threshold.",
    "Higher input resolution (2x) for sharper duct outlines.",
    "More seeds and cores for the rare species (foxtail pine: 2 cores).",
]
