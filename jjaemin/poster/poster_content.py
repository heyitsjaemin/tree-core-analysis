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

# Duct-side lines for "Challenge and Future work" (Amritha adds the ring side).
CHALLENGES = [
    "Ducts are about 14 pixels wide. An outline 3 pixels too far out doubles the area.",
    "Size is off per core: cores with small ducts come out 1.2\u00d7 too large, cores with large ducts 0.75\u00d7 too small.",
    "10 of 66 cores have no duct outlines, only each duct's centre and area.",
]
FUTURE = [
    "Pick loss weights and the best epoch by duct size, not only detection.",
    "Correct duct size per core: in a first test, 10 outlined ducts cut the per-core size error from about 25 % to about 6 %.",
    "Have two annotators outline the same ducts, to see how much of the size error is annotation.",
]
