# Poster content: Discussion and Ablation Study

Everything here uses the protocol of the Results panel: validation, 9 whole cores, 586 ducts, stitched from 512-px tiles at stride 384 with Hann blending (`eval_objects.py --full-core`).

## Ablation Study panel

Insert `ablation_dotplot.png` and scale it to the panel width. It fills the panel body; the headline, the axis notes and the footnote are part of the image, so the panel needs no other text. The background is transparent, so the panel colour shows through.

## Discussion panel

1. Insert `size_dial.png` at the top of the panel, full width.
2. Paste the three bullets under it, in the bullet style of the Method panel (bold lead-in, then regular text).

- **One model, two tasks, almost no trade-off.** Training ducts alone gains nothing; training rings alone gains 0.01 ring F1 and needs a second model.
- **Ducts: detection is stable, size is not.** The duct loss is a size dial (α > β inflates every outline), and a 14-px duct whose outline is off by 3 px already falls below IoU 0.5.
- **The rest is free.** Decoder and sampler stay within seed noise, so we keep the 6× smaller all-MLP decoder.

`preview_panels.png` shows both panels at the poster's proportions with this content in place.

## Numbers behind the two panels

Validation, whole cores. Detection F1 = a prediction touches an annotated duct. Instance F1 = one-to-one matching at IoU ≥ 0.5. Area ratio = predicted ÷ annotated duct pixels. Ring F1 = training metric (3 px); ring skeleton F1 at 1 px is the number on the Results panel.

| Setting | Seed | Best epoch | Detection F1 | Instance F1 | Area ratio | Ring F1 | Ring skeleton F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ours (SegFormer decoder, random crops, Tversky 0.7/0.3, λ 1/1) | 0 (Amritha) | 10 | 0.81 | 0.65 | 1.01 | 0.937 | 0.904 |
| Ours | 1 | 7 | 0.812 | 0.639 | 1.03 | 0.941 | 0.901 |
| Ours | 2 | 11 | 0.815 | 0.657 | 1.02 | 0.937 | 0.903 |
| U-Net decoder | 1 | 3 | 0.826 | 0.678 | 0.97 | 0.940 | 0.908 |
| U-Net decoder | 2 | 11 | 0.805 | 0.652 | 1.02 | 0.941 | 0.910 |
| Sliding-grid crops | 1 | 8 | 0.791 | 0.628 | 1.00 | 0.933 | 0.895 |
| Sliding-grid crops | 2 | 10 | 0.799 | 0.651 | 1.04 | 0.937 | 0.901 |
| λ_ring = 0.5 | 0 | 5 | 0.803 | 0.663 | 1.01 | 0.939 | 0.899 |
| λ_ring = 2 | 0 | 5 | 0.799 | 0.652 | 1.04 | 0.943 | 0.909 |
| λ_duct = 2 | 0 | 9 | 0.816 | 0.659 | 1.01 | 0.940 | 0.903 |
| Duct head only (λ_ring = 0) | 0 | 3 | 0.806 | 0.664 | 0.99 | — | — |
| Ring head only (λ_duct = 0) | 0 | 5 | — | — | — | 0.945 | 0.913 |
| BCE + Dice duct loss | 0 | 9 | 0.820 | 0.659 | 0.86 | 0.938 | 0.903 |
| Focal γ = 1.0 | 0 | 9 | 0.814 | 0.655 | 1.03 | 0.939 | 0.905 |
| Tversky 0.5/0.5 | 0 | 3 | 0.822 | 0.651 | 0.86 | 0.939 | 0.900 |
| Tversky 0.3/0.7 | 0 | 4 | 0.821 | 0.592 | 0.60 | 0.941 | 0.901 |
| Tversky 0.9/0.1 | 0 | 10 | 0.791 | 0.609 | 1.31 | 0.940 | 0.908 |

The white band in the figure is a 95 % interval for one run around the mean of our three seeds. It uses the seed-to-seed standard deviation pooled over the three settings that have more than one seed (ours, U-Net, sliding), with a Student t factor.

## Scoring issue on the CSV-labelled cores (for the team, not for the poster)

Ten of the 66 cores have duct labels built from the ImageJ measurement table: a disc of radius r − 2 inside an ignore ring out to r + 2. The scorer drops predicted pixels on ignore before it labels components, so a correctly predicted duct is cut at the ring. The part beyond the ring is counted as a false positive, and an inner part under 10 px is discarded, so that duct also counts as missed. `scoring_issue_csv_cores.png` shows four examples.

Seed-1 model, whole cores, standard scoring versus components labelled before the ring is masked:

| Core | Split | Labels | Ducts | False positives | of which ring pieces | Precision | Precision, ring kept |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PLS0106A | val | csv | 202 | 85 | 74 | 0.62 | 0.93 |
| PMN0607A | val | csv | 42 | 18 | 15 | 0.67 | 0.93 |
| PLN0507A | val | roi | 91 | 1 | 0 | 0.99 | 0.99 |
| PIMOpilot_p02_t09 | val | roi | 65 | 3 | 0 | 0.94 | 0.94 |
| PLS0113A | test | csv | 260 | 117 | 112 | 0.67 | 0.98 |

The two CSV cores hold 244 of the 586 validation ducts, so this lowers the Detection F1 on the Results panel. Instance F1 and area ratio are not meaningful on these cores under either rule, because the label disc is not an outline. The fix (`--rim-aware` for `eval_objects.py`, with unit tests) is open as https://github.com/amrithasp02/tree-core-analysis/pull/2.

### If the team adopts the fix

Proposed protocol: Detection F1 on all cores with the ring kept for connectivity; Instance F1 and area ratio on the cores whose ducts are outlined (7 of 9 validation cores, 342 of 586 ducts). The outlined cores score the same under both rules, so only the CSV cores change.

- Ablation Study: use `ablation_dotplot_corrected.png` instead of `ablation_dotplot.png`.
- Discussion: use `size_dial_corrected.png`. The three bullets stay as they are.
- Results panel: Amritha's seed-0 model has to be re-scored with `--rim-aware` for the three tiles. My two seeds of the same setting give the values in the first two rows below.
- `preview_panels_corrected.png` shows both panels with this version.

| Setting | Seed | Detection F1 now | Detection F1 fixed | Instance F1, outlined cores | Area ratio, outlined cores | Test: Detection F1 fixed | Test: Instance F1 | Test: area ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ours | 1 | 0.812 | 0.900 | 0.622 | 0.99 | 0.932 | 0.676 | 0.98 |
| Ours | 2 | 0.815 | 0.912 | 0.644 | 0.97 | 0.927 | 0.695 | 0.96 |
| U-Net decoder | 1 | 0.826 | 0.896 | 0.661 | 0.93 | 0.921 | 0.684 | 0.96 |
| U-Net decoder | 2 | 0.805 | 0.891 | 0.634 | 0.96 | 0.931 | 0.723 | 0.97 |
| Sliding-grid crops | 1 | 0.791 | 0.897 | 0.622 | 0.94 | 0.927 | 0.684 | 0.92 |
| Sliding-grid crops | 2 | 0.799 | 0.899 | 0.643 | 0.98 | 0.929 | 0.688 | 0.95 |
| λ_ring = 0.5 | 0 | 0.803 | 0.900 | 0.658 | 0.96 | 0.931 | 0.707 | 0.99 |
| λ_ring = 2 | 0 | 0.799 | 0.900 | 0.649 | 0.99 | 0.913 | 0.710 | 0.97 |
| λ_duct = 2 | 0 | 0.816 | 0.911 | 0.651 | 0.96 | 0.937 | 0.701 | 0.96 |
| Duct head only (λ_ring = 0) | 0 | 0.810 | 0.910 | 0.656 | 0.94 | 0.926 | 0.675 | 0.94 |
| BCE + Dice duct loss | 0 | 0.820 | 0.896 | 0.641 | 0.81 | 0.917 | 0.683 | 0.78 |
| Focal γ = 1.0 | 0 | 0.814 | 0.913 | 0.649 | 0.99 | 0.932 | 0.686 | 0.95 |
| Tversky 0.5/0.5 | 0 | 0.822 | 0.901 | 0.628 | 0.82 | 0.922 | 0.706 | 0.84 |
| Tversky 0.3/0.7 | 0 | 0.821 | 0.878 | 0.528 | 0.56 | 0.908 | 0.637 | 0.62 |
| Tversky 0.9/0.1 | 0 | 0.791 | 0.923 | 0.590 | 1.23 | 0.941 | 0.629 | 1.23 |

With the fix, Detection F1 is no longer flat across the Tversky weights: it rises slightly with α (0.88 at 0.3/0.7, 0.92 at 0.9/0.1) while the area ratio goes from 0.56 to 1.23. The ring pieces had hidden this, because larger outlines produced more of them.

## Optional lines for the Challenge and Future work panel

Challenges:

- Ducts are about 14 px wide, so Instance F1 is decided by 2-3 px of outline.
- Predicted size is right on average (1.0x) but ranges from 0.6x to 1.5x per core.
- 10 of 66 cores have duct positions from measurement tables, not outlines: they can score detection, not size.
- 9 validation cores and 1-3 seeds per setting: differences under about 0.03 F1 are noise.

Future work:

- Size-aware training or per-core calibration of the duct threshold.
- Higher input resolution (2x) for sharper duct outlines.
- More seeds and cores for the rare species (foxtail pine: 2 cores).

