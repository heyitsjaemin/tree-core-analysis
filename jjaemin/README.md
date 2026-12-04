# Jaemin: runs, scores and poster material (3 Dec 2026)

Everything I ran on Great Lakes for the poster, in one folder. Nothing here changes code outside `jjaemin/`.

## Headline numbers

Validation, 9 whole cores, 586 ducts, scored with `eval_objects.py --full-core` at upstream commit 5c7be33. Two values in a cell are two seeds.

| Setting | Detection F1 | Detection F1, ring kept | Instance F1 | Instance F1, outlined cores | Area ratio | Area ratio, outlined cores | Ring F1 (3 px) | Ring skeleton F1 (1 px) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Your seed 0 of the main setting, from the poster and the shared doc | 0.81 | not scored yet | 0.65 | not scored yet | 1.01 | not scored yet | 0.937 | 0.904 |
| Ours: SegFormer decoder, random crops, Tversky 0.7/0.3, λ 1/1 (my seeds 1, 2) | 0.812, 0.815 | 0.900, 0.912 | 0.639, 0.657 | 0.622, 0.644 | 1.03, 1.02 | 0.99, 0.97 | 0.941, 0.937 | 0.901, 0.903 |
| U-Net decoder (seeds 1, 2) | 0.826, 0.805 | 0.896, 0.891 | 0.678, 0.652 | 0.661, 0.634 | 0.97, 1.02 | 0.93, 0.96 | 0.940, 0.941 | 0.908, 0.910 |
| Sliding-grid crops (seeds 1, 2) | 0.791, 0.799 | 0.897, 0.899 | 0.628, 0.651 | 0.622, 0.643 | 1.00, 1.04 | 0.94, 0.98 | 0.933, 0.937 | 0.895, 0.901 |
| Duct head only (your config, seed 0) | 0.806 | 0.910 | 0.664 | 0.656 | 0.99 | 0.94 | — | — |
| Ring head only (your config, seed 0) | — | — | — | — | — | — | 0.945 | 0.913 |
| λ_ring = 0.5 | 0.803 | 0.900 | 0.663 | 0.658 | 1.01 | 0.96 | 0.939 | 0.899 |
| λ_ring = 2 | 0.799 | 0.900 | 0.652 | 0.649 | 1.04 | 0.99 | 0.943 | 0.909 |
| λ_duct = 2 | 0.816 | 0.911 | 0.659 | 0.651 | 1.01 | 0.96 | 0.940 | 0.903 |
| Focal γ = 1.0 | 0.814 | 0.913 | 0.655 | 0.649 | 1.03 | 0.99 | 0.939 | 0.905 |
| Tversky 0.9/0.1 | 0.791 | 0.923 | 0.609 | 0.590 | 1.31 | 1.23 | 0.940 | 0.908 |
| Tversky 0.5/0.5 | 0.822 | 0.901 | 0.651 | 0.628 | 0.86 | 0.82 | 0.939 | 0.900 |
| BCE + Dice duct loss | 0.820 | 0.896 | 0.659 | 0.641 | 0.86 | 0.81 | 0.938 | 0.903 |
| Tversky 0.3/0.7 | 0.821 | 0.878 | 0.592 | 0.528 | 0.60 | 0.56 | 0.941 | 0.901 |

What I read from this:

- My seeds 1 and 2 of the main setting reproduce your seed 0.
- Decoder, crop sampler and the joint-loss weights stay within seed noise on every column.
- The duct loss is the only thing that moves the result, and what it moves is duct size: area ratio 0.60 at Tversky 0.3/0.7, 1.31 at 0.9/0.1.
- Training ducts alone gains nothing. Training rings alone gains about 0.01 ring F1.
- "Ring kept" is the scoring fix in https://github.com/amrithasp02/tree-core-analysis/pull/2. On the 10 cores with CSV-only duct labels the current rule cuts a predicted duct at the ignore ring and counts the outer piece as a false positive. The outlined cores score the same under both rules. Your seed 0 needs one run with `--rim-aware` before the three Results numbers can change.

Test-split numbers for every run are in `poster/poster_text.md`.

## Per-core size correction: first test (4 Dec)

With one model, predicted duct area is 1.0× the annotation overall but 0.6× to 1.5× per core, the same way in both seeds. The test asks whether a few outlined ducts from a core can remove that. Each of the 16 held-out cores with outlines is cut into two halves, a correction is chosen on one half and scored on the other. Two values in a cell are seeds 1 and 2.

| | No correction | Outline offset chosen from 10 outlined ducts |
| --- | --- | --- |
| Typical size error per core, validation | 26 %, 26 % | 6 %, 4 % |
| Typical size error per core, test | 22 %, 34 % | 5 %, 9 % |
| Instance F1, validation | 0.622, 0.644 | 0.634, 0.680 |
| Instance F1, test | 0.676, 0.695 | 0.679, 0.690 |

- Size per core is fixable with about 10 outlined ducts. Detection F1 does not change.
- Instance F1 hardly moves, because predicted and annotated duct size agree only loosely inside a core (correlation about 0.4).
- That scatter can be model error or annotation noise. One annotation per duct cannot tell them apart.
- The probability threshold has little reach. The correction that works moves the outline by a number of pixels.

Full table: `poster/poster_text.md`. Script: `jobs/size_calibration.py`. Numbers: `results/size_calibration/`. The per-core probability maps and label crops the script saves are not in this folder.

## What is where

- `poster/`: the content for the Discussion and Ablation Study panels. `preview_panels.png` shows both panels filled in. `ablation_dotplot.png` and `size_dial.png` are the two images to insert, `poster_text.md` has the three Discussion bullets and all tables. The `_corrected` files are the same panels under the scoring fix. `scoring_issue_csv_cores.png` shows the problem on PLS0106A. The `.py` files regenerate everything from the result files.
- `results/whole_core/`: one JSON, text report and per-core CSV per run and split, current scoring rule.
- `results/whole_core_two_rules/`: the same cores scored under both rules in one pass (`standard` and `rim` inside each JSON).
- `results/tiles/`: the earlier tile-based scores that are in the shared doc.
- `results/ring/`: ring skeleton F1 from `compare_runs.py` for all runs.
- `results/training/<run>/`: `metrics.csv` and `config.yaml` of each of my 16 runs.
- `results/label_stats.csv`: annotated duct sizes per core. `results/rimcheck_random_segformer_s1.json`: false positives that are ring pieces, per core.
- `results/size_calibration/`: the per-core size correction test.
- `jobs/`: the Slurm scripts and helpers behind these numbers.

## How the numbers were produced

- Your branch at 5c7be33 is checked out unchanged next to my clone, and every scoring job imports from it.
- `jobs/eval_fullcore.sbatch` runs `eval_objects.py --full-core` on validation and test, then `compare_runs.py` for the ring scores.
- `jobs/eval_rimaware.py` scores each stitched core under both component rules. Its `rim_counts` is the function in pull request 2.
- Duct-only and ring-only use your configs `random_segformer_ductonly.yaml` and `random_segformer_ringonly.yaml` unchanged, seed 0.
- The white band in the ablation figure is a 95 % interval for one run around the mean of our seeds, from the seed-to-seed spread of the three settings that have more than one seed.
- Paths inside the scripts are those of my account.

## Not here

Checkpoints and data stay on Great Lakes. Ask me if you want a `best.pt`.
