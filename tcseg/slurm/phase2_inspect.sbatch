#!/bin/bash
#SBATCH --job-name=tcseg-phase2
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=9
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/home/jjaemin/tree-core-analysis/logs/%x-%j.out

# Phase 2 check: sampler stats, example crops, coverage maps, data-loader speed.
# Writes PNGs + report to ~/tree-core-analysis/logs/phase2_inspect (home, not scratch). The sampler
# cache processed/valid_cells_c32.npz is built node-locally and packed back into processed.tar.
set -euo pipefail
cd ~/tree-core-analysis/tcseg
source slurm/_node_local.sh
nl_require_files 10 || exit 2
nl_extract_processed || exit 2
export PYTHONPATH=$PWD
~/venvs/tcseg/bin/python scripts/inspect_samplers.py \
    --processed $PROCESSED --split splits/split_v1.json \
    --out ~/tree-core-analysis/logs/phase2_inspect --workers 8
nl_pack_processed
