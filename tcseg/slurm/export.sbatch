#!/bin/bash
#SBATCH --job-name=tcseg-export
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/home/jjaemin/tree-core-analysis/logs/%x-%j.out

# usage: sbatch slurm/export.sbatch SPLIT RUN_NAME [RUN_NAME ...]
#   e.g. sbatch slurm/export.sbatch test random_unet_s0 random_segformer_s0
# writes ~/tree-core-analysis/logs/predictions_<SPLIT>/<run>/  (home, not scratch)
set -euo pipefail
export HF_HOME=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/jjaemin/hf_home HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
RUNS=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/jjaemin/data/runs
split=$1; shift
cd ~/tree-core-analysis/tcseg
source slurm/_node_local.sh
nl_require_files 20 || exit 2          # a failing step inside an &&-list does not trip set -e
nl_extract_processed || exit 2
export PYTHONPATH=$PWD:$PWD/scripts
for r in "$@"; do
  ~/venvs/tcseg/bin/python scripts/export_predictions.py \
      --run $RUNS/$r --out ~/tree-core-analysis/logs/predictions_$split --split $split
done
