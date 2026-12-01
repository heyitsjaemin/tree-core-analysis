#!/bin/bash
#SBATCH --job-name=tcseg-infer-core
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/home/jjaemin/tree-core-analysis/logs/%x-%j.out

# usage: sbatch slurm/infer_core.sbatch CORE RUN_NAME [RUN_NAME ...]
#   writes ~/tree-core-analysis/logs/full_core/  (home, not scratch). Extra script flags via env INFER_ARGS,
#   e.g. sbatch --export=ALL,INFER_ARGS=--no-shade slurm/infer_core.sbatch CORE RUN ... CPU is enough for one core;
#   submit with --partition=spgpu --gres=gpu:1 for many cores.
set -euo pipefail
export HF_HOME=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/jjaemin/hf_home HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
RUNS=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/jjaemin/data/runs
core=$1; shift
cd ~/tree-core-analysis/tcseg
source slurm/_node_local.sh
nl_require_files 20 || exit 2          # a failing step inside an &&-list does not trip set -e
nl_extract_processed || exit 2
export PYTHONPATH=$PWD:$PWD/scripts
~/venvs/tcseg/bin/python scripts/infer_core.py --core $core \
    --runs $(printf "$RUNS/%s " "$@") --out ~/tree-core-analysis/logs/full_core ${INFER_ARGS:-}
