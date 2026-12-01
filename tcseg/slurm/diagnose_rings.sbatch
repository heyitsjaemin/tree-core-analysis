#!/bin/bash
#SBATCH --job-name=tcseg-diag-rings
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/home/jjaemin/tree-core-analysis/logs/%x-%j.out

# usage: sbatch slurm/diagnose_rings.sbatch FOCUS_CORE RUN_NAME [RUN_NAME ...]
#   writes ~/tree-core-analysis/logs/diagnose_rings/  (home, not scratch)
set -euo pipefail
export HF_HOME=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/jjaemin/hf_home HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
RUNS=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/jjaemin/data/runs
focus=$1; shift
cd ~/tree-core-analysis/tcseg
source slurm/_node_local.sh
nl_require_files 20 || exit 2          # a failing step inside an &&-list does not trip set -e
nl_extract_processed || exit 2
export PYTHONPATH=$PWD:$PWD/scripts
~/venvs/tcseg/bin/python scripts/diagnose_rings.py --focus $focus \
    --runs $(printf "$RUNS/%s " "$@") --out ~/tree-core-analysis/logs/diagnose_rings
