#!/bin/bash
#SBATCH --job-name=tcseg-rimaware
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/home/jjaemin/tree-core-analysis/logs/%x-%j.out
# usage: sbatch logs/fullcore/eval_rimaware.sbatch RUN_NAME [RUN_NAME ...]
set -euo pipefail
S=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/jjaemin
export HF_HOME=$S/hf_home HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 RUNS=$S/data/runs
LOGS=$HOME/tree-core-analysis/logs
trap 'touch $LOGS/fullcore/.rimaware_end' EXIT
cd $HOME/tree-core-analysis/tcseg
source slurm/_node_local.sh
nl_extract_processed || exit 2
export PROCESSED
cd $HOME/tree-core-analysis-upstream/tcseg
export PYTHONPATH=$PWD:$PWD/scripts
runs=(); for r in "$@"; do runs+=("$RUNS/$r"); done
$HOME/venvs/tcseg/bin/python $LOGS/fullcore/eval_rimaware.py --splits val test --runs "${runs[@]}" --out $LOGS/eval_rimaware
touch $LOGS/fullcore/.rimaware_done
