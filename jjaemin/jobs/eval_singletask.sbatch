#!/bin/bash
#SBATCH --job-name=tcseg-eval-single
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/home/jjaemin/tree-core-analysis/logs/%x-%j.out

# Score the two single-task runs: whole-core duct scores for the duct-only model, ring skeleton F1 for both
# (the joint seed-1 model rides along as the reference on identical tiles).
set -euo pipefail
S=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/jjaemin
export HF_HOME=$S/hf_home HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
export RUNS=$S/data/runs
UP=$HOME/tree-core-analysis-upstream/tcseg
LOGS=$HOME/tree-core-analysis/logs
PY=$HOME/venvs/tcseg/bin/python
trap 'touch $LOGS/fullcore/.single_end' EXIT
cd $HOME/tree-core-analysis/tcseg
source slurm/_node_local.sh
nl_extract_processed || exit 2
export PROCESSED
cd "$UP"
export PYTHONPATH=$PWD:$PWD/scripts
$PY $LOGS/fullcore/eval_rimaware.py --splits val test --out $LOGS/eval_rimaware \
    --runs $HOME/tcseg-runs/random_segformer_ductonly_s0
$PY scripts/eval_objects.py --full-core --splits val test --device auto \
    --runs $HOME/tcseg-runs/random_segformer_ductonly_s0 --out $LOGS/eval_objects_fullcore
$PY scripts/compare_runs.py --runs $RUNS/random_segformer_s1 $HOME/tcseg-runs/random_segformer_ringonly_s0 \
    $HOME/tcseg-runs/random_segformer_ductonly_s0 --out $LOGS/compare_singletask --n-tiles 4
touch $LOGS/fullcore/.single_done
