#!/bin/bash
#SBATCH --job-name=tcseg-rimcheck
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/home/jjaemin/tree-core-analysis/logs/%x-%j.out
set -euo pipefail
S=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/jjaemin
export HF_HOME=$S/hf_home HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 RUNS=$S/data/runs
LOGS=$HOME/tree-core-analysis/logs
trap 'touch $LOGS/fullcore/.rimcheck_end' EXIT
cd $HOME/tree-core-analysis/tcseg
source slurm/_node_local.sh
nl_extract_processed || exit 2
export PROCESSED
cd $HOME/tree-core-analysis-upstream/tcseg
export PYTHONPATH=$PWD:$PWD/scripts
$HOME/venvs/tcseg/bin/python $LOGS/fullcore/rimcheck.py $LOGS/fullcore/rimcheck random_segformer_s1 \
    PLS0106A PMN0607A PLN0507A PIMOpilot_p02_t09 PLS0113A
