#!/bin/bash
#SBATCH --job-name=tcseg-sizecal-gpu
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/home/jjaemin/tree-core-analysis/logs/%x-%j.out
# Per-core duct threshold test (size_calibration.py) for the two seeds of the main setting.
set -euo pipefail
S=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/jjaemin
export HF_HOME=$S/hf_home HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 RUNS=$S/data/runs
LOGS=$HOME/tree-core-analysis/logs
trap 'touch $LOGS/fullcore/.sizecal_gpu_end' EXIT
cd $HOME/tree-core-analysis/tcseg
source slurm/_node_local.sh
nl_extract_processed || exit 2
export PROCESSED
cd $HOME/tree-core-analysis-upstream/tcseg
export PYTHONPATH=$PWD:$PWD/scripts
$HOME/venvs/tcseg/bin/python $LOGS/fullcore/size_calibration.py $LOGS/size_calibration/gpu random_segformer_s1 random_segformer_s2
touch $LOGS/fullcore/.sizecal_gpu_done
