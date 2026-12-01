#!/bin/bash
#SBATCH --job-name=tcseg-train
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=9
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --output=/home/jjaemin/tree-core-analysis/logs/%x-%j.out

# usage: sbatch [--job-name=NAME] slurm/train.sbatch configs/random_unet.yaml [--seed 1] [extra train args]
set -euo pipefail
export HF_HOME=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/jjaemin/hf_home HF_HUB_OFFLINE=1                       # pretrained weights come from the home cache
export OMP_NUM_THREADS=1
cd ~/tree-core-analysis/tcseg
source slurm/_node_local.sh
nl_require_files 20 || exit 2          # a failing step inside an &&-list does not trip set -e
nl_extract_processed || exit 2
export PYTHONPATH=$PWD
nvidia-smi --query-gpu=name,memory.total --format=csv
~/venvs/tcseg/bin/python -m tcseg.train --config "$@"
