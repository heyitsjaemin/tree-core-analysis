#!/bin/bash
#SBATCH --job-name=tcseg-train-up
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=9
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --output=/home/jjaemin/tree-core-analysis/logs/%x-%j.out

# Train one of Amritha's upstream configs unchanged (worktree at 5c7be33) while the class scratch fileset has
# no free files: the run folder is written to the node's local disk and best.pt + config + metrics.csv are
# copied to ~/tcseg-runs/<run>/ at the end (last.pt is not kept, so there is no resume).
# usage: sbatch --job-name=tcseg-NAME logs/fullcore/train_upstream_local.sbatch configs/random_segformer_ductonly.yaml --seed 0
set -euo pipefail
S=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/jjaemin
export HF_HOME=$S/hf_home HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
cd $HOME/tree-core-analysis/tcseg
source slurm/_node_local.sh
nl_extract_processed || exit 2
OUT=$NL/runs-$SLURM_JOB_ID
KEEP=$HOME/tcseg-runs
mkdir -p "$OUT" "$KEEP"
trap 'rm -rf "$OUT"' EXIT
cd $HOME/tree-core-analysis-upstream/tcseg
export PYTHONPATH=$PWD
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "upstream code: $(git rev-parse --short HEAD)"
cfg=$1; shift
$HOME/venvs/tcseg/bin/python -m tcseg.train --config "$cfg" "$@" --set out_root=$OUT data.processed=$PROCESSED
for d in "$OUT"/*/; do
  n=$(basename "$d"); mkdir -p "$KEEP/$n"
  cp "$d/best.pt" "$d/config.yaml" "$d/metrics.csv" "$KEEP/$n/"
  echo "kept $KEEP/$n: $(ls "$KEEP/$n" | tr '\n' ' ')"
done
