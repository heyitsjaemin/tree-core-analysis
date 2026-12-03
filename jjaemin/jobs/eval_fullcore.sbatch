#!/bin/bash
#SBATCH --job-name=tcseg-fullcore
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/home/jjaemin/tree-core-analysis/logs/%x-%j.out

# Re-score my checkpoints with Amritha's whole-core protocol (upstream 5c7be33, eval_objects.py --full-core:
# stitch each core from 512-px tiles at stride 384 with Hann blending, then match once per core).
# usage: sbatch logs/fullcore/eval_fullcore.sbatch RUN_NAME [RUN_NAME ...]
set -euo pipefail
S=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/jjaemin
export HF_HOME=$S/hf_home HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
export RUNS=$S/data/runs
UP=$HOME/tree-core-analysis-upstream/tcseg
LOGS=$HOME/tree-core-analysis/logs
PY=$HOME/venvs/tcseg/bin/python
trap 'touch $LOGS/fullcore/.job_end' EXIT
cd $HOME/tree-core-analysis/tcseg
source slurm/_node_local.sh
nl_extract_processed || exit 2
export PROCESSED
cd "$UP"
export PYTHONPATH=$PWD:$PWD/scripts
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "upstream code: $(git rev-parse --short HEAD)"
runs=(); for r in "$@"; do runs+=("$RUNS/$r"); done

echo "=== 1a. whole-core duct scores, validation ($(date +%T))"
$PY scripts/eval_objects.py --full-core --splits val --device auto --runs "${runs[@]}" --out $LOGS/eval_objects_fullcore
touch $LOGS/fullcore/.val_done

echo "=== 2. annotated duct sizes per core + stretches for the poster figures ($(date +%T))"
$PY $LOGS/fullcore/poster_export.py stats $LOGS/fullcore || echo "STEP FAILED: label stats"
$PY $LOGS/fullcore/poster_export.py export $LOGS/fullcore/stretch \
    PLN0507A=random_segformer_tv_a30b70_s0,random_segformer_s1,random_segformer_tv_a90b10_s0 \
    PIMOpilot_p02_t12=random_segformer_tv_a30b70_s0,random_segformer_s1,random_segformer_tv_a90b10_s0 \
    PBN0912A=random_segformer_s1 PBN1102A=random_segformer_s1 || echo "STEP FAILED: stretch export"
touch $LOGS/fullcore/.export_done

echo "=== 3. ring skeleton F1 on the validation tiles ($(date +%T))"
$PY scripts/compare_runs.py --runs "${runs[@]}" --out $LOGS/compare_all14 --n-tiles 4 || echo "STEP FAILED: compare_runs"
touch $LOGS/fullcore/.ring_done

echo "=== 1b. whole-core duct scores, test ($(date +%T))"
$PY scripts/eval_objects.py --full-core --splits test --device auto --runs "${runs[@]}" --out $LOGS/eval_objects_fullcore
touch $LOGS/fullcore/.test_done
echo "=== done ($(date +%T))"
