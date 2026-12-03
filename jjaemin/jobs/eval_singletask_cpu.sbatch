#!/bin/bash
#SBATCH --job-name=tcseg-eval-single-cpu
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/home/jjaemin/tree-core-analysis/logs/%x-%j.out

# CPU fallback for eval_singletask.sbatch while the GPU queue is busy: duct scores of the duct-only model under both
# component rules (val + test), and ring skeleton F1 of the ring-only and duct-only models next to the joint seed-1 model.
set -euo pipefail
S=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/jjaemin
export HF_HOME=$S/hf_home HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 RUNS=$S/data/runs
LOGS=$HOME/tree-core-analysis/logs
KEEP=$HOME/tcseg-runs
trap 'touch $LOGS/fullcore/.single_end' EXIT
cd $HOME/tree-core-analysis/tcseg
source slurm/_node_local.sh
nl_extract_processed || exit 2
export PROCESSED
cd $HOME/tree-core-analysis-upstream/tcseg
export PYTHONPATH=$PWD:$PWD/scripts
PY=$HOME/venvs/tcseg/bin/python
$PY $LOGS/fullcore/eval_rimaware.py --splits val test --out $LOGS/eval_rimaware --runs $KEEP/random_segformer_ductonly_s0 > $LOGS/single_cpu_duct.log 2>&1 &
p1=$!
$PY scripts/compare_runs.py --runs $RUNS/random_segformer_s1 $KEEP/random_segformer_ringonly_s0 $KEEP/random_segformer_ductonly_s0 \
    --out $LOGS/compare_singletask --n-tiles 4 > $LOGS/single_cpu_ring.log 2>&1 &
p2=$!
wait $p1; r1=$?
wait $p2; r2=$?
echo "duct scores exit $r1, ring scores exit $r2"
[ $r1 -eq 0 ] && [ $r2 -eq 0 ] && touch $LOGS/fullcore/.single_done
