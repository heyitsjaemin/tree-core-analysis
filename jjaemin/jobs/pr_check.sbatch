#!/bin/bash
#SBATCH --job-name=tcseg-pr-check
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:50:00
#SBATCH --output=/home/jjaemin/tree-core-analysis/logs/%x-%j.out

# End-to-end check of the PR branch (~/tree-core-analysis-pr): the patched eval_objects.py, default and --rim-aware,
# on one run's validation cores; results are compared with the numbers already on disk.
set -euo pipefail
S=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/jjaemin
export HF_HOME=$S/hf_home HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 RUNS=$S/data/runs
LOGS=$HOME/tree-core-analysis/logs
trap 'touch $LOGS/fullcore/.prcheck_end' EXIT
cd $HOME/tree-core-analysis/tcseg
source slurm/_node_local.sh
nl_extract_processed || exit 2
export PROCESSED
cd $HOME/tree-core-analysis-pr/tcseg
echo "PR branch: $(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD), dirty files: $(git status --short | wc -l)"
export PYTHONPATH=$PWD:$PWD/scripts
PY=$HOME/venvs/tcseg/bin/python
$PY scripts/eval_objects.py --full-core --splits val --device cpu --runs $RUNS/random_segformer_s1 --out $LOGS/pr_check/default > $LOGS/pr_check_default.log 2>&1 &
p1=$!
$PY scripts/eval_objects.py --full-core --rim-aware --splits val --device cpu --runs $RUNS/random_segformer_s1 --out $LOGS/pr_check/rim > $LOGS/pr_check_rim.log 2>&1 &
p2=$!
wait $p1; r1=$?
wait $p2; r2=$?
echo "default exit $r1, rim-aware exit $r2"
[ $r1 -eq 0 ] && [ $r2 -eq 0 ] && touch $LOGS/fullcore/.prcheck_done
