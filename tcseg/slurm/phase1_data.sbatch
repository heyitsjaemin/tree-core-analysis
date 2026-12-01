#!/bin/bash
#SBATCH --job-name=tcseg-phase1
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --output=/home/jjaemin/tree-core-analysis/logs/%x-%j.out

# Phase 1: extract zips (top level only) -> registry -> ring traces -> per-core label cache.
# The class scratch fileset is file-count limited, so everything is built on the compute node's
# local disk and exactly ONE file lands in scratch: $DATA/processed.tar (slurm/_node_local.sh).
# The raw extraction is per job and deleted at the end; nothing after Phase 1 reads raw/.
set -euo pipefail
cd ~/tree-core-analysis/tcseg
source slurm/_node_local.sh
PY=~/venvs/tcseg/bin/python
RAW=$NL/raw-${SLURM_JOB_ID:-local}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# 0. preflight: scratch headroom for the single tar; node-local room for raw + processed
nl_require_files 10
mkdir -p "$RAW" "$NL"; trap 'rm -rf "$RAW"' EXIT
avail_gb=$(df --output=avail -BG "$NL" | tail -1 | tr -dc '0-9')
if [ "${avail_gb:-0}" -lt 30 ]; then
  echo "ABORT: only ${avail_gb:-?}G free under $NL; raw + processed need ~30G" >&2; exit 2
fi
echo "node-local root: $NL (${avail_gb}G free) on $(hostname)"
rm -rf "$PROCESSED"; mkdir -p "$PROCESSED"       # Phase 1 is a clean rebuild

# 1. extract, flattened; the RoiSet zips inside stay zipped.
#    Python zipfile, not unzip: UnZip 6.00 on the cluster misflags >4 GB zip64 archives as zip bombs.
for kind in tif:all-tif-files csv:all-csv-files pos:all-pos-files roizip:all-zip-files; do
  d=$RAW/${kind%%:*}; z=$DATA/${kind#*:}-nov16.zip
  if [ ! -f "$d/.done" ]; then
    mkdir -p "$d"
    $PY - "$z" "$d" <<'PYEOF'
import sys, zipfile, os
z, d = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(z) as zf:
    for i in zf.infolist():
        name = os.path.basename(i.filename)            # flatten, like unzip -j
        if i.is_dir() or not name or "__MACOSX" in i.filename or name.startswith("."):
            continue
        out = os.path.join(d, name)
        if os.path.exists(out) and os.path.getsize(out) == i.file_size:
            continue                                   # already complete
        with zf.open(i) as src, open(out + ".part", "wb") as dst:   # CRC checked on read
            while chunk := src.read(1 << 24):
                dst.write(chunk)
        os.replace(out + ".part", out)                 # no half-written files left behind
PYEOF
    touch "$d/.done"
  fi
  echo "$d: $(ls "$d" | wc -l) files"
done

# 2. registry: manifest.csv, EXCLUDED.md, registry.json
$PY -m tcseg.registry --raw $RAW --out $PROCESSED

# 3. ring traces for used cores (intermediates deleted per core)
$PY -m tcseg.run_ring_tracer --registry $PROCESSED/registry.json \
    --out $PROCESSED/rings --workers 8 ${TRACER_FORCE:+--force}

# 4. per-core arrays + qa.png
$PY -m tcseg.labels --registry $PROCESSED/registry.json \
    --rings $PROCESSED/rings --out $PROCESSED/cores

echo "files under processed: $(find $PROCESSED -type f | wc -l)"
du -sh $RAW $PROCESSED

# 5. one file into scratch
nl_pack_processed
echo "scratch files free after: $(scratch_files_free)"
