# Keep processed/ off the class scratch fileset, which is file-count limited (shared, ~1M files).
# processed/ is stored as ONE tar in scratch ($DATA/processed.tar) and unpacked onto the compute
# node's local disk at the start of every job. base.yaml's data.processed points inside $NL.
# Usage in an sbatch script, after `cd ~/tree-core-analysis/tcseg`:
#     source slurm/_node_local.sh && nl_require_files 20 && nl_extract_processed
DATA=${DATA:-/scratch/eecs542f26s001_class_root/eecs542f26s001_class/jjaemin/data}
NL=${NL:-/tmp/$USER/tcseg}                       # node-local root
PROCESSED=$NL/processed
PROCESSED_TAR=$DATA/processed.tar

scratch_files_free() {                           # fileset headroom = quota - used - in_doubt
  /usr/lpp/mmfs/bin/mmlsquota -j eecs542f26s001_class_root gl-scratch 2>/dev/null | tail -1 \
    | awk -F'|' '{split($2, a, " "); print a[2] - a[1] - a[4]}'
}

nl_require_files() {                             # abort before creating anything if scratch is full
  local need=$1 ff; ff=$(scratch_files_free)
  echo "scratch files free: ${ff:-unknown} (need $need)"
  if ! [ "${ff:-x}" -ge "$need" ] 2>/dev/null; then
    echo "ABORT: class scratch fileset has ${ff:-unknown} files free; need $need" >&2; return 2
  fi
}

nl_extract_processed() {                         # idempotent; safe when two of my jobs share a node
  mkdir -p "$NL"
  exec 9>"$NL/.processed.lock"; flock 9
  if [ ! -f "$PROCESSED/.ready" ] || [ "$PROCESSED_TAR" -nt "$PROCESSED/.ready" ]; then
    echo "unpacking $PROCESSED_TAR ($(du -h "$PROCESSED_TAR" | cut -f1)) -> $NL on $(hostname)"
    rm -rf "$PROCESSED"; tar -xf "$PROCESSED_TAR" -C "$NL" && touch "$PROCESSED/.ready"
  else
    echo "node-local $PROCESSED already current on $(hostname)"
  fi
  flock -u 9; exec 9>&-
  echo "processed: $(find "$PROCESSED" -type f | wc -l) files, $(du -sh "$PROCESSED" | cut -f1)"
}

nl_pack_processed() {                            # one file in scratch, replaced atomically
  tar -cf "$PROCESSED_TAR.tmp" -C "$NL" --exclude='processed/.ready' processed \
    && mv -f "$PROCESSED_TAR.tmp" "$PROCESSED_TAR"
  touch "$PROCESSED/.ready"                      # this node's copy is now current
  echo "packed $PROCESSED_TAR ($(du -h "$PROCESSED_TAR" | cut -f1))"
}
