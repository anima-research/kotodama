#!/bin/bash
# Strands training (kotodama.training.strands_train): torchrun over the strands trainer on one node.
# GPUs: NPROC (else KOTODAMA_NPROC, which tools/_env.sh sets from CUDA_VISIBLE_DEVICES when unset; default 8).
# Usage: tools/run_strands_train.sh --init <scratch|ckpt> --sources <spec.json> --out <run dir> --total_steps N [...]
# torchrun runs in its own process group. Once rank 0 has written <out>/DONE (after the final save), the group gets
# 60 s to exit and is then terminated, and the launcher exits 0: a rank that does not exit on its own after the run
# would otherwise hold the job open.
set -u
source "$(dirname -- "${BASH_SOURCE[0]}")/_env.sh"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1  # persist FA4 JIT kernels to disk
OUT=""; prev=""
for x in "$@"; do [ "$prev" = "--out" ] && OUT="$x"; prev="$x"; done
[ -n "$OUT" ] || { echo "run_strands_train.sh: --out is required" >&2; exit 2; }
rm -f "$OUT/DONE"
setsid torchrun --standalone --nproc_per_node="${NPROC:-${KOTODAMA_NPROC:-8}}" -m kotodama.training.strands_train "$@" &
PID=$!
while kill -0 "$PID" 2>/dev/null; do
  if [ -f "$OUT/DONE" ]; then
    for _ in $(seq 60); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
    if kill -0 "$PID" 2>/dev/null; then
      echo "run_strands_train.sh: DONE marker seen, ranks still up after 60 s: terminating the group" >&2
      kill -TERM -- "-$PID" 2>/dev/null; sleep 10; kill -KILL -- "-$PID" 2>/dev/null
    fi
    exit 0
  fi
  sleep 5
done
wait "$PID"
