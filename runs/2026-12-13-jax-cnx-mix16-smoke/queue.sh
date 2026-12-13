#!/bin/bash
# GPU smoke for 977abef9 (jax/cnx-sb-mix16): the ConvNeXt-S/B JAX trainers with MIX_CHUNKS = 16, run
# directly under `timeout` (S 15 min, B 20 min at XLA_PYTHON_CLIENT_MEM_FRACTION=0.97, the conf's env), no
# LEAN_MLIR_PARAMS_OUT so no checkpoint. Checks: no RESOURCE_EXHAUSTED, step time against the per-step-draw
# trainers' 3,954 ms (S, runs/2026-12-13-jax-a1-feed-cnxs-smoke/) and 5.63 s (B, runs/2026-10-12-cnxb-jax-smoke/).
set -u
D=$(cd "$(dirname "$0")" && pwd); R=$(cd "$D/../.." && pwd); cd "$R"
stamp() { while IFS= read -r l; do printf '%s\t%s\n' "$(date +%s.%N)" "$l"; done; }
run() {  # $1 = name, $2 = secs, $3 = trainer (relative to jax/), rest = extra env
  local name=$1 secs=$2 tr=$3; shift 3
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . && { echo "⛔ GPUs busy before $name"; return 1; }
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 5 > "$D/gpu_$name.csv" & local gp=$!
  ( cd jax && timeout --kill-after=30 "$secs" env JAX_COMPILATION_CACHE_DIR=/home/skoonce/.jax_cache \
      TFDS_DATA_DIR=/home/skoonce/tensorflow_datasets "$@" ../.venv/bin/python -u "$tr" 2>&1 ) | stamp > "$D/$name.log"
  echo "$name exit ${PIPESTATUS[0]}"
  kill $gp; sleep 30
  .venv/bin/python runs/2026-10-07-d17-reprobe/winrate.py "$D/$name.log"
}
echo "start $(date) on $(git rev-parse --short HEAD) ($(git branch --show-current))$(git diff --quiet || echo ' dirty')"
scripts/regen_jax_generated.sh box || { echo "⛔ jax/.lake/build is stale"; exit 1; }
echo "== cnxs mix16 $(date)"; run cnxs_mix16  900 .lake/build/generated_convnext_s_imagenet.py
echo "== cnxb mix16 $(date)"; run cnxb_mix16 1200 .lake/build/generated_convnext_b_imagenet.py XLA_PYTHON_CLIENT_MEM_FRACTION=0.97
echo "done $(date)"
