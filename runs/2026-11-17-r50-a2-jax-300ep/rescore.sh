#!/bin/bash
# The A2 JAX run's e300 weights rescored over the full 50k through f32 (EVAL_DTYPE=f32), writing the
# per-image top-1 bitmap (DUMP_CORRECT) that the McNemar pairing with the verified run's e300 bitmap
# needs — the run itself dumped none. The template is runs/2026-10-12-r50-a3-jax/rescore.sh.
#
# As run 2026-12-16 on atlas's CPU (no GPU there), niced and held to 16 cores because the box was busy:
#   CKPT=<the run's archive>/resnet50_imagenet_a2accum_e300.state.npz nice -n 19 taskset -c 0-15 ./rescore.sh
# PY=~/.venv-score/bin/python (the pins of jax/requirements-cuda-lock.txt, CPU wheels), JAX_PLATFORMS=cpu.
set -u
cd "$(dirname "$0")/../../jax" || exit 1
R=../runs/2026-11-17-r50-a2-jax-300ep
PY="${PY:-$HOME/.venv-score/bin/python}"
mkdir -p "$R/bitmaps"
JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}" JAX_COMPILATION_CACHE_DIR=/home/skoonce/.jax_cache \
TFDS_DATA_DIR="${TFDS_DATA_DIR:-/home/skoonce/tensorflow_datasets}" \
GEN=generated/generated_resnet50_imagenet_a2accum.py \
CKPT="${CKPT:?the e300 .state.npz}" BATCH=200 PROTOCOL=train \
EVAL_DTYPE=f32 DUMP_CORRECT=$R/bitmaps/r50-a2_jax_e300_f32 LABEL="r50-a2 jax 2611 e300 f32" \
  "$PY" -u scripts/eval_full50k.py 2>&1 | tee "$R/rescore_f32.log"
