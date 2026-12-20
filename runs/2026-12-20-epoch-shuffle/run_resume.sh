#!/bin/bash
# resume plumbing, verified RSB-A3: epochs cut to 36 records (36 % 8 producers = 4), one epoch, stop, restart
cd /home/skoonce/lean/klawd_max_power/lean4-jax || exit 1; M=runs/2026-12-20-epoch-shuffle/resume; JOB=r50-a3-wxclip4x128-bf16-4gpu
for pass in 1 2; do
  (
    REST_EPOCHS=""; REST_SECS=1800; TEMP_MAX=0; TEMP_RESUME=""; STALL_SECS=1800
    MAX_ATTEMPTS=60; ENV_EXTRA=(); PRECHECK=""; RECIPE=""; POLL_SECS=10; EPOCH_SECS=0
    . scripts/jobs/$JOB.conf > /dev/null
    exec env CUDA_VISIBLE_DEVICES="$DEVS" "${ENV_EXTRA[@]}" LEAN_MLIR_CKPT_TAG=smokeperm LEAN_MLIR_G2_STEPS=36 LEAN_MLIR_SKIP_EVAL=1 LEAN_MLIR_MAX_EPOCHS=$pass "${CMD[@]}"
  ) > $M/pass$pass.log 2>&1
  echo "pass $pass rc=$?"
done
