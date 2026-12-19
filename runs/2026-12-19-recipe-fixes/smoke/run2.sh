#!/bin/bash
# (1) the ViT-B qkf32 JAX trainer again, under its conf's memory fraction; (2) one epoch each of three
# verified trainers under their conf's env, on a scratch checkpoint tag.
M=/home/skoonce/mix_smoke/s2612; R=/home/skoonce/lean/klawd_max_power/lean4-jax
cd $R/jax || exit 1
n=vit_b_imagenet_accumqkf32
env CUDA_VISIBLE_DEVICES=0,1,2,3 XLA_PYTHON_CLIENT_MEM_FRACTION=0.97 JAX_COMPILATION_CACHE_DIR=$HOME/.jax_cache LEAN_MLIR_PARAMS_OUT=$M/$n LEAN_MLIR_CKPT_EVERY=1 \
  TFDS_DATA_DIR=$HOME/tensorflow_datasets ../.venv/bin/python -u .lake/build/generated_$n.py > $M/$n.log 2>&1 &
P=$!; t0=$(date +%s)
while kill -0 $P 2>/dev/null; do
  [ "$(grep -c '^  step ' $M/$n.log)" -ge 2 ] && { kill $P; break; }
  [ $(( $(date +%s) - t0 )) -gt 2400 ] && { echo TIMEOUT >> $M/$n.log; kill $P; break; }
  sleep 10
done
wait $P 2>/dev/null; echo "$n | $(grep '^  step ' $M/$n.log | tail -1) | oom=$(grep -ci 'RESOURCE_EXHAUSTED' $M/$n.log) nan=$(grep -c 'loss=nan' $M/$n.log)"
sleep 20
cd $R || exit 1
for JOB in r50-a3-wxclip4x128-bf16-4gpu vit-default-emabf16-4gpu cnx-default-emabf16-4gpu; do
  (
    REST_EPOCHS=""; REST_SECS=1800; TEMP_MAX=0; TEMP_RESUME=""; STALL_SECS=1800
    MAX_ATTEMPTS=60; ENV_EXTRA=(); PRECHECK=""; RECIPE=""; POLL_SECS=10; EPOCH_SECS=0
    . scripts/jobs/$JOB.conf > /dev/null
    exec timeout 3000 env CUDA_VISIBLE_DEVICES="$DEVS" "${ENV_EXTRA[@]}" LEAN_MLIR_CKPT_TAG=smoke2612 LEAN_MLIR_MAX_EPOCHS=1 "${CMD[@]}"
  ) > $M/ver_$JOB.log 2>&1
  echo "$JOB rc=$? | $(grep '^Epoch 1/' $M/ver_$JOB.log | cut -c1-80) | $(grep 'epoch 1:' $M/ver_$JOB.log | cut -c1-90) | banners: $(grep -c 'COOLDOWN\|SCHEDULE LAG\|LIVE weights\|nn.Linear' $M/ver_$JOB.log)"
  sleep 20
done
echo ALLDONE
