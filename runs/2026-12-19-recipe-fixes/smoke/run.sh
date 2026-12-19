#!/bin/bash
# 200 optimizer steps each of the 2026-12 JAX trainers: OOM / NaN / step time / peak memory
M=/home/skoonce/mix_smoke/s2612; cd /home/skoonce/lean/klawd_max_power/lean4-jax/jax || exit 1
for n in convnext_tiny_imagenet_full vit_b_imagenet_accumqkf32 vit_tiny_imagenet resnet50_imagenet_rsbfaithful mobilenet_v4_imagenet_full; do
  env CUDA_VISIBLE_DEVICES=0,1,2,3 JAX_COMPILATION_CACHE_DIR=$HOME/.jax_cache LEAN_MLIR_PARAMS_OUT=$M/$n LEAN_MLIR_CKPT_EVERY=1 \
    TFDS_DATA_DIR=$HOME/tensorflow_datasets ../.venv/bin/python -u .lake/build/generated_$n.py > $M/$n.log 2>&1 &
  P=$!; echo $P > $M/$n.pid; peak=0; t0=$(date +%s)
  while kill -0 $P 2>/dev/null; do
    m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1); [ "$m" -gt "$peak" ] && peak=$m
    [ "$(grep -c '^  step ' $M/$n.log)" -ge 2 ] && { kill $P; break; }
    [ $(( $(date +%s) - t0 )) -gt 2400 ] && { echo TIMEOUT >> $M/$n.log; kill $P; break; }
    sleep 10
  done
  wait $P 2>/dev/null; echo "$n peak_mib=$peak | $(grep '^  step ' $M/$n.log | tail -1) | oom=$(grep -ci 'out of memory\|RESOURCE_EXHAUSTED' $M/$n.log) nan=$(grep -c 'loss=nan' $M/$n.log)"
  sleep 20
done
echo ALLDONE
