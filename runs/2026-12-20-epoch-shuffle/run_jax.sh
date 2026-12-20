#!/bin/bash
# 200 optimizer steps each of four JAX trainers under the epoch permutation: OOM / NaN / step time
R=/home/skoonce/lean/klawd_max_power/lean4-jax; M=$R/runs/2026-12-20-epoch-shuffle/jax; S=${SCRATCH:-/tmp/jaxsmoke}; cd $R/jax || exit 1
for n in convnext_tiny_imagenet_full vit_tiny_imagenet resnet50_imagenet_rsbfaithful resnet50_imagenet_a2accum; do
  env CUDA_VISIBLE_DEVICES=0,1,2,3 JAX_COMPILATION_CACHE_DIR=$HOME/.jax_cache LEAN_MLIR_PARAMS_OUT=$S/$n LEAN_MLIR_CKPT_EVERY=1 \
    TFDS_DATA_DIR=$HOME/tensorflow_datasets ../.venv/bin/python -u .lake/build/generated_$n.py > $M/$n.log 2>&1 &
  P=$!; t0=$(date +%s)
  while kill -0 $P 2>/dev/null; do
    [ "$(grep -c '^  step ' $M/$n.log)" -ge 2 ] && { kill $P; break; }
    [ $(( $(date +%s) - t0 )) -gt 2400 ] && { echo TIMEOUT >> $M/$n.log; kill $P; break; }
    sleep 10
  done
  wait $P 2>/dev/null; echo "$n | $(grep '^  step ' $M/$n.log | tail -1) | oom=$(grep -ci 'out of memory\|RESOURCE_EXHAUSTED' $M/$n.log) nan=$(grep -c 'loss=nan' $M/$n.log) banner=$(grep -c '^shuffle: one permutation' $M/$n.log)"
  sleep 20
done
echo ALLDONE
