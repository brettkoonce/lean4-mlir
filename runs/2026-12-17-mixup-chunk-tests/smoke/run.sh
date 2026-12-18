#!/bin/bash
# three epochs each of the JAX RSB-A2 and A1 trainers (post mix8), scratch checkpoints
M=/home/skoonce/mix_smoke; cd /home/skoonce/lean/klawd_max_power/lean4-jax/jax || exit 1
for n in a2accum a1; do
  env CUDA_VISIBLE_DEVICES=0,1,2,3 JAX_COMPILATION_CACHE_DIR=$HOME/.jax_cache LEAN_MLIR_PARAMS_OUT=$M/$n LEAN_MLIR_CKPT_EVERY=1 \
    TFDS_DATA_DIR=$HOME/tensorflow_datasets ../.venv/bin/python -u .lake/build/generated_resnet50_imagenet_$n.py > $M/$n.log 2>&1 &
  P=$!; echo $P > $M/$n.pid
  while kill -0 $P 2>/dev/null; do [ -e $M/${n}_e3.state.npz ] && { kill $P; break; }; sleep 20; done
  wait $P; sleep 30
done
echo done > $M/done
