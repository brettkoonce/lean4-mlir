#!/bin/bash
# the emitted accum-qkf32 JAX trainer from the cloud epoch-3 state; stops itself after epoch 11
cd /home/skoonce/lean/klawd_max_power/lean4-jax/jax || exit 1
D=/home/skoonce/vitb_stall_ckpts/jaxqk_from_e3
env CUDA_VISIBLE_DEVICES=0,1,2,3 XLA_PYTHON_CLIENT_MEM_FRACTION=0.97 JAX_COMPILATION_CACHE_DIR=$HOME/.jax_cache \
  LEAN_MLIR_PARAMS_OUT=$D/vitb LEAN_MLIR_CKPT_EVERY=1 LEAN_MLIR_RESUME=$D/vitb_e3.state.npz \
  TFDS_DATA_DIR=$HOME/tensorflow_datasets ../.venv/bin/python -u .lake/build/generated_vit_b_imagenet_accumqkf32.py > $D/full.log 2>&1 &
P=$!; echo $P > $D/pid
while kill -0 $P 2>/dev/null; do [ -e $D/vitb_e11.state.npz ] && { sleep 30; kill $P; break; }; sleep 30; done
wait $P; echo done > $D/done
