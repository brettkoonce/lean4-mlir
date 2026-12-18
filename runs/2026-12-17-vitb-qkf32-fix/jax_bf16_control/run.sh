#!/bin/bash
cd /home/skoonce/lean/klawd_max_power/lean4-jax/jax || exit 1
D=/home/skoonce/vitb_stall_ckpts/jax_from_e3
exec env CUDA_VISIBLE_DEVICES=0,1,2,3 XLA_PYTHON_CLIENT_MEM_FRACTION=0.97 JAX_COMPILATION_CACHE_DIR=$HOME/.jax_cache \
  LEAN_MLIR_PARAMS_OUT=$D/vitb LEAN_MLIR_CKPT_EVERY=1 LEAN_MLIR_RESUME=$D/vitb_e3.state.npz \
  TFDS_DATA_DIR=$HOME/tensorflow_datasets ../.venv/bin/python -u .lake/build/generated_vit_b_imagenet_accum.py
