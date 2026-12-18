#!/bin/bash
# usage: runcfg.sh <tag> <weights.bin>   (masks.npy must already be in place)
set -e; cd /tmp/claude-1000/s/984440531415/scratchpad/tie; F="grep -v ^[IW]0000\|cpu_feature\|rebuild\|absl\|ptxas"
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 /home/skoonce/lean/klawd_max_power/lean4-jax/.venv/bin/python3 ref_jax_mask32.py /home/skoonce/lean/klawd_max_power/lean4-jax/jax/generated/generated_vit_b_imagenet_accum.py $2 $1_Gref.bin 2>&1 | grep "losses"
F32=1 CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 /home/skoonce/lean/klawd_max_power/lean4-jax/.venv/bin/python3 ref_jax_mask32.py /home/skoonce/lean/klawd_max_power/lean4-jax/jax/generated/generated_vit_b_imagenet_accum.py $2 $1_Gref32.bin 2>&1 | grep "losses"
CUDA_VISIBLE_DEVICES=0,1,2,3 XLA_PYTHON_CLIENT_MEM_FRACTION=0.97 /home/skoonce/lean/klawd_max_power/lean4-jax/.venv/bin/python3 ver_step_mask.py /home/skoonce/lean/klawd_max_power/lean4-jax /home/skoonce/lean/klawd_max_power/lean4-jax/verified_mlir/vitbin_emaaccdp2x128x4wxdropeps0000001smxerfbf16_train_step.mlir $2 $1 2>&1 | grep "apply step"
rm -f $1_theta.bin $1_m.bin $1_v.bin $1_ema.bin $1_G1.bin
/home/skoonce/lean/klawd_max_power/lean4-jax/.venv/bin/python3 cmp3.py /home/skoonce/lean/klawd_max_power/lean4-jax/verified_mlir/vitbin_emaaccdp2x128x4wxdropeps0000001smxerfbf16_train_step.mlir $1
