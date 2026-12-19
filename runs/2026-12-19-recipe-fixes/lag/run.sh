#!/bin/bash
cd /home/skoonce/vitb_stall_ckpts/lag_wd
exec env CUDA_VISIBLE_DEVICES=0,1,2,3 PJRT_PLUGIN=.venv/lib/python3.12/site-packages/jax_plugins/xla_cuda12/xla_cuda_plugin.so PJRT_REPLICAS=4 LEAN_MLIR_REPLICAS=4 LEAN_MLIR_MEM_FRACTION=0.97 LEAN_MLIR_VARIANT=emaaccdp2x128x4wxdropeps0000001smxerfbf16 LEAN_MLIR_BATCH=128 LEAN_MLIR_EPOCHS=300 SHIM_WORKERS=4 LEAN_MLIR_SHIM_RESPAWN_EPOCHS=10 LEAN_MLIR_MAX_EPOCHS=12 LEAN_MLIR_SCHED_LAG=1 .lake/build/bin/vit-b-imagenet-verified data
