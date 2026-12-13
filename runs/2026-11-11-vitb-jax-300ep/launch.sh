#!/bin/bash
# ViT-B (DeiT-B) as DeiT runs it, 300 epochs (batch 1024 as 512 x 2), JAX reference path; ares 4x 4060 Ti. ~180 h.
cd /home/skoonce/lean/klawd_max_power/lean4-jax-mlir || exit 1
RUNDIR=runs/2026-11-11-vitb-jax-300ep exec scripts/supervise.sh vitb-accum-jax-4gpu
