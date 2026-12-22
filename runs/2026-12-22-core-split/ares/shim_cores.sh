#!/bin/bash
# SHIM_PYTHON wrapper for a timing test: loaders stay off the cores reserved for the trainer.
exec taskset -c "$SHIM_CORES" /home/skoonce/lean/klawd_max_power/lean4-jax/.venv/bin/python3 "$@"
