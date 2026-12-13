#!/bin/bash
# Keeps the JAX half's per-epoch checkpoints to the newest two plus every 50th epoch (ViT-B's full state is
# ~1.7 GB an epoch; keep-all would be ~500 GB over 300 epochs). Resume reads only the newest .state.npz.
# One pass; queue.sh runs it every 10 min while the JAX half is up.
B=/home/skoonce/vit_b_jax_2611/vit_b_imagenet_accum
eps=$(ls "$B"_e*.state.npz 2>/dev/null | sed -E 's/.*_e([0-9]+)\.state\.npz/\1/' | sort -n)
keep=$(echo "$eps" | tail -2)
for n in $eps; do
  [ $((n % 50)) -eq 0 ] && continue
  echo "$keep" | grep -qx "$n" && continue
  rm -f "${B}_e${n}.state.npz" "${B}_e${n}.bin"
done
