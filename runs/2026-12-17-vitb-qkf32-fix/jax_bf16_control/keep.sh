#!/bin/bash
# hardlink each epoch state so the trainer's pruner cannot drop it; stop the trainer after epoch 11
D=/home/skoonce/vitb_stall_ckpts/jax_from_e3; P=$(cat $D/pid)
while kill -0 $P 2>/dev/null; do
  for f in $D/vitb_e*.state.npz; do [ -e "$f" ] && [ ! -e $D/keep/${f##*/} ] && { sleep 20; ln -f $f $D/keep/; echo "$(date -u +%T) kept ${f##*/}" >> $D/keep.log; }; done
  [ -e $D/keep/vitb_e11.state.npz ] && { kill $P; echo "$(date -u +%T) stopped at e11" >> $D/keep.log; break; }
  sleep 30
done
