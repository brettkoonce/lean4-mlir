#!/bin/bash
W=/home/skoonce/vitb_stall_ckpts/f32attn_wd; C=$W/.lake/build/vitbin_emaaccdp2x128x4wxdropeps0000001smxerfbf16_ckpt_xla.bin; last=3
while true; do
  e=$(tr -cd 0-9 < $C.epoch 2>/dev/null); e=${e:-0}
  if [ "$e" -gt "$last" ]; then sleep 20; head -c 346270624 $C > $W/snaps/theta_e$e.bin; echo "$(date '+%F %T') snapped e$e" >> $W/snaps/snap.log; last=$e; fi
  [ "$e" -ge 11 ] && exit 0
  sleep 30
done
