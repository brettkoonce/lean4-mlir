#!/bin/bash
W=/home/skoonce/vitb_stall_ckpts/lag_wd; C=$W/.lake/build/vitbin_emaaccdp2x128x4wxdropeps0000001smxerfbf16_ckpt_xla.bin; last=0
while true; do
  e=$(tr -cd 0-9 < $C.epoch 2>/dev/null); e=${e:-0}
  if [ "$e" -gt "$last" ]; then sleep 20; head -c 346270624 $C > $W/snaps/theta_e$e.bin; echo "$(date '+%F %T') snapped e$e" >> $W/snaps/snap.log; last=$e; fi
  [ "$e" -ge 12 ] && exit 0
  kill -0 $(cat $W/pid) 2>/dev/null || exit 0
  sleep 30
done
