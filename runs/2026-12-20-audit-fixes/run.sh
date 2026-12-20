#!/bin/bash
# step time of three verified trainers after the 2026-12-20 audit fixes (pilUint8, fileShuffleTf, augFillReflect, Ti patch-embed bias), scratch checkpoint tag
cd /home/skoonce/lean/klawd_max_power/lean4-jax || exit 1; M=runs/2026-12-20-audit-fixes/verified
for spec in "mnv4-full-4gpu 300 900" "vit-default-emabf16-4gpu 200 500" "cnx-default-emabf16-4gpu 200 500"; do
  set -- $spec; JOB=$1; A=$2; B=$3
  (
    REST_EPOCHS=""; REST_SECS=1800; TEMP_MAX=0; TEMP_RESUME=""; STALL_SECS=1800
    MAX_ATTEMPTS=60; ENV_EXTRA=(); PRECHECK=""; RECIPE=""; POLL_SECS=10; EPOCH_SECS=0
    . scripts/jobs/$JOB.conf > /dev/null
    exec env CUDA_VISIBLE_DEVICES="$DEVS" "${ENV_EXTRA[@]}" LEAN_MLIR_CKPT_TAG=smokeaudit LEAN_MLIR_MAX_EPOCHS=1 "${CMD[@]}"
  ) > $M/$JOB.log 2>&1 &
  P=$!; ta=""; t0=$(date +%s)
  while kill -0 $P 2>/dev/null; do
    n=$(grep -o '^  step [0-9]*' $M/$JOB.log | tail -1 | awk '{print $2}'); n=${n:-0}
    [ -z "$ta" ] && [ "$n" -ge "$A" ] && { ta=$(date +%s.%N); na=$n; }
    [ -n "$ta" ] && [ "$n" -ge "$B" ] && { tb=$(date +%s.%N); nb=$n; break; }
    [ $(( $(date +%s) - t0 )) -gt 2400 ] && break
    sleep 2
  done
  kids=$(pgrep -P $P); kill $P 2>/dev/null; sleep 3; [ -n "$kids" ] && kill $kids 2>/dev/null; wait $P 2>/dev/null; sleep 5
  [ -n "$tb" ] && echo "$JOB: $(echo "($tb - $ta) * 1000 / ($nb - $na)" | bc -l | cut -c1-6) ms a record over steps $na-$nb | $(grep -c 'one permutation of the split\|file list reshuffled' $M/$JOB.log) stream banners | last: $(grep '^  step ' $M/$JOB.log | tail -1)" || echo "$JOB: did not reach step $B | $(tail -2 $M/$JOB.log | cut -c1-200)"
  unset tb; sleep 20
done
echo ALLDONE
