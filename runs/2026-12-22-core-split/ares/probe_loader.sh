#!/bin/bash
# probe_loader.sh — where the verified loader's time goes on ares: RSB-A1 with real data at several
# producer counts, with CPU sampled. Short probes; conf copies are removed afterwards.
cd ~/lean/klawd_max_power/lean4-jax || exit 1
P=~/atlas-claude-probe/2026-12-21-loader; mkdir -p $P; L=$P/probe.log; NV=nvidia-smi
say() { echo "$(date +%T) $*" | tee -a $L; }
gpufree() { for i in $(seq 120); do [ "$($NV --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 300 ] && return 0; sleep 2; done; return 1; }
killgrp() { kill -TERM -- -$1 2>/dev/null; sleep 5; kill -KILL -- -$1 2>/dev/null; }
run() { local name=$1 job=$2 w=$3; shift 3
  local cj=$job-zprobe
  sed -E "s/SHIM_WORKERS=[0-9]+/SHIM_WORKERS=$w/g" scripts/jobs/$job.conf > scripts/jobs/$cj.conf
  gpufree || { say "!! cards busy before $name"; return; }
  $NV --query-gpu=index,utilization.gpu --format=csv,noheader,nounits -lms 1000 > $P/$name.smi & local smi=$!
  vmstat 2 > $P/$name.vmstat & local vm=$!
  env "$@" PJRT_FFI_TIMING=40 LEAN_MLIR_MAX_STEPS=240 LEAN_MLIR_PROBE_WARM=60 ONCE=1 RUNDIR=$P/$name \
    setsid timeout 1500 scripts/supervise.sh $cj > $P/$name.out 2>&1 &
  local pid=$!
  # one per-process CPU sample late in the run: 20 s average
  ( for i in $(seq 200); do grep -aq 'window 4,' $P/$name.out && break; sleep 3; done; top -b -d 20 -n 2 -w 200 | awk '/^top -/{n++} n==2' | head -40 > $P/$name.top ) &
  wait $pid; local rc=$?
  kill $smi $vm 2>/dev/null; killgrp $pid; wait 2>/dev/null
  local idle; idle=$(tail -25 $P/$name.vmstat | awk '$15 ~ /^[0-9]+$/ {s+=$15; n++} END{if(n) printf "%.0f", s/n}')
  local gu; gu=$(tail -240 $P/$name.smi | awk -F', ' '{s+=$2;n++} END{printf "%.0f", s/n}')
  say "$name w=$w rc=$rc | $(grep -a 'PROBE-SPREAD' $P/$name.out | sed 's/^ *//; s/ (starv.*//') | cards ${gu}% | cpu idle ${idle}%"
  say "   $(grep -a -A2 'pjrt_ffi:timing.*window' $P/$name.out | tail -2 | tr -s ' ' | tr '\n' ' ' | cut -c1-190)"
  say "   top: $(awk 'NR>7 && $9+0>20 {printf "%s:%s%% ", $12, $9}' $P/$name.top | cut -c1-230)"
  rm -f scripts/jobs/$cj.conf
}
say "START"
run a1-w8   r50-a1-bf16-4gpu 8
run a1-w4   r50-a1-bf16-4gpu 4
run a1-w12  r50-a1-bf16-4gpu 12
run a1-w16  r50-a1-bf16-4gpu 16
run cnxt-w4 cnx-default-emabf16-4gpu 4
run cnxt-w8 cnx-default-emabf16-4gpu 8
run vitt-w8 vit-default-emabf16-4gpu 8
run vitt-w16 vit-default-emabf16-4gpu 16
say "2612 files: $(ls .lake/build | grep -c _2612)"
say "ALL DONE"
