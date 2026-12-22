#!/bin/bash
# probe_long.sh — 500 timed steps each: does the core split hold past the loaders start-up buffers?
cd ~/lean/klawd_max_power/lean4-jax || exit 1
P=~/atlas-claude-probe/2026-12-22-long; mkdir -p $P; L=$P/probe.log
say() { echo "$(date +%T) $*" | tee -a $L; }
gpufree() { for i in $(seq 120); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 300 ] && return 0; sleep 2; done; }
t() { local n=$1 job=$2 w=$3 tc=$4 sc=$5; gpufree
  if [ "$w" != "-" ]; then sed -E "s/SHIM_WORKERS=[0-9]+/SHIM_WORKERS=$w/g" scripts/jobs/$job.conf > scripts/jobs/$job-zprobe.conf; job=$job-zprobe; fi
  nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader,nounits -lms 1000 > $P/$n.smi & local smi=$!
  SHIM_CORES=$sc SHIM_PYTHON=$HOME/atlas-claude-probe/shim_cores.sh PJRT_FFI_TIMING=100 LEAN_MLIR_MAX_STEPS=700 LEAN_MLIR_PROBE_WARM=200 LEAN_MLIR_PROBE_DUMP=$P/$n.dump ONCE=1 RUNDIR=$P/$n \
    taskset -c $tc timeout 1800 scripts/supervise.sh $job > $P/$n.out 2>&1; local rc=$?
  kill $smi 2>/dev/null; rm -f scripts/jobs/*-zprobe.conf
  say "$n rc=$rc | $(grep -a PROBE-SPREAD $P/$n.out | sed "s/^ *//; s/ (starv.*//") | cards $(tail -400 $P/$n.smi | awk -F", " "{s+=\$2;n++} END{printf \"%.0f\", s/n}")% | last100 mean $(tail -100 $P/$n.dump | awk "{s+=\$2} END{printf \"%.0f\", s/NR}")"
}
ALL=0-31
say START
t a1-s0   r50-a1-bf16-4gpu - $ALL $ALL
t a1-s4   r50-a1-bf16-4gpu - 0-3,16-19 4-15,20-31
t a1-s2   r50-a1-bf16-4gpu - 0-1,16-17 2-15,18-31
t cnxt-s0 cnx-default-emabf16-4gpu - $ALL $ALL
t cnxt-s4 cnx-default-emabf16-4gpu - 0-3,16-19 4-15,20-31
t cnxb-s4 cnxb-default-emabf16-4gpu - 0-3,16-19 4-15,20-31
t a3-s0   r50-a3-wxclip4x128-bf16-4gpu - $ALL $ALL
t a3-s4   r50-a3-wxclip4x128-bf16-4gpu - 0-3,16-19 4-15,20-31
t vitt-w16-s0 vit-default-emabf16-4gpu 16 $ALL $ALL
say "2612 files: $(ls .lake/build | grep -c _2612)"
say "LONG DONE"
