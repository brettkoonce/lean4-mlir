#!/bin/bash
# probe_pin.sh — the verified confs with the trainer on 4 reserved cores and the loaders on the other 12.
cd ~/lean/klawd_max_power/lean4-jax || exit 1
P=~/atlas-claude-probe/2026-12-22-pin; mkdir -p $P; L=$P/probe.log
say() { echo "$(date +%T) $*" | tee -a $L; }
gpufree() { for i in $(seq 120); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 300 ] && return 0; sleep 2; done; }
t() { local n=$1 job=$2 tc=$3 sc=$4; gpufree
  nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader,nounits -lms 1000 > $P/$n.smi & local smi=$!
  SHIM_CORES=$sc SHIM_PYTHON=$HOME/atlas-claude-probe/shim_cores.sh PJRT_FFI_TIMING=40 LEAN_MLIR_MAX_STEPS=240 LEAN_MLIR_PROBE_WARM=80 ONCE=1 RUNDIR=$P/$n \
    taskset -c $tc timeout 1200 scripts/supervise.sh $job > $P/$n.out 2>&1; local rc=$?
  kill $smi 2>/dev/null
  say "$n rc=$rc | $(grep -a PROBE-SPREAD $P/$n.out | sed 's/^ *//' | cut -c1-110) | cards $(tail -200 $P/$n.smi | awk -F', ' '{s+=$2;n++} END{printf "%.0f", s/n}')%"
}
say START
t a2-res4   r50-a2-bf16-4gpu              0-3,16-19 4-15,20-31
t a3-res4   r50-a3-wxclip4x128-bf16-4gpu  0-3,16-19 4-15,20-31
t cnxt-res4 cnx-default-emabf16-4gpu      0-3,16-19 4-15,20-31
t cnxs-res4 cnxs-default-emabf16-4gpu     0-3,16-19 4-15,20-31
t cnxb-res4 cnxb-default-emabf16-4gpu     0-3,16-19 4-15,20-31
t vits-res4 vits-default-emabf16-4gpu     0-3,16-19 4-15,20-31
t vitb-res4 vitb-default-qkf32-4gpu       0-3,16-19 4-15,20-31
t mnv4-res4 mnv4-full-4gpu                0-3,16-19 4-15,20-31
t vitt-res2 vit-default-emabf16-4gpu      0-1,16-17 2-15,18-31
t a1-res2   r50-a1-bf16-4gpu              0-1,16-17 2-15,18-31
say "2612 files: $(ls .lake/build | grep -c _2612)"
say "ALL DONE"
