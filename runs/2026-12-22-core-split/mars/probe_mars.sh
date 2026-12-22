#!/bin/bash
# probe_mars.sh — step-time probes on mars (4x RTX 3060, 12 cores / 24 threads), using CORE_SPLIT.
export PATH=$HOME/.elan/bin:$PATH
cd ~/atlas-claude/lean4-mlir || exit 1
P=~/atlas-claude/probe-2026-12-22; mkdir -p $P/jaxck; L=$P/probe.log
say() { echo "$(date +%T) $*" | tee -a $L; }
gpufree() { for i in $(seq 120); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 300 ] && return 0; sleep 2; done; }
killgrp() { kill -TERM -- -$1 2>/dev/null; sleep 5; kill -KILL -- -$1 2>/dev/null; }
cards() { tail -200 $1 | awk -F', ' '{s+=$2;n++; if($3>m)m=$3} END{printf "%.0f%% max %d MiB", s/n, m}'; }
v() { local n=$1 job=$2 split=$3; shift 3; gpufree
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits -lms 1000 > $P/$n.smi & local smi=$!
  env "$@" CORE_SPLIT=$split PJRT_FFI_TIMING=40 LEAN_MLIR_MAX_STEPS=240 LEAN_MLIR_PROBE_WARM=80 ONCE=1 RUNDIR=$P/$n \
    setsid timeout 1500 scripts/supervise.sh $job > $P/$n.out 2>&1 &
  local pid=$!; wait $pid; local rc=$?; kill $smi 2>/dev/null; killgrp $pid
  say "$n split=$split rc=$rc | $(grep -a PROBE-SPREAD $P/$n.out | sed 's/^ *//; s/ (starv.*//') | cards $(cards $P/$n.smi) | $(grep -a -m1 -E 'core split|RESOURCE_EXHAUSTED|out of memory|⛔' $P/$n.out | cut -c1-110)"
}
j() { local n=$1 job=$2 until=$3; gpufree
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits -lms 1000 > $P/$n.smi & local smi=$!
  BENCH_CKPT_DIR=$P/jaxck/$n ONCE=1 RUNDIR=$P/$n setsid timeout 2400 scripts/supervise.sh $job > $P/$n.out 2>&1 &
  local pid=$!
  for i in $(seq 780); do grep -aq "step $until/" $P/$n.out && break; kill -0 $pid 2>/dev/null || break; sleep 3; done
  kill $smi 2>/dev/null; killgrp $pid; wait $pid 2>/dev/null
  say "$n | $(grep -a '  step ' $P/$n.out | tail -2 | sed 's/.*step \([0-9]*\)\/.*(\([0-9.]*\) *ms.*/\1:\2/' | tr '\n' ' ') | cards $(cards $P/$n.smi) | $(grep -a -m1 -E 'RESOURCE_EXHAUSTED|out of memory|Traceback|⛔' $P/$n.out | cut -c1-110)"
  rm -rf $P/jaxck/$n
}
before=$(ls .lake/build ~ | grep -E '_2612' | sort | md5sum)
say "START $(git log --oneline -1 | cut -c1-9)"
A3=r50-a3-wxclip4x128-bf16-4gpu
v a3-base  $A3 0
v a3-synth $A3 0 LEAN_MLIR_BENCH_SYNTH=1
v a3-s2    $A3 2
v a3-s3    $A3 3
v a3-s4    $A3 4
j a3-jax   r50-a3-jax-4gpu 200
v cnxt-base cnx-default-emabf16-4gpu 0
v cnxt-s2   cnx-default-emabf16-4gpu 2
v cnxt-s3   cnx-default-emabf16-4gpu 3
v vitt-base vit-default-emabf16-4gpu 0
v vitt-s1   vit-default-emabf16-4gpu 1
v vitt-s2   vit-default-emabf16-4gpu 2
v a2-base   r50-a2-bf16-4gpu 0
v a2-s2     r50-a2-bf16-4gpu 2
v a2-s3     r50-a2-bf16-4gpu 3
after=$(ls .lake/build ~ | grep -E '_2612' | sort | md5sum)
[ "$before" = "$after" ] && say "no 2612 checkpoint or directory appeared" || say "!! 2612 files changed: $(ls -d .lake/build/*_2612* ~/*_2612 2>/dev/null | tr '\n' ' ')"
say "ALL DONE"
