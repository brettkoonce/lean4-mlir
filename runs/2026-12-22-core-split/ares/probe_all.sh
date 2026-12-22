#!/bin/bash
# probe_all.sh — step-time probes of the ten rerun pairs on ares (4x 4060 Ti). Short runs only:
# verified with real data, verified with synthetic data, JAX to optimizer step 200. Nothing resumes
# or writes a run's checkpoint: verified probes exit before an epoch ends, JAX state goes to $P/jaxck.
cd ~/lean/klawd_max_power/lean4-jax || exit 1
P=~/atlas-claude-probe/2026-12-21; mkdir -p $P/jaxck; L=$P/probe.log; NV=nvidia-smi
say() { echo "$(date +%T) $*" | tee -a $L; }
gpufree() { for i in $(seq 120); do [ "$($NV --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 300 ] && return 0; sleep 2; done; return 1; }
killgrp() { kill -TERM -- -$1 2>/dev/null; sleep 5; kill -KILL -- -$1 2>/dev/null; }
util() { awk -F', ' -v t0=$2 'NR>t0 && $2>=0 {u[$1]+=$2; p[$1]+=$4; c[$1]++; if($3>m[$1])m[$1]=$3} END{for(i=0;i<4;i++) if(c[i]) printf "gpu%d %.0f%% %.0fW %dMiB; ", i, u[i]/c[i], p[i]/c[i], m[i]; print ""}' $1; }
# v <name> <job> <steps> [KEY=VAL ...]
v() { local name=$1 job=$2 steps=$3; shift 3
  gpufree || { say "!! cards busy before $name — skipped"; return; }
  $NV --query-gpu=index,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -lms 1000 > $P/$name.smi & local smi=$!
  env "$@" PJRT_FFI_TIMING=40 LEAN_MLIR_MAX_STEPS=$steps LEAN_MLIR_PROBE_WARM=40 ONCE=1 RUNDIR=$P/$name \
    setsid timeout 2400 scripts/supervise.sh $job > $P/$name.out 2>&1 &
  local pid=$!; wait $pid; local rc=$?
  kill $smi 2>/dev/null; killgrp $pid
  # utilisation over the last 60 s of samples (4 cards a second)
  local n; n=$(wc -l < $P/$name.smi); local t0=$(( n > 240 ? n - 240 : 0 ))
  say "$name rc=$rc | $(grep -a 'PROBE-SPREAD' $P/$name.out | sed 's/^ *//' | cut -c1-140)"
  say "   $(grep -a 'pjrt_ffi:timing.*window' $P/$name.out | tail -1 | sed 's/.*window/window/' | cut -c1-80) | $(grep -a -A2 'pjrt_ffi:timing.*window' $P/$name.out | tail -2 | tr -s ' ' | tr '\n' ' ' | cut -c1-200)"
  say "   $(util $P/$name.smi $t0)"
}
# j <name> <job> <until step> — the JAX conf as it launches, state to $P/jaxck, killed at <until>
j() { local name=$1 job=$2 until=$3
  gpufree || { say "!! cards busy before $name — skipped"; return; }
  $NV --query-gpu=index,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -lms 1000 > $P/$name.smi & local smi=$!
  BENCH_CKPT_DIR=$P/jaxck/$name ONCE=1 RUNDIR=$P/$name setsid timeout 2400 scripts/supervise.sh $job > $P/$name.out 2>&1 &
  local pid=$!
  for i in $(seq 780); do grep -aq "step $until/" $P/$name.out && break; kill -0 $pid 2>/dev/null || break; sleep 3; done
  local st=reached; grep -aq "step $until/" $P/$name.out || st=short
  kill $smi 2>/dev/null; killgrp $pid; wait $pid 2>/dev/null
  local n; n=$(wc -l < $P/$name.smi); local t0=$(( n > 240 ? n - 240 : 0 ))
  say "$name $st | $(grep -a ' step ' $P/$name.out | tail -3 | sed 's/.*step \([0-9]*\)\/.*(\([0-9.]*\) *ms.*/\1:\2/' | tr '\n' ' ') | $(grep -a -m1 -E 'RESOURCE_EXHAUSTED|out of memory|Traceback|⛔' $P/$name.out | cut -c1-120)"
  say "   $(util $P/$name.smi $t0)"
  rm -rf $P/jaxck/$name
}
before=$(ls .lake/build | grep -E '_2612' | sort | md5sum)
say "START $(git log --oneline -1 | cut -c1-9) load $(cut -d' ' -f1-3 /proc/loadavg)"
pair() { v $1-v $2 240; v $1-vsynth $2 240 LEAN_MLIR_BENCH_SYNTH=1; j $1-j $3 ${4:-200}; }
pair cnxs  cnxs-default-emabf16-4gpu      cnxs-default-jax-4gpu
pair cnxb  cnxb-default-emabf16-4gpu      cnxb-default-jax-4gpu
pair a1    r50-a1-bf16-4gpu               r50-a1-jax-4gpu
pair vitb  vitb-default-qkf32-4gpu        vitb-accumqkf32-jax-4gpu
pair a2    r50-a2-bf16-4gpu               r50-a2accum-jax-4gpu
pair cnxt  cnx-default-emabf16-4gpu       cnx-default-jax-4gpu
pair vits  vits-default-emabf16-4gpu      vits-accum-jax-4gpu
pair vitt  vit-default-emabf16-4gpu       vit-default-jax-4gpu
pair mnv4  mnv4-full-4gpu                 mnv4-full-jax-4gpu
pair a3    r50-a3-wxclip4x128-bf16-4gpu   r50-a3-jax-4gpu
after=$(ls .lake/build | grep -E '_2612' | sort | md5sum)
[ "$before" = "$after" ] && say "no 2612 checkpoint appeared in .lake/build" || say "!! .lake/build 2612 files changed: $(ls .lake/build | grep _2612 | tr '\n' ' ')"
say "ALL DONE"
