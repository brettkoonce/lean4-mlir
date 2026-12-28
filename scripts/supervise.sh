#!/usr/bin/env bash
# supervise.sh — ONE supervisor engine for long training runs on this box.
#
# Replaces the copy-paste family in jax/scripts/supervise_*.sh (10+ near-identical
# scripts differing only in device list, checkpoint path, epoch count and rest schedule).
# A job is a small config file in scripts/jobs/<name>.conf; this file is the engine and
# should not need editing to add a job.
#
#     scripts/supervise.sh <job>            # scripts/jobs/<job>.conf
#     DRY_RUN=1 scripts/supervise.sh <job>  # print the plan and exit, run nothing
#     ONCE=1 scripts/supervise.sh <job>     # one foreground run with the job's env, no restarts
#     RUNDIR=<dir> scripts/supervise.sh <job>   # logs there (default: runs/<date>-<job>, reused on resume)
#     START_AT=00:00 STOP_AT=08:00 setsid nohup scripts/supervise.sh <job> >/dev/null 2>&1 &
#                                           # one overnight CHUNK: wait until START_AT, train, and be
#                                           # off the GPUs by STOP_AT; the next chunk resumes from the
#                                           # checkpoint (see OVERNIGHT CHUNKS below)
#
# `lake run <job>` (and `lake run <job> plan|once`) is the same thing from the lakefile, and
# `lake run imagenet` walks the whole tier — see the ImageNet section of lakefile.lean.
#
# WHY A SUPERVISOR AT ALL, on this box specifically:
#   * PCIe AER. ares logged BadTLP-under-load on two of its six cards; one 80-epoch ViT run
#     took 5 hits, and a run without a watchdog dies on the first one, hours in, silently.
#     Those two cards were pulled 2026-09-08 (the box is 4x 4060 Ti, DEVS=0,1,2,3 everywhere);
#     the watchdog stays as insurance.
#   * Heat. The box runs hot without fans, so long runs need a duty cycle.
#   * Neither is a correctness problem, so neither belongs in the trainer.
#
# WHAT A JOB CONFIG MUST SET (see scripts/jobs/*.conf for worked examples):
#   CMD          — the command line to run, as a bash array
#   DEVS         — CUDA_VISIBLE_DEVICES value
#   EPOCHS       — total epochs; the run is COMPLETE when last_epoch >= EPOCHS
#   epoch_now()  — echo the last COMPLETED epoch (0 if none). This is the one piece
#                  that genuinely differs between paths, so it is a function:
#                    verified path -> cat the trainer's <ckpt>.epoch file
#                    jax path      -> newest <base>_e<N>.state.npz
#   RECIPE       — the recipe this job trains, and it must EQUAL the second dash-field
#                  of the job's own filename (see THE NAME IS A CLAIM below). Required
#                  for the ImageNet runners, i.e. any job whose name ends `-<n>gpu`.
# OPTIONAL:
#   ENV_EXTRA    — array of KEY=VAL passed to the run
#   REST_EPOCHS  — space-separated epochs to rest after (default: none). A rest kills the run right
#                  after that epoch's checkpoint and resumes it, so it is also a FEED REFRESH: a
#                  data stream that has slowed with age starts fresh (enet-default-4gpu.conf,
#                  2026-09-14). scripts/lib/jax_job.sh sets one every 25 epochs for the JAX jobs.
#   REST_SECS    — pause before the resume (default 1800, a cooldown; 15 for a feed refresh)
#   TEMP_MAX     — °C; rest when any watched GPU exceeds this (default 0 = disabled)
#   TEMP_RESUME  — °C to cool back to before resuming (default TEMP_MAX-12)
#   STALL_SECS   — kill+restart if the log is silent this long (default 1800, 0 = off)
#   MAX_ATTEMPTS — default 60
#   PRECHECK     — a function; non-zero exit aborts before the first launch
#   POLL_SECS    — watch-loop interval (default 10)
#   CORE_SPLIT   — physical cores reserved for the verified trainer (default 0 = off). The trainer
#                  runs on the first n cores of this process's affinity mask and the shim
#                  producers on the rest (scripts/lib/core_split.py, scripts/lib/shim_cores.sh).
#                  Which CPUs a process may use, nothing else: the loaders' bytes and the step
#                  are unchanged. Measured per net on ares, runs/2026-12-22-core-split/.
#   EPOCH_SECS   — seconds one epoch takes, eval included; the STOP_AT planner's estimate until
#                  it has timed an epoch of its own (default 0 = unknown)
#   ETA          — free text: the wall-clock on file for this job and the box it was measured
#                  on. Printed in the plan, never computed — v1 reports what the conf's own
#                  header measured, so `lake run imagenet` can say what it is about to cost.
#
# OVERNIGHT CHUNKS (START_AT / STOP_AT, from the environment or the conf). Both take anything
# `date -d` reads ("00:00", "23:30", "2026-09-26 00:00"); a bare time of day means its NEXT
# occurrence. START_AT sleeps before the first launch. STOP_AT is when the GPUs must be free:
#   * soft stop — at each completed epoch, if the next one (the longest epoch timed so far, or
#     EPOCH_SECS before one has been, plus 5%) would end past STOP_AT, the run is stopped there, on
#     the boundary, so the chunk loses nothing;
#   * hard stop — at STOP_AT itself, whatever is running is killed (the partial epoch is lost);
#   * neither a new attempt nor a cooldown wait is started past it.
# A chunk that stops early exits 0 with "⏸ CHUNK DONE"; the next launch resumes from epoch_now,
# and the trainer's schedule is fixed by its own epoch count, so N chunks train the same run
# as one continuous launch.
set -u
cd "$(dirname "$0")/.." || exit 1

JOB="${1:-}"
[ -n "$JOB" ] || { echo "usage: $0 <job>   (configs in scripts/jobs/)"; exit 2; }
CONF="scripts/jobs/${JOB}.conf"
[ -f "$CONF" ] || { echo "no such job config: $CONF"; ls scripts/jobs/ 2>/dev/null; exit 2; }

# ── defaults, then the job overrides them ──────────────────────────────────────
REST_EPOCHS=""; REST_SECS=1800; TEMP_MAX=0; TEMP_RESUME=""; STALL_SECS=1800
MAX_ATTEMPTS=60; ENV_EXTRA=(); PRECHECK=""; RECIPE=""; POLL_SECS=10
# the environment wins over the conf for the chunk window, so one conf serves every night
ENV_START_AT="${START_AT:-}"; ENV_STOP_AT="${STOP_AT:-}"; ENV_EPOCH_SECS="${EPOCH_SECS:-}"
EPOCH_SECS=0
# shellcheck disable=SC1090
. "$CONF"
: "${TEMP_RESUME:=$(( TEMP_MAX > 12 ? TEMP_MAX - 12 : TEMP_MAX ))}"
START_AT="${ENV_START_AT:-${START_AT:-}}"; STOP_AT="${ENV_STOP_AT:-${STOP_AT:-}}"
EPOCH_SECS="${ENV_EPOCH_SECS:-$EPOCH_SECS}"

# `date -d` of a bare time of day is TODAY's; a time already past means tomorrow's.
# $2 = the epoch second it must fall after (default now).
next_epoch_s() {
  local t after="${2:-$(date +%s)}"
  t="$(date -d "$1" +%s 2>/dev/null)" || { echo "⛔ cannot read time '$1'" >&2; return 1; }
  while [ "$t" -le "$after" ]; do t=$(( t + 86400 )); done
  echo "$t"
}
START_S=""; STOP_S=""
if [ -n "$START_AT" ]; then START_S="$(next_epoch_s "$START_AT")" || exit 2; fi
if [ -n "$STOP_AT" ]; then STOP_S="$(next_epoch_s "$STOP_AT" "${START_S:-$(date +%s)}")" || exit 2; fi

# ── THE NAME IS A CLAIM, SO CHECK IT ──────────────────────────────────────────
# A job is `<net>-<recipe>[-<axis>...]-<n>gpu`, and `<recipe>` is not decorative.
#
# ⛔ WHY THIS EXISTS. `-imagenet-` used to stand where the recipe belongs, meaning "this
# net's default", and the default differed per net — so `r34-imagenet-4gpu` (2018-style,
# 30 ep) and `r50-imagenet-4gpu` (RSB-A3 without wx/clip) were the same shape of name for
# two unrelated recipes and nothing anywhere said so. That is the same failure the book's
# own reproduction command hit from the other side, where a 2018 run streamed RSB-A2's
# RandAugment for want of one variable (2859cd7).
#
# ⭐ A convention nothing enforces is precisely how the job namespace drifted from the
# recipe namespace in the first place, so this is a refusal and not a comment.
#
# ⚠ Scoped to the ImageNet runners by the `-<n>gpu` suffix. `selftest` is not one, and a
# net whose name contains a dash would break the field split — none does.
case "$JOB" in
  *-[0-9]gpu|*-[0-9][0-9]gpu)
    job_recipe="${JOB#*-}"; job_recipe="${job_recipe%%-*}"
    if [ -z "$RECIPE" ]; then
      echo "⛔ $CONF sets no RECIPE."
      echo "   A job named <net>-<recipe>[-<axis>...]-<n>gpu must declare the recipe it"
      echo "   trains, so the name can be checked against it. This one's name claims"
      echo "   \`$job_recipe\`; add \`RECIPE=$job_recipe\` if that is right."
      exit 1
    fi
    if [ "$job_recipe" != "$RECIPE" ]; then
      echo "⛔ $CONF says RECIPE=$RECIPE but its filename claims \`$job_recipe\`."
      echo "   The name is what a reader picks a job by, so the two cannot disagree:"
      echo "   rename the file to <net>-$RECIPE-[...]-<n>gpu, or fix RECIPE."
      exit 1
    fi
    # If the driver takes a recipe selector, it must select the recipe the name claims.
    # ⚠ Only R50's driver reads LEAN_MLIR_RECIPE today; for every other net this is
    # vacuous, and deliberately so — the slot is checked the day a second recipe lands.
    env_recipe="$(printf '%s
' "${ENV_EXTRA[@]}" | sed -n 's/^LEAN_MLIR_RECIPE=//p')"
    if [ -n "$env_recipe" ] && [ "$env_recipe" != "$RECIPE" ]; then
      echo "⛔ $CONF sets LEAN_MLIR_RECIPE=$env_recipe under RECIPE=$RECIPE."
      echo "   The driver would stream \`$env_recipe\`'s augmentation under a job named"
      echo "   for \`$RECIPE\`, which is not recoverable from a loss curve."
      exit 1
    fi
    ;;
esac

# Logs live in-repo by default: the newest runs/*-<job>/ whose master log records a launch (so a
# resume keeps one directory), else runs/<today>-<job>. ⛔ Never /tmp for a real run — R34's
# phase-2 master log was lost to a power cut there, and `lake run <job>` passes no RUNDIR.
# A DRY_RUN writes to /tmp: a plan must not leave a run directory behind.
if [ -z "${RUNDIR:-}" ]; then
  if [ "${DRY_RUN:-0}" != "0" ]; then
    RUNDIR="/tmp/supervise_dry_${JOB}"
  else
    RUNDIR="$(grep -l "launched PID=" runs/*-"$JOB"/master.log 2>/dev/null | sort | tail -1)"
    RUNDIR="${RUNDIR%/master.log}"
    RUNDIR="${RUNDIR:-runs/$(date +%F)-$JOB}"
  fi
fi
mkdir -p "$RUNDIR"
RUNLOG="$RUNDIR/attempt.log"      # current attempt only (stall + done detection)
MASTER="$RUNDIR/master.log"       # supervisor's own narration, survives attempts
FULLLOG="$RUNDIR/full.log"        # every attempt concatenated

say() { echo "[sup] $(date '+%F %T') $*" | tee -a "$MASTER"; }

# Kill the run as a process TREE, by its own process group.
#
# ⚠ This replaced `pkill -9 -f "${CMD[0]}"`, which was actively dangerous: CMD[0] is
# whatever the job config says, so a job whose command starts with a common interpreter
# (`bash -c ...`, `python ...`) made this a pattern-kill of EVERY such process on the box.
# It killed the operator's tmux the first time the self-test ran. The JAX originals were
# safe only by accident — each hardcoded one unique `.py` filename. A generic engine must
# never pattern-match on process names.
kill_run() {
  local sig="${2:--9}"
  if [ -n "${PGID:-}" ] && [ "$PGID" != "$$" ] && [ "$PGID" != "$(ps -o pgid= -p $$ | tr -d ' ')" ]; then
    kill "$sig" -- "-$PGID" 2>/dev/null
  fi
  [ -n "${1:-}" ] && kill "$sig" "$1" 2>/dev/null
  return 0
}


# Hottest of the watched GPUs. Empty if nvidia-smi is unavailable, which disables
# thermal resting rather than pretending the box is cold.
hottest() {
  nvidia-smi -i "$DEVS" --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null \
    | sort -rn | head -1
}

# Kernel-log AER scan since the attempt started. `no action required` lines are the
# benign corrected-error chatter and must not trigger a restart.
aer_since() {
  journalctl -k --since "$1" 2>/dev/null \
    | grep -iE "BadTLP|AER:|Uncorrected|Fatal" | grep -qivE "no action required"
}

if [ -n "$PRECHECK" ]; then
  if ! $PRECHECK; then say "⛔ PRECHECK failed — refusing to start"; exit 1; fi
fi

# CORE_SPLIT: the trainer on its own cores, the shim producers on the others. Without it the
# producers' tf.data threads share cores with the trainer's upload and launch threads, and the step
# itself runs slower while the box is half idle (RSB-A1 on ares: 446 ms a step shared, 388 split,
# 388 on synthetic data). After PRECHECK, which may add to ENV_EXTRA; the last SHIM_PYTHON wins.
RUN_PREFIX=()
if [ "${CORE_SPLIT:-0}" != "0" ]; then
  if ! read -r TRAINER_CORES SHIM_CORES < <(python3 scripts/lib/core_split.py "$CORE_SPLIT"); then
    say "⛔ CORE_SPLIT=$CORE_SPLIT: scripts/lib/core_split.py could not split this box's cores"; exit 1
  fi
  command -v taskset > /dev/null || { say "⛔ CORE_SPLIT needs taskset (util-linux)"; exit 1; }
  SHIM_PY_REAL="$(printf '%s\n' "${ENV_EXTRA[@]}" | sed -n 's/^SHIM_PYTHON=//p' | tail -1)"
  SHIM_PY_REAL="${SHIM_PY_REAL:-${SHIM_PYTHON:-.venv/bin/python3}}"
  [ -x "$SHIM_PY_REAL" ] || { say "⛔ CORE_SPLIT: the shim interpreter $SHIM_PY_REAL is not executable"; exit 1; }
  ENV_EXTRA+=(SHIM_PYTHON=scripts/lib/shim_cores.sh "SHIM_PYTHON_REAL=$SHIM_PY_REAL" "SHIM_CORES=$SHIM_CORES")
  RUN_PREFIX=(taskset -c "$TRAINER_CORES")
  say "core split: trainer on $TRAINER_CORES, shim producers on $SHIM_CORES (CORE_SPLIT=$CORE_SPLIT)"
fi

say "START job=$JOB devs=$DEVS epochs=$EPOCHS rest_after=[${REST_EPOCHS:-none}] \
temp_max=${TEMP_MAX:-off} stall=${STALL_SECS}s logs=$RUNDIR"
say "cmd: ${CMD[*]}"
say "eta: ${ETA:-not on file}"
[ -n "$START_S" ] && say "chunk start: $(date -d "@$START_S" '+%F %T')"
[ -n "$STOP_S" ] && say "chunk stop:  $(date -d "@$STOP_S" '+%F %T') (epoch estimate ${EPOCH_SECS}s until one is timed)"
if [ "${DRY_RUN:-0}" != "0" ]; then say "DRY_RUN — nothing launched"; exit 0; fi

if [ -n "$START_S" ] && [ "$(date +%s)" -lt "$START_S" ]; then
  say "💤 waiting for chunk start $(date -d "@$START_S" '+%F %T')"
  while [ "$(date +%s)" -lt "$START_S" ]; do
    left=$(( START_S - $(date +%s) )); sleep $(( left < 30 ? (left > 0 ? left : 1) : 30 ))
  done
  # the box may have picked up work since the plan was made; the checks run again at launch
  if [ -n "$PRECHECK" ] && ! $PRECHECK; then say "⛔ PRECHECK failed at chunk start — not launching"; exit 1; fi
fi

# ONCE: the job's env and command, once, in the foreground — the incantation the book used to
# print, minus the typing. No attempts loop, no AER/thermal/stall policy, no log tee; Ctrl-C ends
# it, and the trainer still writes its checkpoint each epoch. For probes and single epochs.
if [ "${ONCE:-0}" != "0" ]; then
  say "ONCE — one foreground run, no restart policy"
  exec env CUDA_VISIBLE_DEVICES="$DEVS" "${ENV_EXTRA[@]}" "${RUN_PREFIX[@]}" "${CMD[@]}"
fi

# Take the run down with us. `setsid` gives the run its own SESSION, which is what makes
# the process-group kill precise — but it also means the run does NOT die when this script
# does. Measured: kill the supervisor and the trainer keeps going, still holding ~12 GB on
# all four GPUs, where it would then fight the next attempt for memory. So Ctrl-C, SIGTERM
# and any exit path must explicitly take the group with them.
cleanup() {
  if [ -n "${PID:-}" ] && kill -0 "$PID" 2>/dev/null; then
    say "supervisor exiting — taking the run down (PID=$PID PGID=${PGID:-?})"
    kill_run "$PID"
  fi
}
trap cleanup EXIT
# Disarm EXIT first, or `exit` here re-enters `cleanup` and logs the takedown twice.
trap 'trap - EXIT; cleanup; exit 130' INT TERM

# Seconds the next epoch is budgeted: the longest timed so far (eval epochs are the long ones), else
# EPOCH_SECS; +5%. 0 = unknown, and then only the hard stop applies.
EPOCH_MAX=0
epoch_budget() {
  local e="$EPOCH_MAX"; [ "$e" -gt 0 ] || e="$EPOCH_SECS"
  echo $(( e + e / 20 ))
}
# true when there is no time left for another epoch before STOP_AT
past_stop() {
  [ -n "$STOP_S" ] || return 1
  local now b; now="$(date +%s)"; b="$(epoch_budget)"
  [ "$now" -ge "$STOP_S" ] || [ $(( now + b )) -gt "$STOP_S" ]
}
chunk_done() {
  say "⏸ CHUNK DONE — epoch $(epoch_now)/$EPOCHS at $(date '+%F %T') (stop $(date -d "@$STOP_S" '+%T')); GPUs free"
  exit 0
}

next_rest() {  # first rest epoch strictly ahead of $1; 999 = none left
  for e in $REST_EPOCHS; do [ "$1" -lt "$e" ] && { echo "$e"; return; }; done
  echo 999
}

attempt=0
while [ "$attempt" -lt "$MAX_ATTEMPTS" ]; do
  attempt=$((attempt+1))
  EP="$(epoch_now)"; EP="${EP:-0}"

  if [ "$EP" -ge "$EPOCHS" ]; then
    say "✅ COMPLETE — $EP/$EPOCHS epochs"; exit 0
  fi

  if past_stop; then chunk_done; fi

  REST_AT="$(next_rest "$EP")"
  say "attempt $attempt: resuming at epoch $EP/$EPOCHS (next rest: $REST_AT)"

  : > "$RUNLOG"
  echo "===== $(date '+%F %T') attempt $attempt (from epoch $EP) =====" >> "$FULLLOG"
  START="$(date '+%Y-%m-%d %H:%M:%S')"

  # `setsid` puts the run in its OWN process group so it can be killed as a tree —
  # trainer, the tee subshell, and grandchildren like the tfds shim's python — without
  # pattern-matching on the command name. See `kill_run`.
  setsid env CUDA_VISIBLE_DEVICES="$DEVS" "${ENV_EXTRA[@]}" \
      "${RUN_PREFIX[@]}" "${CMD[@]}" > >(tee -a "$FULLLOG" > "$RUNLOG") 2>&1 &
  PID=$!
  PGID="$(ps -o pgid= -p "$PID" 2>/dev/null | tr -d ' ')"
  say "  launched PID=$PID PGID=${PGID:-?}"

  result="unknown"
  LAST_EP="$EP"; LAST_EP_S="$(date +%s)"; FIRST_EP=1
  while kill -0 "$PID" 2>/dev/null; do
    if aer_since "$START"; then
      say "  !!! PCIe AER — killing PID=$PID"; kill_run "$PID"; sleep 2
      result="aer"; break
    fi
    NOW="$(epoch_now)"; NOW="${NOW:-0}"
    if [ "$NOW" -ge "$EPOCHS" ]; then result="done"; kill_run "$PID"; break; fi
    if [ -n "$STOP_S" ]; then
      if [ "$NOW" -gt "$LAST_EP" ]; then
        # an epoch just landed. The attempt's first one carries compile + warm-up, so it only
        # counts when nothing better is known.
        # a poll can span several short epochs; charge each its share
        T_EP=$(( ( $(date +%s) - LAST_EP_S ) / ( NOW - LAST_EP ) ))
        if [ "$FIRST_EP" = 0 ] || [ "$EPOCH_MAX" -eq 0 ]; then
          [ "$T_EP" -gt "$EPOCH_MAX" ] && EPOCH_MAX="$T_EP"
        fi
        FIRST_EP=0; LAST_EP="$NOW"; LAST_EP_S="$(date +%s)"
        say "  epoch $NOW done in ${T_EP}s (budget for the next: $(epoch_budget)s)"
        if past_stop; then
          say "  ⏸ epoch $((NOW+1)) would end past $(date -d "@$STOP_S" '+%T') — stopping on the boundary"
          kill_run "$PID"; sleep 2; result="deadline"; break
        fi
      fi
      if [ "$(date +%s)" -ge "$STOP_S" ]; then
        say "  ⏸ HARD STOP at $(date -d "@$STOP_S" '+%T') — killing mid-epoch $((NOW+1)) (partial epoch lost)"
        kill_run "$PID"; sleep 2; result="deadline"; break
      fi
    fi
    if [ "$REST_AT" -ne 999 ] && [ "$NOW" -ge "$REST_AT" ]; then
      say "  💤 epoch $NOW reached — planned cooldown ${REST_SECS}s"
      kill_run "$PID"; sleep 2; result="rest"; break
    fi
    if [ "$TEMP_MAX" -gt 0 ]; then
      T="$(hottest)"
      if [ -n "$T" ] && [ "$T" -ge "$TEMP_MAX" ]; then
        say "  🌡 ${T}°C ≥ ${TEMP_MAX}°C — thermal cooldown"
        kill_run "$PID"; sleep 2; result="hot"; break
      fi
    fi
    # Stall guard: a hung process stays alive forever, so MAX_ATTEMPTS never fires
    # and the run silently stops progressing. The JAX supervisors have no such check.
    if [ "$STALL_SECS" -gt 0 ] && [ -s "$RUNLOG" ]; then
      AGE=$(( $(date +%s) - $(stat -c %Y "$RUNLOG") ))
      if [ "$AGE" -ge "$STALL_SECS" ]; then
        say "  ⏳ no output for ${AGE}s — assuming hung, killing PID=$PID"
        kill_run "$PID"; sleep 2; result="stall"; break
      fi
    fi
    sleep "$POLL_SECS"
  done
  wait "$PID" 2>/dev/null
  [ "$result" = "unknown" ] && result="exited"

  tail -1 "$RUNLOG" 2>/dev/null | sed 's/^/[sup]   last line: /' | tee -a "$MASTER" >/dev/null
  kill_run "$PID"   # ensure nothing survives into the next attempt

  EP2="$(epoch_now)"; EP2="${EP2:-0}"
  if [ "$EP2" -ge "$EPOCHS" ]; then say "✅ COMPLETE — $EP2/$EPOCHS epochs"; exit 0; fi

  if [ "$result" = "deadline" ]; then chunk_done; fi

  case "$result" in
    rest) sleep "$REST_SECS"; say "  cooldown over" ;;
    hot)
      say "  waiting for ≤${TEMP_RESUME}°C…"
      for _ in $(seq 1 240); do
        T="$(hottest)"; [ -z "$T" ] && break
        [ "$T" -le "$TEMP_RESUME" ] && break
        [ -n "$STOP_S" ] && [ "$(date +%s)" -ge "$STOP_S" ] && break
        sleep 15
      done
      say "  cooled to $(hottest)°C" ;;
    *) say "  ended ($result) at epoch $EP2; 15s then retry"; sleep 15 ;;
  esac
done

say "⛔ hit MAX_ATTEMPTS=$MAX_ATTEMPTS at epoch $(epoch_now) — giving up"
exit 1
