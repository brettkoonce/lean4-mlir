#!/bin/bash
# The ViT-B DeiT pair on ares (user's word 2026-11-11, "let's do it"): JAX half (~180 h), then the verified
# half (~187 h). The verified precheck is dry-run first so a refusal stops the queue instead of falling through.
# Resume after a pause: rerun this script — the JAX half resumes from its newest .state.npz (and skips if it
# already finished), the verified half from its .bin.epoch.
#   systemd-run --user --unit=vitb-pair runs/2026-11-11-vitb-jax-300ep/queue.sh
R=/home/skoonce/lean/klawd_max_power/lean4-jax-mlir; cd $R || exit 1
J=$R/runs/2026-11-11-vitb-jax-300ep; V=$R/runs/2026-11-11-vitb-verified-300ep
log () { echo "$(date -u '+%F %T') $*" >> $J/queue.log; }
if [ -f /home/skoonce/vit_b_jax_2611/vit_b_imagenet_accum.state.npz ]; then
  log "JAX half already complete — skipping to verified"
else
  log "JAX start"
  ( while sleep 600; do $J/prune.sh; done ) & PR=$!
  $J/launch.sh >> $J/launch.log 2>&1; rc=$?; kill $PR 2>/dev/null; $J/prune.sh
  log "JAX exit $rc"; [ $rc -eq 0 ] || exit $rc
fi
if ! DRY_RUN=1 RUNDIR=$V scripts/supervise.sh vitb-default-emabf16-4gpu >> $V/launch.log 2>&1; then
  log "verified precheck refused — nothing started (see $V/launch.log)"; exit 1
fi
log "verified start"; $V/launch.sh >> $V/launch.log 2>&1; log "verified exit $?"
