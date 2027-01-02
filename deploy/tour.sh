#!/usr/bin/env bash
# deploy/tour.sh — the book's three small tiers on whatever card this box has, timed, with the
# cost if you give the box's price:
#
#     deploy/tour.sh                       # mnist, cifar, imagenette, in that order
#     deploy/tour.sh mnist cifar           # only these tiers
#     PRICE=0.45 deploy/tour.sh            # dollars an hour for the box; the summary adds the cost
#
# It fetches MNIST, CIFAR-10 and Imagenette if they are not here (`lake run download`), runs
# `lake run <tier>` for each tier, and writes one summary: the card, each tier's wall clock, every
# net's last-epoch accuracy, the total and the cost. Transcripts and the summary go under
# runs/<date>-tour-<host>/ ($TOUR_DIR to name it).
#
# It is the README's tour and nothing more, so it runs anywhere those commands do. In the rented-box
# image (deploy/vast/Dockerfile) the tree, the venv and the trainers are already built and this is
# the one command to type. The tiers use one card: $LEAN_DEMO_GPU picks it, default 0.
#
# A tier that fails does not stop the next; the summary names it and the script exits 1.
set -u -o pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
# elan's two usual homes, only when no lake is on PATH already: the caller's own lake wins
for d in "$HOME/.elan/bin" /opt/elan/bin; do
  command -v lake >/dev/null || { [ -x "$d/lake" ] && PATH=$d:$PATH; }
done
export PATH
command -v lake >/dev/null || { echo "⛔ no lake on PATH: install elan first (README, The tour)"; exit 1; }

tiers=("$@"); [ ${#tiers[@]} -eq 0 ] && tiers=(mnist cifar imagenette)
for t in "${tiers[@]}"; do
  case "$t" in mnist|cifar|imagenette) ;; *) echo "⛔ unknown tier '$t' (mnist, cifar, imagenette)"; exit 1 ;; esac
done

out=${TOUR_DIR:-runs/$(date +%F)-tour-$(hostname -s)}
mkdir -p "$out"
sum=$out/summary.txt

card() {
  local g=${LEAN_DEMO_GPU:-0}
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi -i "$g" --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null
  elif command -v rocm-smi >/dev/null; then
    rocm-smi -d "$g" --showproductname 2>/dev/null | sed -n 's/.*Card [Ss]eries:[[:space:]]*//p' | head -1
  elif command -v amd-smi >/dev/null; then          # ROCm from wheels has amd-smi and no rocm-smi
    amd-smi static -g "$g" --asic 2>/dev/null | sed -n 's/.*MARKET_NAME:[[:space:]]*//p' | head -1
  elif [ "$(uname -s)" = Darwin ]; then
    sysctl -n machdep.cpu.brand_string
  fi
}
# A rented container can be capped on threads by its host. The ViT trainer holds about a thousand,
# so under a cap near that it can abort in pthread_create; say so before it happens.
pidcap() {
  local f c
  for f in /sys/fs/cgroup/pids.max /sys/fs/cgroup/pids/pids.max; do
    [ -r "$f" ] && { c=$(cat "$f"); break; }
  done
  case "${c:-max}" in max|'') return ;; esac
  if [ "$c" -lt 2048 ]; then echo "⚠ threads  this container is capped at $c threads; the ViT trainer holds about 1,000 and may abort"; fi
}
hms() { printf '%dh %02dm %02ds' $(($1 / 3600)) $(($1 % 3600 / 60)) $(($1 % 60)); }

# every net's last-epoch accuracy line from one transcript: a CIFAR transcript holds several arms,
# each with its own last epoch, so it is every line at the transcript's highest epoch number
final_acc() {
  awk '/^ *epoch [0-9]+:.*(val|test)_acc = / { e = $2 + 0; if (e > m) { m = e; n = 0 } if (e == m) l[n++] = $0 }
       END { for (i = 0; i < n; i++) { s = l[i]; sub(/^ *epoch [0-9]+: */, "", s); sub(/ *\[95% CI.*/, "", s); sub(/ *\([0-9]+ms\)$/, "", s); print m, s } }' "$1"
}

echo "━━━ tour: ${tiers[*]} → $out"
t00=$(date +%s)
lake run download 2>&1 | tee "$out/download.out"
[ "${PIPESTATUS[0]}" = 0 ] || { echo "⛔ the datasets did not all arrive; see $out/download.out"; exit 1; }
tdl=$(( $(date +%s) - t00 ))

failed=(); total=0
{
  echo "tour      $(date -u '+%F %T UTC')  $(cat .image_rev 2>/dev/null || git rev-parse --short HEAD 2>/dev/null)"
  echo "card      $(card)"
  echo "cpu       $(nproc 2>/dev/null || sysctl -n hw.ncpu) threads"
  pidcap
  echo "datasets  $(hms $tdl)"
} > "$sum"

for t in "${tiers[@]}"; do
  t0=$(date +%s)
  RUN_LOG_DIR=$out/$t lake run "$t" 2>&1 | tee "$out/$t.out"
  rc=${PIPESTATUS[0]}
  dt=$(( $(date +%s) - t0 )); total=$(( total + dt ))
  [ "$rc" = 0 ] || failed+=("$t")
  {
    echo
    echo "$t  $(hms $dt)$([ "$rc" = 0 ] || echo '  ⛔ FAILED')"
    for f in "$out/$t"/*.log; do
      [ -f "$f" ] || continue
      final_acc "$f" | while read -r ep rest; do printf '  %-28s epoch %-3s %s\n' "$(basename "$f" .log)" "$ep" "$rest"; done
    done
  } >> "$sum"
done

{
  echo
  echo "total     $(hms $total) of training, $(hms $(( total + tdl ))) with the datasets"
  if [ -n "${PRICE:-}" ]; then
    awk -v s=$(( total + tdl )) -v p="$PRICE" 'BEGIN { printf "cost      $%.2f at $%s an hour\n", s / 3600 * p, p }'
  fi
  [ ${#failed[@]} -eq 0 ] || echo "failed    ${failed[*]}"
} >> "$sum"

echo; echo "━━━ $sum"; cat "$sum"
[ ${#failed[@]} -eq 0 ]
