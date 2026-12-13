#!/bin/bash
# Follow-up: ConvNeXt-S again for 30 min, so the 100-step log lines give steady windows (the 15-min run had one line).
set -u
D=$(cd "$(dirname "$0")" && pwd); cd "$D/../.."
while pgrep -f "mix16-smoke/queue.sh" >/dev/null; do sleep 10; done
eval "$(sed -n '/^stamp()/p;/^run()/,/^}$/p' "$D/queue.sh")"
echo "== cnxs mix16 30min $(date)"; run cnxs_mix16_30m 1800 .lake/build/generated_convnext_s_imagenet.py
echo "done2 $(date)"
