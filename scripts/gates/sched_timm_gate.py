#!/usr/bin/env python3
"""F4 gate: the per-epoch schedule both paths emit, against timm's `CosineLRScheduler` itself
(planning/imagenet_parity.md F4; `TrainConfig.schedPerEpoch`, `trainAdamSched`'s `schedPerEpoch`).

DeiT and the RSB tiers step timm's scheduler ONCE PER EPOCH (`t_in_epochs`): warmup linear from
`--warmup-lr` to the peak over `--warmup-epochs`, then the cosine over ALL epochs counted from epoch 0
(`warmup_prefix=False`), floored at `--min-lr`. The JAX emitter writes that as two lines in the epoch
loop; the verified driver computes `schedPerEpochLR`. This gate:
  1. reads LR / EPOCHS / the two emitted lines out of a generated trainer (the constants are not
     trusted from the config — they are read from the file that trains),
  2. evaluates them for every epoch and holds them against the rate timm's scheduler leaves on
     the optimizer when the OFFICIAL LOOP steps it — timm `train.py` (`step(epoch + 1)` after the
     epoch, `--cooldown-epochs` more at the floor) or, for a trainer with `schedLagEpochs`, DeiT's
     `main.py` (`step(epoch)` after the epoch) — at 1e-9 relative,
  3. with `--lean`, runs `tests/TestSchedPerEpoch.lean` at the same constants and holds that too,
  4. CONTROL: the pre-F4 per-step formula, sampled at each epoch's first step, must DIFFER from timm
     by more than 1e-3 relative somewhere (it does, from epoch 5 on), or the gate could not see a
     regression to it.
Runs under .venv-timm (timm 1.0.28 + torch): `.venv-timm/bin/python3 scripts/gates/sched_timm_gate.py`.
"""
import argparse, re, subprocess, sys
import numpy as np

AP = argparse.ArgumentParser()
AP.add_argument("--trainer", default="jax/generated/generated_vit_tiny_imagenet.py")
AP.add_argument("--lean", action="store_true", help="also run tests/TestSchedPerEpoch.lean (needs lake)")
AP.add_argument("--tol", type=float, default=1e-9)
A = AP.parse_args()

src = open(A.trainer).read()
def grab(pat, what):
    m = re.search(pat, src, re.M)
    if not m:
        raise SystemExit(f"⛔ {A.trainer}: no {what} ({pat!r}) — not a schedPerEpoch trainer?")
    return m
LR = float(grab(r"^LR = ([0-9.eE+-]+)", "LR").group(1))
# `cooldownEpochs`: the trainer emits SCHED_EPOCHS (the cosine's cycle) and EPOCHS = SCHED_EPOCHS + n
m_cd = re.search(r"^\s+SCHED_EPOCHS = (\d+)\b.*\n\s+EPOCHS = SCHED_EPOCHS \+ (\d+)\b", src, re.M)
if m_cd:
    CYCLE, COOL = int(m_cd.group(1)), int(m_cd.group(2))
else:
    CYCLE, COOL = int(grab(r"^\s+EPOCHS = (\d+)", "EPOCHS").group(1)), 0
EPOCHS = CYCLE + COOL
# `schedLagEpochs`: the trainer emits `_sched_t = max(epoch - n, 0)` and writes its lines in `_sched_t`
m_lag = re.search(r"^\s+_sched_t = max\(epoch - (\d+), 0\)$", src, re.M)
LAG = int(m_lag.group(1)) if m_lag else 0
T = "_sched_t" if m_lag else "epoch"
CY = "SCHED_EPOCHS" if m_cd else "EPOCHS"
w = grab(r"^\s+if %s < (\d+):\n\s+lr = jnp\.float32\(([0-9.eE+-]+) \+ %s \* \(LR - ([0-9.eE+-]+)\) / (\d+)\)" % (T, T),
         "warmup line")
W, WLR, WLR2, W2 = int(w.group(1)), float(w.group(2)), float(w.group(3)), int(w.group(4))
assert W == W2 and WLR == WLR2, "the emitted warmup line is inconsistent with itself"
c = grab(r"^\s+lr = jnp\.float32\(([0-9.eE+-]+) \+ 0\.5 \* \(LR - ([0-9.eE+-]+)\) \* \(1 \+ np\.cos\(np\.pi \* %s / %s\)\)\)" % (T, CY),
         "cosine line")
MIN, MIN2 = float(c.group(1)), float(c.group(2))
assert MIN == MIN2
if m_cd:
    cd = grab(r"^\s+elif %s >= SCHED_EPOCHS:\n(?:\s+#.*\n)*\s+lr = jnp\.float32\(([0-9.eE+-]+)\)" % T, "cooldown branch")
    assert float(cd.group(1)) == MIN, "the cooldown rate is not the cosine's floor"
print(f"trainer: LR={LR} cosine={CYCLE} cooldown={COOL} lag={LAG} warmup={W} from {WLR} floor={MIN}")

def ours(epoch):   # the emitted lines, verbatim in numpy
    t = max(epoch - LAG, 0)
    if t < W:
        return WLR + t * (LR - WLR) / W
    if COOL and t >= CYCLE:
        return MIN
    return MIN + 0.5 * (LR - MIN) * (1 + np.cos(np.pi * t / CYCLE))

import torch, timm
from timm.scheduler import CosineLRScheduler
opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=LR)
sched = CosineLRScheduler(opt, t_initial=CYCLE, lr_min=MIN, warmup_t=W, warmup_lr_init=WLR,
                          warmup_prefix=False, t_in_epochs=True, cycle_limit=1)
# The reference is the optimizer's own rate as the official LOOP leaves it at each epoch, not
# `_get_lr(t)` read at the index we expect: the offset between the two is the thing under test.
#   lag 0: timm train.py — `for epoch in range(num_epochs): train; lr_scheduler.step(epoch + 1)`,
#          `num_epochs = t_initial + cooldown_epochs`.
#   lag 1: DeiT main.py — `for epoch in range(epochs): train_one_epoch; lr_scheduler.step(epoch)`,
#          no pre-step on a fresh run.
ref = []
for epoch in range(EPOCHS):
    ref.append(opt.param_groups[0]["lr"])
    sched.step(epoch + 1 if LAG == 0 else epoch)
ref = np.array(ref)
loop = "timm train.py's loop" if LAG == 0 else "DeiT main.py's loop"
if LAG not in (0, 1):
    raise SystemExit(f"⛔ schedLagEpochs = {LAG}: no reference loop steps that way")
mine = np.array([ours(t) for t in range(EPOCHS)])
rel = np.max(np.abs(mine - ref) / LR)
ok = rel <= A.tol
print(f"{'✓' if ok else '⛔'} JAX emit vs timm {timm.__version__} CosineLRScheduler stepped by {loop}: max |Δ|/LR = {rel:.2e} over {EPOCHS} epochs")
# control for the offset: the same lines read one epoch off must differ
off = np.array([ours(t + 1) for t in range(EPOCHS)])
ook = np.max(np.abs(off - ref) / LR) > 1e-3
print(f"{'✓' if ook else '⛔'} control (our lines one epoch ahead) differs from the reference loop (> 1e-3 required)")
ok = ok and ook

# control: the pre-F4 per-step curve at each epoch's first step
steps = 1251   # any steps-per-epoch; the control is about the shape, not the count
def per_step(step):
    ws = steps * W
    if step < ws:
        return LR * (step + 1) / ws
    prog = (step - ws) / max(steps * CYCLE - ws, 1)
    return MIN + (LR - MIN) * 0.5 * (1 + np.cos(np.pi * min(prog, 1.0)))
ctrl = np.array([per_step(t * steps) for t in range(EPOCHS)])
crel = np.max(np.abs(ctrl - ref) / LR)
cok = crel > 1e-3
print(f"{'✓' if cok else '⛔'} control (per-step form at epoch starts) differs from timm by {crel:.2e} (> 1e-3 required)")

lok = True
if A.lean:
    args = [str(int(round(LR * 1e9))), str(int(round(MIN * 1e9))), str(int(round(WLR * 1e9))), str(W), str(CYCLE), str(LAG), str(COOL)]
    p = subprocess.run(["lake", "env", "lean", "--run", "tests/TestSchedPerEpoch.lean"] + args,
                       capture_output=True, text=True)
    vals = {}
    for line in p.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit():
            if int(parts[0]) == 0:
                vals = {}   # the file's own `#eval main []` prints the default table first; keep the run's
            vals[int(parts[0])] = float(parts[1]) * 1e-15   # the test prints femto-units
    if len(vals) != EPOCHS:
        print(f"⛔ Lean: got {len(vals)} values (rc={p.returncode})\n{p.stderr[-1500:]}"); lok = False
    else:
        lean = np.array([vals[t] for t in range(EPOCHS)])
        lrel = np.max(np.abs(lean - ref) / LR)
        lok = lrel <= A.tol
        print(f"{'✓' if lok else '⛔'} verified schedPerEpochRate vs the same reference loop: max |Δ|/LR = {lrel:.2e}")
sys.exit(0 if (ok and cok and lok) else 1)
