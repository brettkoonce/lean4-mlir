#!/usr/bin/env python3
"""data_threads_gate.py — the loader thread count every generated ImageNet trainer and shim picks.

    python3 scripts/gates/data_threads_gate.py

tf.data sizes its pools from the CPUs a process can SEE. A rented container sees every host CPU
and may use only its cgroup quota, so an unsized loader is throttled there and the step runs at a
fraction of its pinned speed (a rented A100 pod on a 256-thread host, 2027-01-01).
`cpuAllowancePy` in jax/Jax/Codegen.lean sizes the pools from the
smaller of the affinity mask and the quota, a k-th of it on `SHIM_SHARD=i/k`.

What this checks, with no TensorFlow and no data:
  1. every file in jax/generated/ that builds the ImageNet iterator carries the SAME sizing block,
     sets both TF thread pools from it, and hands it to the dataset's own pool and autotune budget;
  2. the block, run by itself: the affinity mask with no quota, a k-th on a shard, SHIM_THREADS
     wins, a narrowed mask is honoured;
  3. under a real CPU quota (`systemd-run --user --scope -p CPUQuota=`), the quota is what it
     returns. Skipped, and said so, where a user scope cannot be started (a CI container).
"""
import glob, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HEAD, TAIL = 'def _cpu_allowance():\n', '_DATA_THREADS = _data_threads()\n'
WIRED = ['tf.config.threading.set_intra_op_parallelism_threads(_DATA_THREADS)',
         'tf.config.threading.set_inter_op_parallelism_threads(_DATA_THREADS)',
         '_o.threading.private_threadpool_size = _DATA_THREADS',
         '_o.autotune.cpu_budget = _DATA_THREADS',
         'ds = ds.with_options(_o)']
bad = []


def fail(msg):
    bad.append(msg)
    print('⛔ ' + msg)


# ── 1. every ImageNet loader carries the one block, wired ────────────────────────────────────────
block, n = None, 0
for f in sorted(glob.glob(os.path.join(ROOT, 'jax/generated/*.py'))):
    s = open(f).read()
    if 'def build_imagenet_iter(' not in s:
        continue
    n += 1
    b = os.path.basename(f)
    if s.count(HEAD) != 1 or s.count(TAIL) != 1:
        fail('%s: no thread-sizing block' % b)
        continue
    blk = s[s.index(HEAD):s.index(TAIL) + len(TAIL)]
    if block is None:
        block = blk
    elif blk != block:
        fail('%s: its sizing block differs from the others' % b)
    for w in WIRED:
        if s.count(w) != 1:
            fail('%s: expected exactly one `%s`' % (b, w))
    if s.index(TAIL) > s.index('def build_imagenet_iter('):
        fail('%s: the pools are sized after the iterator is defined' % b)
if n == 0 or block is None:
    fail('no generated ImageNet loader found under jax/generated/')
    sys.exit(1)
print('✓ %d generated ImageNet loaders carry one identical sizing block, wired to both pools' % n)

# ── 2. the block by itself ───────────────────────────────────────────────────────────────────────
PROBE = block + 'print(_DATA_THREADS, _cpu_allowance())\n'


def run(env=None, cpus=None, wrap=()):
    e = {k: v for k, v in os.environ.items() if k not in ('SHIM_THREADS', 'SHIM_SHARD')}
    e.update(env or {})
    code = PROBE if cpus is None else 'import os\nos.sched_setaffinity(0, %r)\n' % (cpus,) + PROBE
    r = subprocess.run(list(wrap) + [sys.executable, '-I', '-c', 'import os\n' + code],
                       env=e, capture_output=True, text=True)
    if r.returncode:
        return None, r.stderr.strip().splitlines()[-1:] or ['(no output)']
    t, a = r.stdout.split()
    return int(t), int(a)


def expect(what, got, want):
    if got != want:
        fail('%s: %s threads, expected %s' % (what, got, want))
    else:
        print('✓ %s: %d' % (what, got))


mask = sorted(os.sched_getaffinity(0))
t0, a0 = run()
if t0 is None:
    fail('the block does not run: %s' % a0)
    sys.exit(1)
if not (1 <= a0 <= len(mask)):
    fail('allowance %d is outside 1..%d, the affinity mask' % (a0, len(mask)))
expect('no shard: the whole allowance', t0, a0)
expect('SHIM_SHARD=1/4: a quarter of it', run({'SHIM_SHARD': '1/4'})[0], max(2, a0 // 4))
expect('SHIM_SHARD=0/%d: never below two' % (4 * a0), run({'SHIM_SHARD': '0/%d' % (4 * a0)})[0], 2)
expect('SHIM_THREADS=1 is raised to two', run({'SHIM_THREADS': '1'})[0], 2)
expect('SHIM_THREADS=5 wins over the shard', run({'SHIM_THREADS': '5', 'SHIM_SHARD': '0/4'})[0], 5)
if len(mask) >= 2:
    two = set(mask[:2])
    expect('mask narrowed to 2 CPUs', run(cpus=two)[0], min(2, a0))
    expect('mask narrowed to 2 CPUs, SHIM_SHARD=0/2', run({'SHIM_SHARD': '0/2'}, cpus=two)[0], 2)

# ── 3. under a real quota ────────────────────────────────────────────────────────────────────────
scope = ['systemd-run', '--user', '--scope', '-q', '-p']
ok = subprocess.run(scope + ['CPUQuota=100%', 'true'], capture_output=True).returncode == 0 \
    if a0 >= 4 else False
if not ok:
    print('· quota check SKIPPED: no user scope here, or fewer than 4 CPUs allowed')
else:
    expect('CPUQuota=300%: the quota', run(wrap=scope + ['CPUQuota=300%'])[0], 3)
    expect('CPUQuota=300%, SHIM_SHARD=0/2', run({'SHIM_SHARD': '0/2'}, wrap=scope + ['CPUQuota=300%'])[0], 2)
    expect('CPUQuota=250% rounds to nearest', run(wrap=scope + ['CPUQuota=250%'])[0], 3 if a0 >= 3 else a0)
    if len(mask) >= 2:
        expect('CPUQuota=300% inside a 2-CPU mask: the mask',
               run(cpus=set(mask[:2]), wrap=scope + ['CPUQuota=300%'])[0], 2)

sys.exit(1 if bad else 0)
