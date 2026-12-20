#!/usr/bin/env python3
"""Repeated-augmentation deal gate: the emitted loader against timm's `RepeatAugSampler`.

timm's sampler (DeiT's `RASampler` is the same code) repeats each index of the epoch's order three
times and gives GPU `r` of `R` the positions `r, r + R, r + 2R, …` of that list. So row `j` of GPU
`r`'s batch at step `s`, with `b` rows a GPU, is position `(s·b + j)·R + r`: an image's copies sit on
different GPUs of ONE step, and a GPU's batch holds an image at most once.

The emitted `build_imagenet_iter(…, ra_deal=(R, b, w, W, …))` is run on a synthetic split whose label
is the image's id, for each layout the trainers use (the in-process JAX loader, the verified path's
four producers, the JAX feed producers), and every row is held against that formula, with the
repeated stream itself read from the same builder at R = 1. Checks:
  1. every row of every chunk is the position the formula names (exact),
  2. no chunk holds an image twice, and each image's three copies are in one step (stated apart
     from 1 because they are the two properties the recipe cares about),
  3. CONTROL: the undealt loader (`ra_deal=None`, copies adjacent) fails 1 and 2,
  4. with `--timm`, timm's own `RepeatAugSampler` at R ranks rebuilds to the triple list under the
     same formula (run in .venv-timm), so the formula is timm's and not this file's reading of it,
  5. the trainer's and its shim's `build_imagenet_iter` are the same text,
  6. with `--real`, the multi-producer layouts again on the real split (TFDS_DATA_DIR), each producer
     in its OWN process as the trainers run them, an image identified by twelve bytes from the end of its file:
     the deal needs every producer to read the split in one order, which the synthetic split cannot show.
CPU, no decode: `python3 scripts/gates/ra_deal_gate.py [--timm] [--real] [trainer.py]`.
"""
import os, sys, re, json, subprocess, importlib.util
os.environ['JAX_PLATFORMS'] = 'cpu'; os.environ['CUDA_VISIBLE_DEVICES'] = ''; os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
args = [a for a in sys.argv[1:] if not a.startswith('--')]
gen = args[0] if args else os.path.join(ROOT, 'jax/generated/generated_resnet50_imagenet_a2accum.py')
shim = os.path.splitext(gen)[0] + '_shim.py'
fails = []
def chk(ok, msg):
    print(('  ✓ ' if ok else '  ⛔ ') + msg)
    if not ok: fails.append(msg)

def fn_text(path):
    s = open(path).read(); i = s.index('def build_imagenet_iter('); return s[i:s.index('\ndef ', i + 1)]
chk(fn_text(gen) == fn_text(shim), f'{os.path.basename(gen)} and its shim emit the same build_imagenet_iter')

if '--worker' in sys.argv:   # --real's producer: records of one producer, as its own process
    R, b, rec, W, w, n, out = (int(v) if v.isdigit() else v for v in sys.argv[sys.argv.index('--worker') + 1:][:7])
    spec = importlib.util.spec_from_file_location('ref', gen); ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
    import numpy as np, tensorflow as tf
    ref._IMG_SIZE = 2
    if hasattr(ref, '_TRAIN_SIZE'): ref._TRAIN_SIZE = 2
    ref._imagenet_decode_random_crop_flip = lambda bts: tf.reshape(tf.io.decode_raw(tf.strings.substr(bts, -14, 12), tf.uint8), [2, 2, 3])
    ref._random_erase = lambda img: img
    tf.random.set_seed(77 + w)
    it = iter(ref.build_imagenet_iter('train', rec, True, True, None, ra_deal=(R, b, w, W, 77, 77 + w)))
    np.save(out, np.stack([np.asarray(next(it)[0]) for _ in range(n)]))
    sys.exit(0)
spec = importlib.util.spec_from_file_location('ref', gen); ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
import numpy as np, tensorflow as tf
N, K, SEED = 30000, 3, 1234
ref._IMG_SIZE = 2
if hasattr(ref, '_TRAIN_SIZE'): ref._TRAIN_SIZE = 2
ref._imagenet_decode_random_crop_flip = lambda b: tf.zeros([2, 2, 3], tf.uint8)
ref._random_erase = lambda img: img
class _Tfds:
    @staticmethod
    def load(*a, **kw):
        ids = tf.data.Dataset.range(N)
        return ids.map(lambda i: {'image': tf.strings.as_string(i), 'label': i})
    as_numpy = staticmethod(lambda ds: ds.as_numpy_iterator())
    class decode:
        SkipDecoding = staticmethod(lambda: None)
ref.tfds = _Tfds
if hasattr(ref, '_imagenet_train_by_index'):   # `epochPermutation`: the train split is read by record number
    ref._imagenet_train_by_index = lambda: (N, lambda ds: ds.map(lambda i: {'image': tf.strings.as_string(i), 'label': i}))

def records(batch, n, ra_deal=None, shard=None):
    it = iter(ref.build_imagenet_iter('train', batch, True, True, shard, ra_deal=ra_deal))
    return [np.asarray(next(it)[1]) for _ in range(n)]

STEPS = 6
def stream(rows):   # the repeated stream itself: R = 1, one chunk a record
    return np.concatenate(records(4096, rows // 4096 + 1, ra_deal=(1, 4096, 0, 1, SEED, None)))
L = stream(STEPS * 2048 + 4096)
chk(all(len(set(L[i:i + K])) == 1 for i in range(0, 3000, K)) and L[0] != L[K], 'the stream is each image three times, adjacent')

def dealt(R, b, rec, W):
    KR = R * b // rec
    per = [records(rec, STEPS * KR // W + 1, ra_deal=(R, b, w, W, SEED, SEED + w)) for w in range(W)]
    return [np.concatenate([per[t % W][t // W] for t in range(s * KR, (s + 1) * KR)]) for s in range(STEPS)]
def formula(R, b):
    return [np.concatenate([L[(s * b + np.arange(b)) * R + r] for r in range(R)]) for s in range(STEPS)]
def props(steps, R, b):
    dup = any(len(set(st[c * b:(c + 1) * b])) < b for st in steps for c in range(R))
    whole = 0; tot = 0
    for st in steps[1:-1]:
        ids, cnt = np.unique(st, return_counts=True); whole += int((cnt == K).sum()); tot += len(ids)
    return dup, whole / tot

for name, R, b, rec, W in [('JAX in-process, RSB 4 x 512', 4, 512, 2048, 1),
                           ('JAX in-process, DeiT-B 16 x 64', 16, 64, 1024, 1),
                           ('verified RSB: 512-row records, 8 producers', 4, 512, 512, 8),
                           ('JAX feed, RSB: 512-row records, 4 producers', 4, 512, 512, 4),
                           ('verified DeiT-Ti/S: 1024-row records, 4 producers', 4, 256, 1024, 4),
                           ('verified DeiT-B: 512-row records, 4 producers', 16, 64, 512, 4),
                           ('JAX feed, ViT-B qkf32: 256-row records, 4 producers', 16, 64, 256, 4)]:
    got = dealt(R, b, rec, W); want = formula(R, b)
    chk(all(np.array_equal(g, w) for g, w in zip(got, want)), f'{name}: every row is position (s·b + j)·R + r of the stream, {STEPS} steps')
    dup, whole = props(got, R, b)
    chk(not dup and whole > 0.99, f'{name}: no per-GPU chunk holds an image twice; {whole:.4f} of images have all three copies in one step')

# control: the undealt loader
adj = records(2048, STEPS)
chk(not all(np.array_equal(g, w) for g, w in zip(adj, formula(4, 512))), 'control: the adjacent loader is NOT the formula')
dup, _ = props(adj, 4, 512)
chk(dup, 'control: the adjacent loader puts copies of an image in one per-GPU chunk')

if '--timm' in sys.argv:
    code = r'''
import json, torch
from timm.data.distributed_sampler import RepeatAugSampler
class D:
    def __len__(self): return 10000
out = {}
for R in (4, 16):
    ranks = []
    for r in range(R):
        s = RepeatAugSampler(D(), num_replicas=R, rank=r, shuffle=True, num_repeats=3, selected_round=0); s.set_epoch(0)
        ranks.append(list(map(int, iter(s))))
    out[R] = ranks
print(json.dumps(out))
'''
    py = os.path.join(ROOT, '.venv-timm', 'bin', 'python')
    p = subprocess.run([py, '-c', code], capture_output=True, text=True)
    if p.returncode != 0:
        chk(False, 'timm RepeatAugSampler ran: ' + p.stderr[-400:])
    else:
        for R, ranks in json.loads(p.stdout).items():
            R = int(R); n = min(map(len, ranks)); P = [ranks[q % R][q // R] for q in range(n * R)]
            trip = all(len(set(P[i:i + 3])) == 1 for i in range(0, len(P) - 2, 3))
            chk(trip and P[0] != P[3], f"timm RepeatAugSampler, {R} ranks: rank r's slot q is position q·R + r of the list of triples ({len(P)} positions)")
if '--real' in sys.argv:
    import tempfile
    tmp = tempfile.mkdtemp()
    def run(R, b, rec, W, n):
        ps = [subprocess.Popen([sys.executable, os.path.abspath(__file__), gen, '--worker', str(R), str(b), str(rec), str(W), str(w), str(n), os.path.join(tmp, f'{R}_{rec}_{W}_{w}.npy')],
                               stderr=subprocess.DEVNULL) for w in range(W)]
        assert all(p.wait() == 0 for p in ps), 'a --real producer failed (TFDS_DATA_DIR?)'
        return [np.load(os.path.join(tmp, f'{R}_{rec}_{W}_{w}.npy')) for w in range(W)]
    RS = 3
    Lr = run(1, 4096, 4096, 1, RS * 2048 // 4096 + 2)[0].reshape(-1, 12)
    for name, R, b, rec, W in [('verified RSB', 4, 512, 512, 4), ('verified DeiT-B', 16, 64, 512, 4)]:
        KR = R * b // rec; per = run(R, b, rec, W, RS * KR // W + 1); ok = True
        for s_ in range(RS):
            st = np.concatenate([per[t % W][t // W] for t in range(s_ * KR, (s_ + 1) * KR)])
            want = np.concatenate([Lr[(s_ * b + np.arange(b)) * R + r] for r in range(R)])
            ok &= np.array_equal(st, want)
        chk(ok, f'--real, {name}: {W} producer processes on the real split, every row at its position, {RS} steps')
    chk(len({r.tobytes() for r in Lr[:3000:3]}) > 990, '--real: the twelve-byte identity tells images apart')
print('✅ the loader deals repeated augmentation as timm does' if not fails else f'⛔ {len(fails)} check(s) failed')
sys.exit(1 if fails else 0)
