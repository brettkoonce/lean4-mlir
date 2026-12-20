#!/usr/bin/env python3
"""Epoch-permutation gate: the emitted train order against the PyTorch samplers'.

A PyTorch reference draws a fresh permutation of the whole split each epoch. `DistributedSampler`
with `drop_last` uses whole optimizer steps of it; timm's `RepeatAugSampler` (DeiT's `RASampler`)
repeats each index three times and gives each of R GPUs `(n // 256 * 256) // R` positions of that
list, in whole batches. `TrainConfig.epochPermutation` emits that order; without it the loader is
an 8,192-record shuffle window over the split's fixed file order.

The emitted `build_imagenet_iter` runs on a synthetic split whose label is the record number. Checks:
  1. an epoch is the samplers' length, and its images are distinct (each three times under
     repeated augmentation, the cut triple aside),
  2. consecutive epochs are different permutations, drawn afresh (they share images at the rate
     independent draws do, and an image's place moves),
  3. an epoch's order is a permutation of the WHOLE split: an image's place does not track its
     record number,
  4. CONTROL: a trainer without the flag fails 3 (its images stay near their file position, even
     on this 30,000-record split, under four windows long),
  5. the multi-producer layouts emit the in-process stream row for row, across epoch boundaries,
     also when the consumer's round-robin does not stand at producer 0 as they start; and a
     stream started at a later epoch (a resume) is the first stream from that epoch on,
  6. with `--timm`, timm's `RepeatAugSampler` and torch's `DistributedSampler` give the epoch
     lengths 1 uses, and a new order each epoch (run in .venv-timm),
  7. with `--real`, the record index against TFDS_DATA_DIR: the count is the split's, the first
     records of a file are the bytes `TFRecordDataset` reads, and four producer processes emit
     the one-process stream.
CPU, no decode: `python3 scripts/gates/epoch_perm_gate.py [--timm] [--real] [trainer.py …]`.
"""
import os, sys, json, subprocess, importlib.util
os.environ['JAX_PLATFORMS'] = 'cpu'; os.environ['CUDA_VISIBLE_DEVICES'] = ''; os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
G = os.path.join(ROOT, 'jax/generated')
args = [a for a in sys.argv[1:] if not a.startswith('--') and a.endswith('.py')]
gens = args or [os.path.join(G, 'generated_resnet50_imagenet_a2accum.py'), os.path.join(G, 'generated_convnext_tiny_imagenet.py')]
CONTROL = os.path.join(G, 'generated_efficientnet_b0_imagenet.py')
fails = []
def chk(ok, msg):
    print(('  ✓ ' if ok else '  ⛔ ') + msg)
    if not ok: fails.append(msg)
def load(path):
    spec = importlib.util.spec_from_file_location('ref', path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
def fn_text(path):
    s = open(path).read(); i = s.index('def build_imagenet_iter('); return s[i:s.index('\ndef ', i + 1)]
N, K, SEED = 30000, 3, 1234

if '--worker' in sys.argv:   # --real's producer: `n` records of producer w of W, as its own process
    gen, ra, a, b, rec, W, w, n, out = sys.argv[sys.argv.index('--worker') + 1:][:9]
    ra, a, b, rec, W, w, n = map(int, (ra, a, b, rec, W, w, n))
    ref = load(gen); import numpy as np, tensorflow as tf
    ref._IMG_SIZE = 2
    if hasattr(ref, '_TRAIN_SIZE'): ref._TRAIN_SIZE = 2
    ref._imagenet_decode_random_crop_flip = lambda bts: tf.reshape(tf.io.decode_raw(tf.strings.substr(bts, -14, 12), tf.uint8), [2, 2, 3])
    ref._random_erase = lambda img: img
    kw = dict(ra_deal=(a, b, w, W, 77, 77 + w)) if ra else dict(epoch_deal=(a, w, W, 77))
    it = iter(ref.build_imagenet_iter('train', rec, True, True, None, **kw))
    np.save(out, np.stack([np.asarray(next(it)[0]) for _ in range(n)]))
    sys.exit(0)

import numpy as np, tensorflow as tf
def prep(ref):
    ref._IMG_SIZE = 2
    if hasattr(ref, '_TRAIN_SIZE'): ref._TRAIN_SIZE = 2
    ref._imagenet_decode_random_crop_flip = lambda b: tf.zeros([2, 2, 3], tf.uint8)
    ref._random_erase = lambda img: img
    class _Tfds:
        @staticmethod
        def load(*a, **kw):
            return tf.data.Dataset.range(N).map(lambda i: {'image': tf.strings.as_string(i), 'label': i})
        as_numpy = staticmethod(lambda ds: ds.as_numpy_iterator())
        class decode:
            SkipDecoding = staticmethod(lambda: None)
    ref.tfds = _Tfds
    ref._imagenet_train_by_index = lambda: (N, lambda ds: ds.map(lambda i: {'image': tf.strings.as_string(i), 'label': i}))
def rows(ref, batch, n, **kw):
    it = iter(ref.build_imagenet_iter('train', batch, True, True, None, **kw))
    return [np.asarray(next(it)[1]) for _ in range(n)]
def spread(ep):   # how far an image sits from its record number, as a fraction of the split; 1/3 for a uniform permutation
    return float(np.mean(np.abs(ep.astype(np.int64) - np.arange(len(ep)) * N / len(ep)))) / N

for gen in gens:
    name = os.path.basename(gen); shim = os.path.splitext(gen)[0] + '_shim.py'
    print(name)
    txt = fn_text(gen)
    chk('stateless_shuffle' in txt, 'the trainer emits the epoch permutation (TrainConfig.epochPermutation)')
    chk(txt == fn_text(shim), 'the trainer and its shim emit the same build_imagenet_iter')
    if 'stateless_shuffle' not in txt: continue
    ref = load(gen); prep(ref); ra = 'ra_deal=None' in txt.split('\n')[0]
    if ra:
        R, b = 4, 512; S = R * b; E = (((N // 256 * 256) // R) // b) * S; uniq = -(-E // K)
        one = lambda n: rows(ref, S, n, ra_deal=(R, b, 0, 1, SEED, None))
        def unpack(rec):   # a 2,048-row record back to list positions: row c·b + j is position j·R + c
            return rec.reshape(R, b).T.reshape(-1)
        layouts = [('verified RSB: 512-row records, 8 producers', 512, 8, lambda w, W: dict(ra_deal=(R, b, w, W, SEED, SEED + w))),
                   ('JAX feed: 512-row records, 4 producers', 512, 4, lambda w, W: dict(ra_deal=(R, b, w, W, SEED, SEED + w)))]
    else:
        S = 4096; E = (N // S) * S; uniq = E
        one = lambda n: rows(ref, S, n, epoch_deal=(S, 0, 1, SEED))
        unpack = lambda rec: rec
        layouts = [('verified: 256-row records, 4 producers', 256, 4, lambda w, W: dict(epoch_deal=(S, w, W, SEED + 0))),
                   ('JAX feed: 1024-row records, 3 producers', 1024, 3, lambda w, W: dict(epoch_deal=(S, w, W, SEED + 0)))]
    NE = 3; spe = E // S
    recs = one(NE * spe)
    eps = [np.concatenate([unpack(r) for r in recs[e * spe:(e + 1) * spe]]) for e in range(NE)]
    if ra:
        trip = all(np.all(ep[:E // K * K].reshape(-1, K) == ep[:E // K * K:K, None]) for ep in eps)
        chk(trip and all(len(np.unique(ep)) == uniq for ep in eps),
            f'an epoch is {E} positions ({spe} steps of {R} x {b}): {uniq} distinct images, three adjacent list positions each')
        firsts = [ep[::K] for ep in eps]
    else:
        chk(all(len(np.unique(ep)) == E for ep in eps), f'an epoch is {E} rows ({spe} steps of {S}), every image distinct; {N - E} of the split unused')
        firsts = eps
    share = [len(np.intersect1d(firsts[e], firsts[e + 1])) / len(firsts[e]) for e in range(NE - 1)]
    want = len(firsts[0]) / N
    moved = float(np.mean(firsts[0][:1000] != firsts[1][:1000]))
    chk(all(abs(sh - want) < 0.03 for sh in share) and moved > 0.99,
        f'consecutive epochs are fresh draws: they share {share[0]:.3f} of their images (independent draws: {want:.3f}) and {moved:.3f} of places hold another image')
    sp = [spread(f) for f in firsts]
    chk(all(0.30 < v < 0.37 for v in sp), f"an image's place does not track its record number: mean distance {sp[0]:.3f} of the split (uniform permutation: 0.333)")
    flat = np.concatenate(recs)
    # a stream started at epoch 2 (a resume) is the first stream from its epoch 2 on
    late = (rows(ref, S, spe, ra_deal=(R, b, 0, 1, SEED, None, 2)) if ra else rows(ref, S, spe, epoch_deal=(S, 0, 1, SEED, 2)))
    chk(np.array_equal(np.concatenate(late), np.concatenate(recs[2 * spe:3 * spe])), 'a stream started at epoch 2 emits epoch 2 of the stream started at 0 (a resume goes on with unused permutations)')
    for lname, rec, W, kw in layouts:
        k = S // rec; n_rec = NE * spe * k
        per = [rows(ref, rec, n_rec // W + 1, **kw(w, W)) for w in range(W)]
        got = np.concatenate([per[t % W][t // W] for t in range(n_rec)])
        chk(np.array_equal(got, flat), f'{lname}: the in-process stream row for row, {NE} epochs ({n_rec} records)')
        # SHIM_RR_OFFSET: the consumer is at step s0 when the producers start, so record t is read from producer (t + s0) % W
        off = 3 % W; m = 2 * W * k
        def rot(d):   # the shim's own rewrite of the deal's producer index
            key = 'ra_deal' if ra else 'epoch_deal'; v = d[key]; i = 2 if ra else 1
            return {key: v[:i] + ((v[i] - off) % W,) + v[i + 1:]}
        per = [rows(ref, rec, m // W + 2, **rot(kw(w, W))) for w in range(W)]
        cnt = [0] * W; got = []
        for t in range(m):
            h = (t + off) % W; got.append(per[h][cnt[h]]); cnt[h] += 1
        chk(np.array_equal(np.concatenate(got), flat[:m * rec]), f'{lname}: started with the round-robin at producer {off}, still the stream row for row')

# control: a trainer without the flag
if os.path.exists(CONTROL) and 'stateless_shuffle' not in fn_text(CONTROL):
    ref = load(CONTROL); prep(ref)
    ep = np.concatenate(rows(ref, 1024, N // 1024))
    chk(spread(ep) < 0.25, f'control ({os.path.basename(CONTROL)}, shuffle window): an image stays near its record number, mean distance {spread(ep):.3f} of the split')
else:
    chk(False, 'control trainer without the flag is present')

if '--timm' in sys.argv:
    code = r'''
import json, math, torch
from torch.utils.data import DistributedSampler, BatchSampler
from timm.data.distributed_sampler import RepeatAugSampler
out = {}
class D:
    def __init__(s, n): s.n = n
    def __len__(s): return s.n
for n, R, b in ((30000, 4, 512), (1281167, 4, 512), (1281167, 4, 256), (1281167, 16, 64)):
    eps = []
    for e in (0, 1):
        ranks = []
        for r in range(R):
            s = RepeatAugSampler(D(n), num_replicas=R, rank=r, shuffle=True, num_repeats=3); s.set_epoch(e)
            ranks.append(list(map(int, iter(s)))[:2000 if n > 30000 else None])
        eps.append(ranks)
    s = RepeatAugSampler(D(n), num_replicas=R, rank=0, shuffle=True, num_repeats=3)
    out['ra %d %d %d' % (n, R, b)] = dict(per_rank=len(s), batches=len(BatchSampler(s, b, drop_last=True)), eps=eps if n == 30000 else [[r[:60] for r in ep] for ep in eps])
for n, R, b in ((1281167, 4, 512), (1281167, 32, 128), (1281167, 8, 512), (30000, 4, 1024)):
    s = DistributedSampler(D(n), num_replicas=R, rank=0, shuffle=True, seed=0)
    s.set_epoch(0); a = list(iter(s))[:50]; s.set_epoch(1); c = list(iter(s))[:50]
    out['ds %d %d %d' % (n, R, b)] = dict(batches=len(BatchSampler(s, b, drop_last=True)), differ=a != c)
print(json.dumps(out))
'''
    p = subprocess.run([os.path.join(ROOT, '.venv-timm', 'bin', 'python'), '-c', code], capture_output=True, text=True)
    if p.returncode != 0:
        chk(False, 'the torch samplers ran: ' + p.stderr[-400:])
    else:
        for key, v in json.loads(p.stdout).items():
            kind, n, R, b = key.split(); n, R, b = int(n), int(R), int(b)
            if kind == 'ra':
                E = (((n // 256 * 256) // R) // b) * R * b
                ok = v['batches'] * R * b == E and v['per_rank'] == (n // 256 * 256) // R
                P = [[ep[q % R][q // R] for q in range(min(map(len, ep)) * R)] for ep in v['eps']]
                ok &= all(len(set(Pe[i:i + 3])) == 1 for Pe in P for i in range(0, len(Pe) - 2, 3)) and P[0][:30] != P[1][:30]
                chk(ok, f'timm RepeatAugSampler, n {n}, {R} x {b}: {v["batches"]} steps = {E} positions an epoch, the list of triples dealt by rank, a new order each epoch')
            else:
                chk(v['batches'] == n // (R * b) and v['differ'], f'torch DistributedSampler + drop_last, n {n}, {R} x {b}: {v["batches"]} steps = n // {R * b}, a new order each epoch')

if '--real' in sys.argv:
    import tempfile, struct
    tmp = tempfile.mkdtemp()
    for gen in gens:
        txt = fn_text(gen)
        if 'stateless_shuffle' not in txt: continue
        ref = load(gen); ra = 'ra_deal=None' in txt.split('\n')[0]; name = os.path.basename(gen)
        files, idx = ref._imagenet_train_index()
        import tensorflow_datasets as tfds
        n_split = tfds.builder('imagenet2012', data_dir=os.environ.get('TFDS_DATA_DIR')).info.splits['train'].num_examples
        n, ld = ref._imagenet_train_by_index()
        first = [bytes(x.numpy()) for x in tf.data.TFRecordDataset(files[5]).take(40)]
        k0 = int(np.searchsorted(idx[:, 0], 5))
        blob = open(files[5], 'rb').read(); mine = [blob[o:o + l] for _, o, l in idx[k0:k0 + 40]]
        order = [k0 + 39 - j for j in range(40)]   # read out of file order
        ex = list(ld(tf.data.Dataset.from_tensor_slices(tf.constant(order, tf.int64))))
        want = tf.io.parse_example(tf.constant(first), {'image': tf.io.FixedLenFeature([], tf.string), 'label': tf.io.FixedLenFeature([], tf.int64)})
        chk(n == n_split == len(idx) and mine == first and all(int(ex[j]['label']) == int(want['label'][39 - j]) and ex[j]['image'].numpy() == want['image'][39 - j].numpy() for j in range(40)),
            f'{name} --real: the index holds the split\'s {n_split} records, and 40 of them read back as TFRecordDataset\'s bytes')
        def run(a, b, rec, W, nrec):
            outs = [os.path.join(tmp, f'{name}_{rec}_{W}_{w}.npy') for w in range(W)]
            ps = [subprocess.Popen([sys.executable, os.path.abspath(__file__), '--worker', gen, str(int(ra)), str(a), str(b), str(rec), str(W), str(w), str(nrec), outs[w]],
                                   stderr=subprocess.DEVNULL) for w in range(W)]
            assert all(p.wait() == 0 for p in ps), 'a --real producer failed (TFDS_DATA_DIR?)'
            return [np.load(o) for o in outs]
        if ra: one = run(4, 512, 2048, 1, 3)[0]; per = run(4, 512, 512, 4, 3)
        else:  one = run(4096, 0, 4096, 1, 2)[0]; per = run(4096, 0, 256, 4, 8)
        got = np.concatenate([per[t % 4][t // 4] for t in range(4 * len(per[0]))]); one = one.reshape(-1, *one.shape[2:])
        chk(np.array_equal(got[:len(one)], one[:len(got)]) and len({r.tobytes() for r in one[:512]}) > 505,
            f'{name} --real: four producer processes on the real split emit the one-process stream, {min(len(one), len(got))} rows')
print('✅ the train order is a fresh permutation of the split each epoch, cut as the samplers cut it' if not fails else f'⛔ {len(fails)} check(s) failed')
sys.exit(1 if fails else 0)
