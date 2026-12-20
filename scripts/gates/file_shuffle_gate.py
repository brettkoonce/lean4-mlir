#!/usr/bin/env python3
"""File-shuffle gate: the emitted train order against tf-models' `input_reader`.

tf-models (`official/core/input_reader.py`, `_shard_files_then_read`, with the image-classification
defaults `cycle_length` 10 and `shuffle_buffer_size` 10000) shuffles the split's file list afresh
each pass, deals it over the input pipelines, reads 10 files at once a record each in turn, and
shuffles a 10,000-record buffer. `TrainConfig.fileShuffleTf` emits that order; without it the
loader is an 8,192-record window over the split's fixed file order.

The emitted `build_imagenet_iter` runs on a synthetic split of 40 TFRecord files of 50 records,
the label being 1000 · file + record. Checks (the buffer taken out for 1 to 5, so the order under it
is seen):
  1. a pass is every record of the split once,
  2. its first 10 records are the first records of 10 different files, the next 10 their second
     records: `cycle_length` 10, `block_length` 1,
  3. consecutive passes take the files in different orders,
  4. four input pipelines take disjoint quarters of each pass's file list, together all of it,
  5. a stream started at pass 2 (a resume) reads pass 2's file order, not pass 0's,
  6. the emitted buffer is 10,000 records, and with it the stream is no longer the order under it,
  7. CONTROL: a trainer without the flag has no file shuffle,
  8. the trainer and its shim emit the same train-order block.
CPU, no decode: `python3 scripts/gates/file_shuffle_gate.py [trainer.py]`.
"""
import os, sys, tempfile, importlib.util
os.environ['JAX_PLATFORMS'] = 'cpu'; os.environ['CUDA_VISIBLE_DEVICES'] = ''; os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
G = os.path.join(ROOT, 'jax/generated')
args = [a for a in sys.argv[1:] if a.endswith('.py')]
gen = args[0] if args else os.path.join(G, 'generated_mobilenet_v4_imagenet_full.py')
CONTROL = os.path.join(G, 'generated_efficientnet_b0_imagenet.py')
fails = []
def chk(ok, msg):
    print(('  ✓ ' if ok else '  ⛔ ') + msg)
    if not ok: fails.append(msg)
def fn_text(path):
    s = open(path).read(); i = s.index('def build_imagenet_iter('); return s[i:s.index('\ndef ', i + 1)]
def order_text(path):   # the train-order block alone: a shim's `_pp` may add the uint8 wire
    t = fn_text(path); i = t.index('    if training:\n'); return t[i:t.index('    ds = ds.map(_pp', i)]

import numpy as np, tensorflow as tf
F, R, SEED = 40, 50, 1234
N = F * R
tmp = tempfile.mkdtemp(prefix='file_shuffle_gate_')
names = ['train-%05d-of-%05d' % (f, F) for f in range(F)]
for f, nm in enumerate(names):
    with tf.io.TFRecordWriter(os.path.join(tmp, nm)) as w:
        for r in range(R):
            w.write(tf.train.Example(features=tf.train.Features(feature={
                'image': tf.train.Feature(bytes_list=tf.train.BytesList(value=[b'x'])),
                'label': tf.train.Feature(int64_list=tf.train.Int64List(value=[1000 * f + r]))})).SerializeToString())

txt = fn_text(gen)
print(os.path.basename(gen))
chk('stateless_shuffle(_files' in txt, 'the trainer emits the file shuffle (TrainConfig.fileShuffleTf)')
chk(order_text(gen) == order_text(os.path.splitext(gen)[0] + '_shim.py'), 'the trainer and its shim emit the same train order')
chk('stateless_shuffle' not in fn_text(CONTROL), 'CONTROL: a trainer without the flag has no file shuffle')
chk('cycle_length=10, block_length=1' in txt and 'ds.shuffle(10000,' in txt, 'cycle_length 10, block_length 1, a 10,000-record buffer')
if fails:
    sys.exit(1)

spec = importlib.util.spec_from_file_location('ref', gen); ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
ref._IMG_SIZE = 2
ref._imagenet_decode_random_crop_flip = lambda b: tf.zeros([2, 2, 3], tf.uint8)
class _Split: filenames = names
class _Info: splits = {'train': _Split}
class _Builder: data_dir = tmp; info = _Info
class _Tfds:
    builder = staticmethod(lambda *a, **kw: _Builder)
    load = staticmethod(lambda *a, **kw: tf.data.Dataset.range(1).map(lambda i: {'image': tf.strings.as_string(i), 'label': i}))
    as_numpy = staticmethod(lambda ds: ds.as_numpy_iterator())
    class decode:
        SkipDecoding = staticmethod(lambda: None)
ref.tfds = _Tfds

def labels(n, buffered=False, **kw):
    real = tf.data.Dataset.shuffle
    if not buffered:
        tf.data.Dataset.shuffle = lambda self, *a, **k: self
    try:
        it = iter(ref.build_imagenet_iter('train', 1, True, True, None, **kw))
        return np.array([int(np.asarray(next(it)[1])[0]) for _ in range(n)])
    finally:
        tf.data.Dataset.shuffle = real

one = labels(3 * N, file_deal=(0, 1, SEED, 0))
passes = [one[p * N:(p + 1) * N] for p in range(3)]
chk(all(len(np.unique(p)) == N for p in passes), f'a pass is every record of the split once ({N} records, {F} files)')
head = passes[0][:20]
chk(len(set(head[:10] // 1000)) == 10 and (head[:10] % 1000 == 0).all()
    and (head[10:] // 1000 == head[:10] // 1000).all() and (head[10:] % 1000 == 1).all(),
    'the first 10 records are the first records of 10 files, the next 10 their second records')
orders = [list(dict.fromkeys((p // 1000).tolist())) for p in passes]
chk(orders[0] != orders[1] != orders[2] != orders[0] and orders[0] != list(range(F)),
    'consecutive passes take the files in different orders, none the file order')
W = 4
shards = [labels(N // W, file_deal=(w, W, SEED, 0)) for w in range(W)]
sets = [set((s // 1000).tolist()) for s in shards]
chk(all(len(s) == F // W for s in sets) and len(set().union(*sets)) == F
    and all(sorted(dict.fromkeys((shards[w] // 1000).tolist()), key=orders[0].index) == orders[0][w::W] for w in range(W)),
    f'{W} input pipelines take disjoint quarters of the pass ({F // W} files each), every {W}-th file of its order')
resumed = labels(N, file_deal=(0, 1, SEED, 2))
chk(np.array_equal(resumed, passes[2]) and not np.array_equal(resumed, passes[0]),
    "a stream started at pass 2 reads pass 2's file order, not pass 0's")
buf = labels(N, buffered=True, file_deal=(0, 1, SEED, 0))
chk(not np.array_equal(buf, passes[0]) and len(np.unique(buf)) < N,
    f'with the buffer the stream is no longer the order under it (10,000 records are {10000 // N} passes of this split, mixed)')
print('✅ file-shuffle gate' if not fails else f'⛔ {len(fails)} failed')
sys.exit(1 if fails else 0)
