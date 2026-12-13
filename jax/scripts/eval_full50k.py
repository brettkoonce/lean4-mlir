#!/usr/bin/env python3
"""eval_full50k.py — score ANY ImageNet checkpoint over the full 50,000 val images.

The net-agnostic peer of the six `eval_<net>_full50k.py` scripts. Those were copies of one
another (three still carry ResNet-34's docstring), so each emitter change had to be applied
six times and in practice was applied to one: `eval_mnv2_full50k.py` learned the `bn`/
`training` args when running-BN landed and `eval_enet_full50k.py` did not, and none of them
learned the `take` argument that `eval_batch` grew with the partial-batch fix (`ccca380`).
This is the one writer.

    GEN=.lake/build/generated_<net>.py CKPT=<path>.state.npz ../.venv/bin/python \
        scripts/eval_full50k.py

    PROTOCOL=train   # (default) the module's own `_IMG_SIZE` / `_CROP_PCT` — the in-training eval
    PROTOCOL=timm    # timm's validation protocol for this net: test_input_size / test_crop_pct
                     # from jax/timm_eval_protocols.json (scripts/parity/timm_eval_protocols.py)
    PROTOCOL=both    # both, one pass each, printed side by side
    EVAL_SIZE=256 EVAL_CROP=1.0   # an explicit protocol; overrides PROTOCOL
    EVAL_DTYPE=f32   # score through an f32 forward (the module's DT / CONV_DT rebound before the
                     # first trace); default `module` = the trainer's own dtype, the logged number
    DUMP_CORRECT=<prefix>   # also write <prefix>.bin, one byte per image in stream order, 1 = top-1
                            # correct — the JAX twin of `LEAN_MLIR_DUMP_CORRECT`, for mcnemar.py

## The timm protocol

timm scores at the pretrained config's TEST resolution, which is often not the training one:
ConvNeXt-T and RSB-A1/A2 test at 288, MNv4-Conv-M r224 at 256 (all crop 1.0), DeiT crops 0.9 at
224. A conv net whose forward infers its input side (`_s = …` in `forward`) runs at any size; a
forward with a fixed reshape (ViT: the positional embedding is tied to the patch grid) is refused
at any size but its own. The resampler stays the module's bicubic; timm's torchvision-recipe tags
(`resnet*.tv_in1k`) resize bilinear, which is printed as a deviation rather than silently matched.

## Why this scores 50,000 and the training log does not

In-training eval batched the val split with `drop_remainder=True` and drained a hardcoded
195 batches, so 195x256 = 49,920 images were scored and 80 were silently dropped — on every
ImageNet number this repo has quoted. `ccca380` fixed the trainer; this script never had the
bug, because it batches with `drop_remainder=False` and `eval_batch`'s `take` masks the short
final batch. Both now agree with timm's `validate.py` denominator.

## ⚠ The state layout is READ from the module, not guessed

`save_train_state` flattens a tuple to `l0..l{n-1}` and `load_train_state` rebuilds it from a
template, so a template with the wrong SHAPE silently mis-assigns arrays — the parameters of
one slot land in another and the result is a plausible-looking percentage off garbage. The
tuple differs per net (`(params, opt_state, bn_state)` for R50/MNv2, and
`(params, opt_state, ema_params, ema_bn, bn_state)` for EfficientNet-B0), and it has changed
over time, which is how `eval_r50_full50k.py` came to carry an EMA slot that RSB-A3 — which
sets `useEMA := false` — never wrote.

So the layout is parsed out of the generated module's own `save_train_state` call, the
optimizer's leaf count is DERIVED from the file rather than assumed, and the total is checked
against the array count in the `.npz`. A mismatch means the checkpoint predates the module;
this refuses rather than falling back, because the fallback scores garbage.
"""
import os, re, sys, importlib.util, inspect
import numpy as np
import jax, jax.numpy as jnp
import tensorflow as tf
import tensorflow_datasets as tfds

GEN    = os.environ["GEN"]
CKPT   = os.environ["CKPT"]
# The BN running stats live in the `.state.npz`, never in the params-only `.bin`. Default to
# the sibling state file so passing either path does the right thing.
STATE  = os.environ.get("STATE") or (CKPT[:-4] + ".state.npz" if CKPT.endswith(".bin") else CKPT)
BATCH  = int(os.environ.get("BATCH", "250"))
REGION = os.environ.get("REGION", "auto")     # auto | live | ema
LABEL  = os.environ.get("LABEL", os.path.basename(CKPT))
PROTOCOL = os.environ.get("PROTOCOL", "train")   # train | timm | both
EVAL_DTYPE = os.environ.get("EVAL_DTYPE", "module")   # module | f32 — see the block after the module loads
DUMP_CORRECT = os.environ.get("DUMP_CORRECT")         # <prefix> -> <prefix>.bin: one byte per image, 1 = top-1 correct

spec = importlib.util.spec_from_file_location("gen", GEN)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

# EVAL_DTYPE=f32: score through an f32 forward. `mm` / `convdt` read the module globals `DT` /
# `CONV_DT` at TRACE time, so rebinding them here, before anything is traced, runs every matmul
# and conv in f32 — the verified path's eval forward and timm's validate.py. The default is the
# module's own dtype (bf16 on the bf16 trainers): the number the training log printed.
_own = (getattr(m, "DT", None), getattr(m, "CONV_DT", None))
if EVAL_DTYPE == "f32":
    if hasattr(m, "DT"):      m.DT = jnp.float32
    if hasattr(m, "CONV_DT"): m.CONV_DT = jnp.float32
elif EVAL_DTYPE != "module":
    sys.exit(f"EVAL_DTYPE={EVAL_DTYPE}: expected module | f32")
_dn = lambda d: getattr(d, "__name__", str(d))
EVAL_DTYPE_NAME = "f32 forward (EVAL_DTYPE=f32)" if EVAL_DTYPE == "f32" else "the module's own forward"

print(f"=== {LABEL} ===")
print(f"eval dtype: {EVAL_DTYPE_NAME}; the module's DT={_dn(_own[0])} CONV_DT={_dn(_own[1])}")
print(f"backend={jax.default_backend()} devices={len(jax.devices())}")
# The batch is sharded over the device mesh, so it has to divide evenly. Refusing here beats
# the shape error 200 lines later, and beats silently dropping to one device.
if BATCH % len(jax.devices()):
    sys.exit(f"BATCH={BATCH} is not divisible by {len(jax.devices())} devices — "
             f"pick a multiple, or pin devices with CUDA_VISIBLE_DEVICES")
print(f"gen={GEN}")
print(f"state={STATE}")
# `_CROP_PCT` was introduced by the timm-protocol change (`f8cd3a9`); a module without it is a
# pre-change one, which is exactly the case the equality gate wants to run.
_crop = getattr(m, "_CROP_PCT", None)
print(f"eval protocol: {m._IMG_SIZE}px, "
      + (f"crop_pct={_crop:.6f} (timm resize-then-crop, antialiased)" if _crop is not None
         else "PRE-f8cd3a9 module — crop-then-resize, aliased"))

assert STATE.endswith(".state.npz"), f"running-BN eval needs the full-state .state.npz; got {STATE}"

# ── the state layout, read out of the module that wrote it ────────────────────────────────
src = open(GEN).read()
mo = re.search(r"save_train_state\(f'\{_ckpt_base\}\.state\.npz',\s*\((.*?)\),", src)
if not mo:
    sys.exit(f"could not find the save_train_state call in {GEN} — cannot determine the layout")
names = [s.strip() for s in mo.group(1).split(",")]
print(f"state tuple (from the module): ({', '.join(names)})")

_p  = m.init_params(jax.random.PRNGKey(0))
# A BN-free net (ConvNeXt, ViT) has no `init_bn_state` and no BN slot in its state tuple; an empty
# tree stands in, so B = 0 and the per-image path calls `forward(params, x)`.
_bn = m.init_bn_state() if hasattr(m, "init_bn_state") else ()
P, B = len(jax.tree.leaves(_p)), len(jax.tree.leaves(_bn))
N = len([k for k in np.load(STATE).files if k.startswith("l")])

PARAM_SLOTS = {"params", "ema_params"}
BN_SLOTS    = {"bn_state", "ema_bn"}
n_p = sum(1 for k in names if k in PARAM_SLOTS)
n_b = sum(1 for k in names if k in BN_SLOTS)
if n_p + n_b + 1 != len(names):
    sys.exit(f"unrecognised slot in {names} (known: {PARAM_SLOTS | BN_SLOTS} + opt_state)")

# The optimizer is the only slot whose leaf count is not fixed by the net, so DERIVE it from
# what is actually in the file. LAMB/Adam carry a scalar step counter alongside their moments,
# which is why this is `k*P` or `k*P + 1` rather than a multiple of P.
opt_leaves = N - n_p * P - n_b * B
_z = lambda: jax.tree.map(jnp.zeros_like, _p)
if   opt_leaves % P == 0:            opt = tuple(_z() for _ in range(opt_leaves // P))
elif (opt_leaves - 1) % P == 0:      opt = tuple(_z() for _ in range((opt_leaves - 1) // P)) + (jnp.float32(0),)
else:
    sys.exit(f"cannot factor the optimizer state: {N} arrays in the file, params={P} bn={B}, "
             f"layout {names} leaves {opt_leaves} for opt_state, which is neither k*{P} nor k*{P}+1.\n"
             f"⚠ the checkpoint was written by a different module version than {GEN}")
print(f"  params={P} bn={B} opt={opt_leaves} leaves -> {N} total (file has {N}) ✓")

# The one slot that is neither parameters nor BN is the optimizer's, whatever the trainer calls it:
# `opt_state` (Adam / LAMB), `velocity` (the momentum trainers: R34, R50-2018). Only its leaf COUNT
# matters here — it is skipped on load — so a tuple of zero trees with that many leaves stands in.
_opt_name = [k for k in names if k not in PARAM_SLOTS | BN_SLOTS]
if len(_opt_name) != 1:
    sys.exit(f"expected exactly one optimizer slot in {names}, found {_opt_name}")
slot = {"params": _p, "ema_params": _p, "bn_state": _bn, "ema_bn": _bn, _opt_name[0]: opt}
template = tuple(slot[k] for k in names)
assert len(jax.tree.leaves(template)) == N, "template/file leaf-count mismatch"

state, step = m.load_train_state(STATE, template)
got = dict(zip(names, state))
print(f"loaded step={step}")

# `auto` mirrors what the trainer's own eval does: a net with an EMA shadow is scored on the
# shadow (and on the EMA-lagged BN buffers that pair with it), a net without one on the live
# weights. `live` forces the un-averaged weights, which is the useful comparison when an EMA
# run is suspected of the warmup bug.
use_ema = "ema_params" in got and REGION != "live"
if REGION == "ema" and "ema_params" not in got:
    sys.exit(f"REGION=ema but this checkpoint has no EMA slot: {names}")
params = got["ema_params"] if use_ema else got["params"]
bn     = got.get("ema_bn", got.get("bn_state", ())) if use_ema else got.get("bn_state", ())
# PARAMS_BIN=<file>.bin: score these weights instead of the state's (the state then supplies only the
# layout). For a BN-free net whose final .state.npz is gone but whose final .bin survives — the trainer
# writes `<base>.bin` from the EMA shadow — so the scored weights are exactly that file's.
PARAMS_BIN = os.environ.get("PARAMS_BIN")
if PARAMS_BIN:
    if B:
        sys.exit("PARAMS_BIN: this net has BN buffers, which a params-only .bin does not carry")
    params = m.init_params_from_file(PARAMS_BIN)
    print(f"  weights overridden from {PARAMS_BIN} (the state above supplies the layout only)")
print(f"scoring the {'EMA shadow' if use_ema else 'live weights'} + "
      + ("no BN (BN-free net)" if not B else
         f"{'EMA-lagged' if use_ema and 'ema_bn' in got else 'running'} BN buffers"))

params = jax.device_put(params, m.replicated_sharding)
bn     = jax.device_put(bn, m.replicated_sharding)

# ── which protocols to score ──────────────────────────────────────────────────────────────
_train = (m._IMG_SIZE, getattr(m, "_CROP_PCT", None), "train (the module's own)", False)
if os.environ.get("EVAL_SIZE"):
    protocols = [(int(os.environ["EVAL_SIZE"]), float(os.environ.get("EVAL_CROP", "1.0")), "explicit")]
else:
    protocols = []
    if PROTOCOL in ("train", "both"):
        protocols.append(_train)
    if PROTOCOL in ("timm", "both"):
        import json
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts", "parity"))
        from timm_eval_protocols import lookup
        _tbl = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "timm_eval_protocols.json")))
        _t = lookup(_tbl, GEN)
        if _t is None:
            sys.exit(f"no timm protocol for {os.path.basename(GEN)} in jax/timm_eval_protocols.json")
        if _t["interpolation"] != "bicubic":
            print(f"⚠ timm resizes {_t['timm']} {_t['interpolation']}; this scorer resizes bicubic")
        protocols.append((_t["test_size"], _t["test_crop_pct"], f"timm {_t['timm']} (timm {_tbl['timm_version']})", True))
    if not protocols:
        sys.exit(f"PROTOCOL={PROTOCOL}: expected train | timm | both")
_fixed = "_s = int(round((x.shape[-1]" not in src
for size, crop, _, _ in protocols:
    if _fixed and size != m._IMG_SIZE:
        sys.exit(f"{GEN}'s forward reshapes to a fixed {m._IMG_SIZE}px input; it cannot be scored at {size}")
    if crop is None:
        sys.exit(f"{GEN} predates `_CROP_PCT` and can only be scored at its own protocol (PROTOCOL=train)")

# ── the val split, through the module's OWN preprocessing, at the protocol's size/crop ──────
def _score(size, crop, timm_crop=False):
  # The module's crop function and this reshape read `_IMG_SIZE` / `_CROP_PCT` as globals at trace
  # time, so setting them re-targets the SAME preprocessing code rather than a copy of it.
  if crop is not None:
    m._IMG_SIZE, m._CROP_PCT = size, crop
  # A module whose own eval crop is tf-models' (`evalCropTf`: crop the short side, then resize
  # bilinear) keeps timm's resize-then-crop form under the `_timm` name; timm's protocol is scored
  # through that one, as the verified shim does under SHIM_EVAL_SIZE.
  _crop_fn = m._imagenet_decode_center_crop
  if timm_crop and hasattr(m, "_imagenet_decode_center_crop_timm"):
      _crop_fn = m._imagenet_decode_center_crop_timm
      print("   crop: timm's resize-then-crop (_imagenet_decode_center_crop_timm); the module's own is its recipe's crop-then-resize (evalCropTf: tf-models', TF TPU EfficientNet's or TF-slim's)")
  ds = tfds.load('imagenet2012', split='validation',
                 decoders={'image': tfds.decode.SkipDecoding()},
                 data_dir=os.environ.get('TFDS_DATA_DIR'))
  def _pp(ex):
      img = _crop_fn(ex['image'])
      img = tf.cast(img, tf.float32)
      img = (img - m._MEAN_RGB) / m._STD_RGB
      img = tf.transpose(img, [2, 0, 1])
      img = tf.reshape(img, [3 * m._IMG_SIZE * m._IMG_SIZE])
      return img, ex['label']
  ds = ds.map(_pp, num_parallel_calls=tf.data.AUTOTUNE)
  ds = ds.batch(BATCH, drop_remainder=False).prefetch(tf.data.AUTOTUNE)

  # The graph is compiled for one batch width, so the short final batch is PADDED up to it and
  # `take` masks the padding out of the counts — the same thing the fixed trainer drain does.
  # The batch is sharded exactly as the trainer's own drain shards it, so `eval_batch` runs on
  # every device rather than compiling for one and replicating the work.
  #
  # ⚠ `take` post-dates these checkpoints, and scoring one through a STALE module is the whole
  # point of the equality gate below — so tolerate a 4-argument `eval_batch` rather than
  # TypeError on it. Without `take` there is no way to mask padding, so a batch width that
  # leaves a tail would silently score zeros: refuse instead.
  import inspect
  _HAS_TAKE = "take" in inspect.signature(m.eval_batch).parameters
  if not _HAS_TAKE and 50000 % BATCH:
      sys.exit(f"{GEN} predates `take`, so the tail cannot be masked, and BATCH={BATCH} leaves "
               f"{50000 % BATCH} images over. Pick a BATCH dividing 50000 (e.g. 250 on 5 devices).")

  # DUMP_CORRECT: the per-image top-1 bitmap in STREAM order — the validation split as tfds lays its
  # files out, unshuffled, which is also the verified path's eval order (`LEAN_MLIR_DUMP_CORRECT`),
  # so the two files pair image-for-image for scripts/demos/mcnemar.py. The counts then come from
  # the same forward the bitmap does (`eval_batch` is not called on this path).
  if DUMP_CORRECT:
      _fwd_bn = "bn" in inspect.signature(m.forward).parameters
      @jax.jit
      def _per_image(params, bn, x, y):
          logits = m.forward(params, x, bn, False)[0] if _fwd_bn else m.forward(params, x)
          preds = jnp.argmax(logits, axis=-1)
          true_logit = jnp.take_along_axis(logits, y[:, None], axis=1)
          return preds == y, jnp.sum(logits > true_logit, axis=1) < 5
  bits = []
  c1 = c5 = total = 0
  for x, y in tfds.as_numpy(ds):
      n = int(y.shape[0])
      if n < BATCH:
          x = np.concatenate([x, np.zeros((BATCH - n,) + x.shape[1:], x.dtype)])
          y = np.concatenate([y, np.zeros((BATCH - n,), y.dtype)])
      xs = jax.device_put(jnp.asarray(x), m.data_sharding)
      ys = jax.device_put(jnp.asarray(y), m.data_sharding)
      if DUMP_CORRECT:
          v1, v5 = _per_image(params, bn, xs, ys)
          v1 = np.asarray(v1)[:n]; v5 = np.asarray(v5)[:n]
          bits.append(v1.astype(np.uint8))
          c1 += int(v1.sum()); c5 += int(v5.sum()); total += n
          continue
      b1, b5, _loss = m.eval_batch(params, bn, xs, ys, n) if _HAS_TAKE \
                 else m.eval_batch(params, bn, xs, ys)
      c1 += int(b1); c5 += int(b5); total += n
  if DUMP_CORRECT:
      arr = np.concatenate(bits)
      assert arr.size == total and int(arr.sum()) == c1, (arr.size, total, int(arr.sum()), c1)
      path = f"{DUMP_CORRECT}.bin" if len(protocols) == 1 else f"{DUMP_CORRECT}_s{size}.bin"
      os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
      arr.tofile(path)
      print(f"   per-image top-1 bitmap -> {path} ({arr.size} bytes, {c1} set) — pair with scripts/demos/mcnemar.py")

  return c1, c5, total


results = []
for size, crop, name, timm_crop in protocols:
    print(f"\n── scoring at {size}px, crop_pct {crop} — {name}")
    c1, c5, total = _score(size, crop, timm_crop)
    results.append((name, size, crop, c1, c5, total))
    print(f"   top-1: {c1}/{total} = {100.0 * c1 / total:.2f}%   top-5: {c5}/{total} = {100.0 * c5 / total:.2f}%")

print(f"\n=== FULL VAL ({EVAL_DTYPE_NAME}) ===")
for name, size, crop, c1, c5, total in results:
    print(f"{size}px crop {crop:<6} top-1 {100.0 * c1 / total:6.2f}%  top-5 {100.0 * c5 / total:6.2f}%  "
          f"({total} images)  {name}")
