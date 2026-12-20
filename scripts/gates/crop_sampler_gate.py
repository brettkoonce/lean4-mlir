#!/usr/bin/env python3
"""The emitted train-crop samplers against their references (planning/gelu_erf_and_torchvision_crop.md §2.4).

Part 1, `cropTorchvision`: `_torchvision_rrc`, exec'd out of a generated shim, against torchvision's
own `RandomResizedCrop.get_params` (run in .venv-timm, where torch lives), N draws at each of four
image shapes: square, 3:4 portrait, 16:9 landscape and a 2:5 portrait that reaches the fallback.
Compared: the Kolmogorov distance of the crop's scale (h·w / H·W) and log aspect (log w/h), the
fallback rate, and the mean offset as a fraction of its range.

Pass: KS ≤ 0.01 on both, fallback rates within 0.005, offset means within 0.01.
Controls, which must go red: TF's `sample_distorted_bounding_box` as the pipeline emitted it before
(the 10% floor, uniform aspect, whole-image fallback), and the emitted sampler with the aspect drawn
uniformly instead of log-uniformly.

Part 2, `cropFallbackCenter` (B0): the trainer's `_imagenet_decode_random_crop_flip`, eager, on a
1600×120 JPEG where TF's sampler mostly returns the whole image. Every window must be a sampled
crop or EfficientNet's centre window (side int(0.875·120) = 105, offsets (H − s + 1) // 2); none may
be the whole image, and the centre window must occur.
Part 2b, `cropFallbackCenter` without `evalCropTfEfficientNet` (MobileNetV4's paper tier): the same
on a 40×1600 JPEG, where TF's sampler at area ≥ 0.08 cannot fit a crop and returns the whole image
every time. Every window must be tf-models' `center_crop_image_v2` (side int(0.875·40) = 35, offsets
int((H − 35.0) / 2) — not EfficientNet's `+ 1`, which differs here by a row and a column).

Part 3, `trainResize`: TF's antialiased bilinear and bicubic resize against PIL's on four crop sizes
down to 224² (what torchvision's and timm's resized_crop run). Pass: mean |Δ| ≤ 0.3 grey levels;
bilinear max |Δ| ≤ 1 (bicubic's max is PIL's clamping of its overshoot, as C6 measured).

Part 4, the eval resize's integer arithmetic (F6, planning/imagenet_parity.md): the emitted timm-protocol
`_imagenet_decode_center_crop`, exec'd out of the ViT-Ti shim (0.875) and the RSB shim (0.95), with
`_CROP_PCT` also set to 0.9, against torchvision's `Resize(math.floor(224 / crop_pct))` output size (run
in .venv-timm) on ten image shapes, square through 1:2.5 either way. Pass: every [nh, nw] equal, and
nh, nw ≥ 224 so `CenterCrop(224)` fits. Control, which must go red: the pre-F6 form (`tf.round` on both
the short side and the long one), which says 236 at 0.95 where timm's `math.floor` says 235 and rounds
the long side up where torchvision's `int(...)` truncates it.

Part 5, `pilUint8` (the 2026-12-20 audit): PIL's 8-bit pixels on the same two shims. (a) The eval
centre crop's offsets against torchvision's own `center_crop` (run in .venv-timm on an index image)
at every Part 4 shape and crop. (b) The eval image is whole grey levels in [0, 255]. (c) The train
crop is rounded before RandAugment, and the rounded resize's mean signed error against PIL's is
within 0.05 of zero. (d) The emitted `_aa_posterize` against PIL's `ImageOps.posterize` at 0..4 bits,
Python and tensor arguments. Controls, which must go red: the floored offset, the unrounded eval
image, the truncated resize (mean error near -0.5) and TF's clamped shift at 0 bits.

Usage:
    .venv/bin/python scripts/gates/crop_sampler_gate.py [--n 200000]
"""
import argparse, os, subprocess, sys, tempfile
import numpy as np
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import tensorflow as tf
tf.config.set_visible_devices([], "GPU")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GEN = os.path.join(ROOT, "jax", "generated")
TIMM_PY = os.path.join(ROOT, ".venv-timm", "bin", "python")
SHAPES = [(375, 375), (500, 375), (360, 640), (500, 200)]   # (H, W)

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=200_000)
ap.add_argument("--shim", default=os.path.join(GEN, "generated_vit_tiny_imagenet_shim.py"))
ap.add_argument("--b0", default=os.path.join(GEN, "generated_efficientnet_b0_imagenet.py"))
ap.add_argument("--mnv4", default=os.path.join(GEN, "generated_mobilenet_v4_imagenet_full.py"))
ap.add_argument("--rsb", default=os.path.join(GEN, "generated_resnet50_imagenet_rsbfaithful_shim.py"))
args = ap.parse_args()


def block(path, start, stop_prefix):
    src = open(path).read().split("\n")
    a = next((i for i, l in enumerate(src) if l.startswith(start)), None)
    if a is None:
        sys.exit(f"⛔ {path} has no `{start}` — not a recipe with this flag")
    b = next(i for i in range(a + 1, len(src)) if src[i].startswith(stop_prefix))
    return "\n".join(src[a:b])


def load(code, name):
    g = {"tf": tf, "np": np, "os": os}
    exec(code, g)
    return g[name]


rrc_src = block(args.shim, "def _torchvision_rrc", "def _imagenet_decode_random_crop_flip")
ours = load(rrc_src, "_torchvision_rrc")
uniform_ratio = load(rrc_src.replace(
    "tf.exp(tf.random.uniform([10], np.log(3. / 4), np.log(4. / 3)))",
    "tf.random.uniform([10], 3. / 4, 4. / 3)"), "_torchvision_rrc")
assert uniform_ratio is not ours


def tf_sampler(shape):
    bbox = tf.constant([0.0, 0.0, 1.0, 1.0], dtype=tf.float32, shape=[1, 1, 4])
    begin, size, _ = tf.image.sample_distorted_bounding_box(
        shape, bounding_boxes=bbox, min_object_covered=0.1, aspect_ratio_range=(3. / 4, 4. / 3.),
        area_range=(0.08, 1.0), max_attempts=10, use_image_if_no_bounding_boxes=True)
    return tf.stack([begin[0], begin[1], size[0], size[1]])


def draw(fn, H, W, n):
    shape = tf.constant([H, W, 3], tf.int32)
    ds = tf.data.Dataset.range(n).map(lambda _: fn(shape), num_parallel_calls=tf.data.AUTOTUNE)
    return np.concatenate([b.numpy() for b in ds.batch(20_000)]).astype(np.int64)


def torchvision_draws(n):
    code = f"""
import sys, numpy as np, torch
from torchvision.transforms import RandomResizedCrop
torch.manual_seed(0)
out = {{}}
for H, W in {SHAPES!r}:
    img = torch.empty(3, H, W)
    out[f"{{H}}x{{W}}"] = np.array([RandomResizedCrop.get_params(img, [0.08, 1.0], [3. / 4, 4. / 3])
                                   for _ in range({n})], dtype=np.int64)
np.savez(sys.argv[1], **out)
"""
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "tv.npz")
        subprocess.run([TIMM_PY, "-c", code, f], check=True)
        z = np.load(f)
        return {k: z[k] for k in z.files}


def fallback_window(H, W):   # torchvision's, for counting how often a sampler took it
    r = W / H
    if r < 3 / 4:
        w, h = W, int(round(W / (3 / 4)))
    elif r > 4 / 3:
        h, w = H, int(round(H * (4 / 3)))
    else:
        w, h = W, H
    return np.array([(H - h) // 2, (W - w) // 2, h, w])


def ks(a, b):
    a, b = np.sort(a), np.sort(b)
    x = np.concatenate([a, b])
    return np.abs(np.searchsorted(a, x, "right") / len(a) - np.searchsorted(b, x, "right") / len(b)).max()


def stats(win, H, W):
    i, j, h, w = win.T
    fb = (win == fallback_window(H, W)).all(1)
    oi = np.where(h < H, i / np.maximum(H - h, 1), 0.5)
    oj = np.where(w < W, j / np.maximum(W - w, 1), 0.5)
    return dict(scale=h * w / (H * W), logr=np.log(w / h), fb=fb.mean(), oi=oi.mean(), oj=oj.mean())


def compare(s, t):
    return dict(ks_scale=ks(s["scale"], t["scale"]), ks_logr=ks(s["logr"], t["logr"]),
                dfb=abs(s["fb"] - t["fb"]), doff=max(abs(s["oi"] - t["oi"]), abs(s["oj"] - t["oj"])))


def passes(c):
    return c["ks_scale"] <= 0.01 and c["ks_logr"] <= 0.01 and c["dfb"] <= 0.005 and c["doff"] <= 0.01


print(f"torchvision reference: {args.n} draws per shape (.venv-timm)")
tv = torchvision_draws(args.n)
ok, red = True, {"tf_sampler": False, "uniform_ratio": False}
print(f"{'shape':>9s} {'sampler':>14s} {'KS scale':>9s} {'KS logr':>8s} {'fallback':>9s} {'tv fb':>7s} {'Δoffset':>8s}")
for H, W in SHAPES:
    t = stats(tv[f"{H}x{W}"], H, W)
    for label, fn in (("emitted", ours), ("tf_sampler", tf_sampler), ("uniform_ratio", uniform_ratio)):
        s = stats(draw(fn, H, W, args.n), H, W)
        c = compare(s, t)
        good = passes(c)
        if label == "emitted":
            ok &= good
        elif not good:
            red[label] = True
        mark = ("✅" if good else "⛔") if label == "emitted" else ("red" if not good else "green")
        print(f"{H:4d}x{W:<4d} {label:>14s} {c['ks_scale']:9.4f} {c['ks_logr']:8.4f} {s['fb']:9.4f} "
              f"{t['fb']:7.4f} {c['doff']:8.4f}  {mark}")

# ── Part 2: B0's EfficientNet fallback ──
b0_src = block(args.b0, "def _imagenet_decode_random_crop_flip", "def _imagenet_decode_center_crop")
if "_cs = " not in b0_src:
    sys.exit(f"⛔ {args.b0}: no centre-crop fallback in the train crop")
g = {"tf": tf, "np": np, "os": os, "_IMG_SIZE": 224, "_CROP_PADDING": 32, "_AUG_SEED": None,
     "_autoaugment": lambda x: x}
exec(b0_src, g)
H, W = 120, 1600
jpeg = tf.io.encode_jpeg(tf.zeros([H, W, 3], tf.uint8))
seen, real = [], tf.io.decode_and_crop_jpeg
tf.io.decode_and_crop_jpeg = lambda b, w, channels: (seen.append(w.numpy()), real(b, w, channels=channels))[1]
try:
    for _ in range(300):
        g["_imagenet_decode_random_crop_flip"](jpeg)
finally:
    tf.io.decode_and_crop_jpeg = real
seen = np.array(seen)
s = int(0.875 * min(H, W))
centre = np.array([(H - s + 1) // 2, (W - s + 1) // 2, s, s])
n_centre = int((seen == centre).all(1).sum())
n_whole = int(((seen[:, 2] == H) & (seen[:, 3] == W)).sum())
b0_ok = n_centre > 0 and n_whole == 0
print(f"B0 fallback on {H}x{W}: {n_centre}/{len(seen)} centre windows {centre.tolist()}, "
      f"{n_whole} whole-image  {'✅' if b0_ok else '⛔'}")

# ── Part 2b: MobileNetV4's tf-models fallback (cropFallbackCenter without evalCropTfEfficientNet) ──
m4_src = block(args.mnv4, "def _imagenet_decode_random_crop_flip", "def _imagenet_decode_center_crop")
if "_csf = 0.875 * " not in m4_src:
    sys.exit(f"⛔ {args.mnv4}: no tf-models centre-crop fallback in the train crop (cropFallbackCenter)")
g = {"tf": tf, "np": np, "os": os, "_IMG_SIZE": 256, "_CROP_PADDING": 32, "_CROP_PCT": 0.875, "_AUG_SEED": None,
     "_randaugment": lambda x, *a: x}
exec(m4_src, g)
H, W = 40, 1600   # area >= 0.08 cannot fit at aspect <= 4/3: the sampler returns the whole image every draw
jpeg = tf.io.encode_jpeg(tf.zeros([H, W, 3], tf.uint8))
seen, real = [], tf.io.decode_and_crop_jpeg
tf.io.decode_and_crop_jpeg = lambda b, w, channels: (seen.append(w.numpy()), real(b, w, channels=channels))[1]
try:
    for _ in range(300):
        g["_imagenet_decode_random_crop_flip"](jpeg)
finally:
    tf.io.decode_and_crop_jpeg = real
seen = np.array(seen)
csf = 0.875 * min(H, W); s = int(csf)
tfm_centre = np.array([int((H - csf) / 2), int((W - csf) / 2), s, s])
enet_centre = np.array([(H - s + 1) // 2, (W - s + 1) // 2, s, s])
n_tfm = int((seen == tfm_centre).all(1).sum()); n_enet = int((seen == enet_centre).all(1).sum())
n_whole = int(((seen[:, 2] == H) & (seen[:, 3] == W)).sum())
m4_ok = n_tfm == len(seen) and n_whole == 0 and (enet_centre != tfm_centre).any()
print(f"MNv4 fallback on {H}x{W}: {n_tfm}/{len(seen)} tf-models centre windows {tfm_centre.tolist()}, "
      f"{n_enet} EfficientNet-form {enet_centre.tolist()}, {n_whole} whole-image  {'✅' if m4_ok else '⛔'}")

# ── Part 3: the resize kernels against PIL ──
from PIL import Image
rng = np.random.default_rng(0)
yy, xx = np.mgrid[0:480, 0:640]
base = np.stack([128 + 100 * np.sin(xx / 9.0), 128 + 100 * np.cos(yy / 13.0), (xx * yy) % 256], -1)
img = np.clip(base + rng.normal(0, 20, base.shape), 0, 255).astype(np.uint8)
rs_ok = True
for h, w in ((480, 640), (300, 300), (150, 200), (80, 80)):
    for name, pil in (("bilinear", Image.BILINEAR), ("bicubic", Image.BICUBIC)):
        ref = np.asarray(Image.fromarray(img[:h, :w]).resize((224, 224), pil)).astype(np.float64)
        out = np.clip(np.round(tf.image.resize([img[:h, :w]], [224, 224], method=name, antialias=True)[0].numpy()), 0, 255)
        d = np.abs(out - ref)
        good = d.mean() <= 0.3 and (name == "bicubic" or d.max() <= 1)
        rs_ok &= good
        print(f"resize {h}x{w} -> 224 {name:8s} mean |Δ| {d.mean():.3f} max {d.max():.0f}  {'✅' if good else '⛔'}")

print(f"emitted sampler: {'✅ matches torchvision' if ok else '⛔ differs from torchvision'}")
for k, v in red.items():
    print(f"CONTROL {k}: {'✅ red, as it must be' if v else '⛔ GREEN on every shape — the gate is blind'}")

# ── Part 4: the eval resize's output size against torchvision's Resize(int) (F6) ──
import math
EVAL_SHAPES = [(375, 375), (500, 375), (375, 500), (333, 500), (500, 333), (350, 500), (500, 350),
               (360, 640), (640, 360), (500, 200), (200, 500), (1200, 1600)]
# (H, W). 333/500 is where round and int disagree at 0.9 and 0.95; 350/500 (256 · 10/7 = 365.71) is
# where they disagree at 0.875 too, so the control is red at every crop and not only the fractional ones.
EVAL_CROPS = [0.875, 0.9, 0.95]
PRE_F6 = """
def _imagenet_decode_center_crop(image_bytes):
    img = tf.io.decode_jpeg(image_bytes, channels=3)
    shape = tf.shape(img)
    h, w = shape[0], shape[1]
    target = tf.cast(tf.round(_IMG_SIZE / _CROP_PCT), tf.int32)
    scale = tf.cast(target, tf.float32) / tf.cast(tf.minimum(h, w), tf.float32)
    nh = tf.cast(tf.round(tf.cast(h, tf.float32) * scale), tf.int32)
    nw = tf.cast(tf.round(tf.cast(w, tf.float32) * scale), tf.int32)
    img = tf.image.resize(img, [nh, nw], method=tf.image.ResizeMethod.BICUBIC, antialias=True)
    oy = (nh - _IMG_SIZE) // 2
    ox = (nw - _IMG_SIZE) // 2
    return tf.image.crop_to_bounding_box(img, oy, ox, _IMG_SIZE, _IMG_SIZE)
"""


def torchvision_eval_sizes():
    code = f"""
import sys, json, math, torch
from torchvision.transforms import functional as F, InterpolationMode
out = {{}}
for crop in {EVAL_CROPS!r}:
    s = math.floor(224 / crop)   # timm transforms_imagenet_eval: scale_size = math.floor(img_size / crop_pct)
    for H, W in {EVAL_SHAPES!r}:
        r = F.resize(torch.zeros(3, H, W), s, interpolation=InterpolationMode.BICUBIC, antialias=True)
        out[f"{{crop}}:{{H}}x{{W}}"] = list(r.shape[1:])
json.dump(out, open(sys.argv[1], "w"))
"""
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "tv.json")
        subprocess.run([TIMM_PY, "-c", code, f], check=True)
        import json
        return json.load(open(f))


def eval_block(path):
    src = open(path).read().split("\n")
    a = next((i for i, l in enumerate(src) if l.startswith("def _imagenet_decode_center_crop(")), None)
    if a is None:
        sys.exit(f"⛔ {path} has no `_imagenet_decode_center_crop(` — not a timm-protocol shim")
    b = next(i for i in range(a + 1, len(src)) if src[i].startswith("def ") or src[i].startswith("class "))
    return "\n".join(src[a:b])


def emitted_sizes(code, crop):
    """[nh, nw] the exec'd decode hands tf.image.resize, per shape, at _CROP_PCT = crop."""
    g = {"tf": tf, "np": np, "os": os, "_IMG_SIZE": 224, "_CROP_PCT": crop}
    exec(code, g)
    fn = g["_imagenet_decode_center_crop"]
    out, real = {}, tf.image.resize
    def rec(img, size, **kw):
        out["size"] = [int(v) for v in np.asarray(size)]
        return real(img, size, **kw)
    tf.image.resize = rec
    try:
        sizes = {}
        for H, W in EVAL_SHAPES:
            fn(tf.io.encode_jpeg(tf.zeros([H, W, 3], tf.uint8)))
            sizes[f"{crop}:{H}x{W}"] = out["size"]
    finally:
        tf.image.resize = real
    return sizes


tv_eval = torchvision_eval_sizes()
ev_ok, pre_red = True, False
print(f"{'crop':>5s} {'shape':>9s} {'torchvision':>12s} {'emitted':>12s} {'pre-F6':>12s}")
for label, path in (("vit-ti shim", args.shim), ("rsb shim", args.rsb)):
    code = eval_block(path)
    if "tf.round(_IMG_SIZE" in code:
        sys.exit(f"⛔ {path}: the eval resize still rounds the short side (pre-F6) — re-emit")
    for crop in EVAL_CROPS:
        ours = emitted_sizes(code, crop)
        old = emitted_sizes(PRE_F6, crop)
        for H, W in EVAL_SHAPES:
            k = f"{crop}:{H}x{W}"
            good = ours[k] == tv_eval[k] and min(ours[k]) >= 224
            ev_ok &= good
            pre_red |= old[k] != tv_eval[k]
            if label == "vit-ti shim" or not good:
                print(f"{crop:5.3f} {H:4d}x{W:<4d} {str(tv_eval[k]):>12s} {str(ours[k]):>12s} {str(old[k]):>12s}  "
                      f"{'✅' if good else '⛔'}{'' if label == 'vit-ti shim' else '  (' + label + ')'}")
print(f"eval resize ({', '.join(str(c) for c in EVAL_CROPS)}): "
      f"{'✅ matches torchvision Resize(floor(224/crop)) on every shape' if ev_ok else '⛔ differs from torchvision'}")
print(f"CONTROL pre-F6 round: {'✅ red, as it must be' if pre_red else '⛔ GREEN on every shape — the gate is blind'}")

# ── Part 5: PIL's 8-bit pixels (pilUint8) ──
from PIL import ImageOps
FLOOR_OFFSET = """
def _imagenet_decode_center_crop(image_bytes):
    img = tf.io.decode_jpeg(image_bytes, channels=3)
    shape = tf.shape(img)
    h, w = shape[0], shape[1]
    target = tf.cast(tf.math.floor(_IMG_SIZE / _CROP_PCT), tf.int32)
    short = tf.minimum(h, w)
    nl = tf.cast(tf.cast(target * tf.maximum(h, w), tf.float64) / tf.cast(short, tf.float64), tf.int32)
    nh = tf.where(w <= h, nl, target)
    nw = tf.where(w <= h, target, nl)
    img = tf.image.resize(img, [nh, nw], method=tf.image.ResizeMethod.BICUBIC, antialias=True)
    oy = (nh - _IMG_SIZE) // 2
    ox = (nw - _IMG_SIZE) // 2
    return tf.image.crop_to_bounding_box(img, oy, ox, _IMG_SIZE, _IMG_SIZE)
"""


def torchvision_offsets():
    """torchvision's center_crop(224) top-left on an image of each Part 4 resized size."""
    code = f"""
import sys, json, torch
from torchvision.transforms import functional as F
out = {{}}
for k, (nh, nw) in {tv_eval!r}.items():
    v = int(F.center_crop(torch.arange(nh * nw).reshape(1, nh, nw), [224, 224])[0, 0, 0])
    out[k] = [v // nw, v % nw]
json.dump(out, open(sys.argv[1], "w"))
"""
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "tv.json")
        subprocess.run([TIMM_PY, "-c", code, f], check=True)
        import json
        return json.load(open(f))


def emitted_offsets(code, crop):
    g = {"tf": tf, "np": np, "os": os, "_IMG_SIZE": 224, "_CROP_PCT": crop}
    exec(code, g)
    fn = g["_imagenet_decode_center_crop"]
    out, real = {}, tf.image.crop_to_bounding_box
    def rec(img, oy, ox, th, tw):
        out["o"] = [int(oy), int(ox)]
        return real(img, oy, ox, th, tw)
    tf.image.crop_to_bounding_box = rec
    try:
        offs = {}
        for H, W in EVAL_SHAPES:
            fn(tf.io.encode_jpeg(tf.zeros([H, W, 3], tf.uint8)))
            offs[f"{crop}:{H}x{W}"] = out["o"]
    finally:
        tf.image.crop_to_bounding_box = real
    return offs


def eval_image(code, crop):
    g = {"tf": tf, "np": np, "os": os, "_IMG_SIZE": 224, "_CROP_PCT": crop}
    exec(code, g)
    return g["_imagenet_decode_center_crop"](tf.io.encode_jpeg(img, quality=95)).numpy()


def last_def(path, name):
    src = open(path).read().split("\n")
    a = max(i for i, l in enumerate(src) if l.startswith(f"def {name}("))
    b = next(i for i in range(a + 1, len(src)) if src[i] and not src[i].startswith((" ", "\t")))
    return "\n".join(src[a:b])


tv_off = torchvision_offsets()
p5_ok, floor_red = True, False
for label, path in (("vit-ti shim", args.shim), ("rsb shim", args.rsb)):
    code, text = eval_block(path), open(path).read()
    bad = 0
    for crop in EVAL_CROPS:
        ours, old = emitted_offsets(code, crop), emitted_offsets(FLOOR_OFFSET, crop)
        for k in ours:
            bad += ours[k] != tv_off[k]
            floor_red |= old[k] != tv_off[k]
    p5_ok &= bad == 0
    print(f"{label}: eval centre-crop offsets vs torchvision center_crop, {len(EVAL_CROPS) * len(EVAL_SHAPES)} cases, "
          f"{bad} differ  {'✅' if bad == 0 else '⛔'}")
    ev = eval_image(code, 0.95)
    whole = bool((ev == np.round(ev)).all() and ev.min() >= 0 and ev.max() <= 255)
    p5_ok &= whole
    print(f"{label}: eval image whole levels in [0, 255] (min {ev.min():.2f}, max {ev.max():.2f})  {'✅' if whole else '⛔'}")
    crop_src = block(path, "def _imagenet_decode_random_crop_flip", "def _imagenet_decode_center_crop")
    lines = crop_src.split("\n")
    r = next((i for i, l in enumerate(lines) if "tf.floor(img + 0.5)" in l), None)
    ra = next((i for i, l in enumerate(lines) if "_randaugment(" in l or "_autoaugment(" in l), len(lines))
    rz = max((i for i, l in enumerate(lines) if "tf.image.resize(" in l), default=-1)
    placed = r is not None and rz < r < ra
    p5_ok &= placed
    print(f"{label}: train crop rounded after the resize and before RandAugment  {'✅' if placed else '⛔'}")
    g = {"tf": tf}
    exec(last_def(path, "_aa_posterize"), g)
    pz, pz_bad = np.asarray(Image.fromarray(img)), 0
    for bits in range(0, 5):
        ref = np.asarray(ImageOps.posterize(Image.fromarray(img), bits)) if bits else np.zeros_like(pz)
        for arg in (bits, tf.constant(bits)):
            pz_bad += not np.array_equal(g["_aa_posterize"](tf.constant(pz), arg).numpy(), ref)
    p5_ok &= pz_bad == 0
    print(f"{label}: Posterize 0..4 bits vs PIL ImageOps.posterize (0 bits black), {pz_bad} of 10 differ  {'✅' if pz_bad == 0 else '⛔'}")
old_ev = eval_image(FLOOR_OFFSET, 0.95)
float_red = not ((old_ev == np.round(old_ev)).all() and old_ev.min() >= 0 and old_ev.max() <= 255)
sh7 = tf.constant(7, tf.uint8)
tf_post_red = bool((tf.bitwise.left_shift(tf.bitwise.right_shift(tf.constant(img), sh7), sh7).numpy() != 0).any())
bias = {"rounded": [], "truncated": []}
for h, w in ((480, 640), (300, 300), (150, 200)):
    ref = np.asarray(Image.fromarray(img[:h, :w]).resize((224, 224), Image.BICUBIC)).astype(np.float64)
    out = tf.image.resize([img[:h, :w]], [224, 224], method="bicubic", antialias=True)[0]
    bias["rounded"].append(float((tf.clip_by_value(tf.floor(out + 0.5), 0.0, 255.0).numpy() - ref).mean()))
    bias["truncated"].append(float((tf.cast(tf.clip_by_value(out, 0.0, 255.0), tf.uint8).numpy().astype(np.float64) - ref).mean()))
rb, tb = max(abs(v) for v in bias["rounded"]), min(abs(v) for v in bias["truncated"])
bias_ok, trunc_red = rb <= 0.05, tb >= 0.3
p5_ok &= bias_ok
print(f"rounded resize vs PIL: worst mean signed error {rb:.3f} (≤ 0.05)  {'✅' if bias_ok else '⛔'}")
print(f"CONTROL floored offset: {'✅ red, as it must be' if floor_red else '⛔ GREEN — the gate is blind'}")
print(f"CONTROL unrounded eval image: {'✅ red, as it must be' if float_red else '⛔ GREEN — the gate is blind'}")
print(f"CONTROL truncated resize (mean error {-tb:.3f}): {'✅ red, as it must be' if trunc_red else '⛔ GREEN — the gate is blind'}")
print(f"CONTROL TF shift clamped to 7 at 0 bits: {'✅ red, as it must be' if tf_post_red else '⛔ GREEN — the gate is blind'}")
p5 = p5_ok and floor_red and float_red and trunc_red and tf_post_red
sys.exit(0 if ok and b0_ok and m4_ok and rs_ok and all(red.values()) and ev_ok and pre_red and p5 else 1)
