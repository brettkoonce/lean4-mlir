# Epoch permutation and restart-proof streams — 2026-12-20

Built on Lean v4.37.1 (`7682a12c`). Before the change: `regen_verified_mlir.sh check` clean (every
render byte-identical under the new toolchain) and the JAX trainers of the nets without the flag
re-emit byte-identical.

## What changed

The PyTorch-derived recipes (RSB-A1/A2/A3, DeiT-Ti/S/B, ConvNeXt-T/S/B) now draw a fresh permutation
of all 1,281,167 train records each epoch (`TrainConfig.epochPermutation`), cut where the reference
samplers cut it, and read each record at its file offset. Before, they shuffled an 8,192-record
window over the split's fixed file order.

- Plain sampler (RSB-A3, ConvNeXt): whole optimizer steps of the permutation, the tail unused —
  625 steps of 2,048 and 312 steps of 4,096.
- Repeated augmentation (RSB-A1/A2, DeiT): timm's `RepeatAugSampler` list, 1,280,000 positions an
  epoch at 4 × 512 and 1,281,024 at 4 × 256 or 16 × 64, dealt over the GPUs as before.
- The producers of a shim walk one stream and each keeps its own records; the trainer replaces
  them all together.
- A restart goes on with unused orders: the JAX stream starts at the resumed epoch, and a verified
  producer started at epoch k is seeded from k (which also moves its Mixup/CutMix and augmentation
  draws). `SHIM_RR_OFFSET` carries the round-robin position to producers started mid-cycle.

## Gates

- `epoch_perm_gate.out`: `scripts/gates/epoch_perm_gate.py --timm --real`, all checks pass —
  epoch length and distinctness, fresh draws, uniformity, the shuffle-window control, the
  multi-producer layouts row for row, a stream started at epoch 2, a rotated round-robin, timm's
  `RepeatAugSampler` and torch's `DistributedSampler`, and the real split with four producer
  processes.
- `ra_deal_gate.out`: `scripts/gates/ra_deal_gate.py --timm --real`, all checks pass.
- All 44 `scripts/jobs/*-4gpu.conf` pass `DRY_RUN=1 scripts/supervise.sh`.

## Step time, ares (4 × RTX 4060 Ti)

Verified (`run.sh`, `verified/`), ms per record:

| conf | now | before |
|---|---|---|
| `r50-a2-bf16-4gpu` (512-row records) | 439 | 439 |
| `vit-default-emabf16-4gpu` (1,024) | 640 | 638 |
| `cnx-default-emabf16-4gpu` (256) | 228 | no like-for-like figure |
| `r50-a3-wxclip4x128-bf16-4gpu` (512) | 244 | no like-for-like figure |

JAX (`run_jax.sh`, `jax/`), 200 optimizer steps, no OOM, no NaN, ms per step:

| trainer | now | 2026-12-19 |
|---|---|---|
| `convnext_tiny_imagenet_full` | 2,610 | 3,297 |
| `vit_tiny_imagenet` | 547 | 516 |
| `resnet50_imagenet_rsbfaithful` | 740 | 855 |
| `resnet50_imagenet_a2accum` | 1,442 | not run |

The JAX figures were taken before the restart change, and the last two while a Lean build ran on
the same box.

## Restart (`run_resume.sh`, `resume/`)

Verified RSB-A3 with the epoch cut to 36 records (36 mod 8 producers = 4): one epoch, stop, restart.
The first pass starts its producers on stream seed 1; the second resumes at epoch 1 on stream seed
9 with the deal turned by 4, and trains epoch 2.

## A reader that did not work

The first reader fetched records through `tf.numpy_function`. A process with such a stream alive
hung at interpreter exit (a data thread waiting for the GIL). The reader is TensorFlow's own
TFRecord reader at a byte offset, with no Python in the stream; about 7,400 records a second per
process with the files in page cache.
