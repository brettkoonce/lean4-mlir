# Audit fixes — 2026-12-20

The second audit's findings (`planning/paper_parity_reruns.md` section 2a), each confirmed against
the reference source before it was changed: timm 1.0.28 and torchvision 0.29 in `.venv-timm`,
tf-models' `augment.py` and `input_reader.py`. Built on `607e79dc`.

## What changed

- **`pilUint8`** (RSB, DeiT, ConvNeXt): PIL's 8-bit pixels. The resized train crop and the resized
  eval image are rounded and clipped, the eval centre crop's offset is torchvision's
  `int(round((side - size) / 2))`, and Posterize at 0 bits is a black image.
- **`fileShuffleTf`** (MobileNetV4's paper tier): tf-models' train order — the file list
  reshuffled each pass, `cycle_length` 10, a 10,000-record buffer. The producers are its input
  pipelines, each taking every W-th file of the pass. A pass's order is drawn from (seed, pass),
  and the JAX stream starts at the resumed epoch.
- **`augFillReflect`** (MobileNetV4's paper tier): geometric RandAugment ops read past the border
  by reflection, tf-models' default since 2023, where the grey 128 was.
- **DeiT-Ti patch-embed bias** on PyTorch's `Conv2d` default on both paths, as S and B.
- `scripts/gates/repeated_aug_gate.py`: its control knew only the pre-permutation loader and
  exited on every current shim; it now adds the shuffle after the permuted read.

Every other net's generated trainer is byte-identical (`regen_jax_generated.sh check`).

## Gates

- `crop_sampler_gate.out`: `scripts/gates/crop_sampler_gate.py`, parts 1–4 as before and the new
  part 5 — eval offsets against torchvision's `center_crop` on 36 cases a shim, whole grey levels,
  the rounding placed before RandAugment, the rounded resize's mean error against PIL's (0.003),
  Posterize 0–4 bits against `ImageOps.posterize`; four controls red (floored offset, unrounded
  eval image, truncated resize at −0.499, TF's clamped shift).
- `file_shuffle_gate.out`: `scripts/gates/file_shuffle_gate.py`, all checks pass.
- `epoch_perm_gate.py --timm --real`, `ra_deal_gate.py --timm --real`, `repeated_aug_gate.py`,
  `mixup_gate.py`, `aug_bicubic_pil_check.py`, `aa_v0_tf_check.py`, `shim_wiring_gate.py --break`: pass.
- All 44 `scripts/jobs/*-4gpu.conf` pass `DRY_RUN=1 scripts/supervise.sh`; the flagged confs now
  also refuse a shim without `pilUint8`, and the MobileNetV4 confs one without the reflection or
  the file shuffle.

## Step time, ares (4 × RTX 4060 Ti)

Verified (`run.sh`, `verified/`), ms per record:

| conf | now | before |
|---|---|---|
| `mnv4-full-4gpu` (512-row records) | 208 | no like-for-like figure |
| `vit-default-emabf16-4gpu` (1,024) | 667 | 640 (`runs/2026-12-20-epoch-shuffle/`) |
| `cnx-default-emabf16-4gpu` (256) | 235 | 228 |

JAX (`run_jax.sh`, `jax/`), 200 optimizer steps, no OOM, no NaN, ms per step:

| trainer | now | before |
|---|---|---|
| `mobilenet_v4_imagenet_full` | 2,550 | no like-for-like figure |
| `vit_tiny_imagenet` | 584 | 556 (`jax_after_restart/`) |

The two slower figures are not the change. Those smokes shared the box with gate runs, and a
back-to-back A/B of the `607e79dc` DeiT-Ti JAX trainer against the new one, twice each on an idle
box, reads 562 / 559 and 565 / 564 ms per step at step 200 (old / new).

## The restart change, re-smoked (`jax_after_restart/`)

The four JAX trainers of `runs/2026-12-20-epoch-shuffle/` again, on the committed `607e79dc`
trainers and with nothing else on the box, 200 steps each, no OOM, no NaN:

| trainer | ms per step |
|---|---|
| `convnext_tiny_imagenet_full` | 2,645 |
| `vit_tiny_imagenet` | 556 |
| `resnet50_imagenet_rsbfaithful` | 755 |
| `resnet50_imagenet_a2accum` | 1,434 |
