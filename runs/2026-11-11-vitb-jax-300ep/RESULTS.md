# ViT-B (DeiT-B) / ImageNet-1k, JAX REFERENCE path, 300 epochs — ares (4× RTX 4060 Ti), 2026-11-11 → 11-18

**✅ 81.84 % top-1 / 95.79 % top-5** (EMA, 40,920 of 50,000), against DeiT-B's published 81.8 / 95.6.

* conf `scripts/jobs/vitb-accum-jax-4gpu.conf` (`vitBImagenetConfigAccum`: effective batch 1024 as
  GRAD_ACCUM 2 micro-batches of 4 × 128, AdamW 1e-3, timm's per-epoch cosine, no clip, EMA 0.99996
  from step 0, eval forward in f32), trainer `generated_vit_b_imagenet_accum.py`, under
  `XLA_PYTHON_CLIENT_MEM_FRACTION=0.97`
* launched from the `lean4-jax-mlir` checkout (`launch.sh`); the trainer that ran differs from this
  tree's `jax/generated/generated_vit_b_imagenet_accum.py` only by the opt-in
  `LEAN_MLIR_FEED_WORKERS` block (18d21f68), inert when unset
* two launches, no faults, no NaN: 17:19 UTC 11-11 → stopped at the e126 checkpoint 11-14 17:16 to
  move the box → resumed 18:25 from `e126.state.npz` → ✅ 21:05 UTC 11-18. ~34.5 min an epoch
  (~2,030 s train + ~39 s f32 eval), ~172 h of training. `queue.log` has the timeline;
  `aborted_first_start/` is a start stopped on the user's word before any checkpoint (11-11 16:59).

## Curve (EMA, in-training eval, all 50,000 val images)

| epoch | 50 | 100 | 150 | 200 | 250 | 290 | 295 | 300 |
|---|---|---|---|---|---|---|---|---|
| top-1 | 35.78 | 72.34 | 77.68 | 80.21 | 81.64 | 81.89 | 81.87 | 81.84 |

## Re-score, all 50,000 val images (`jax/scripts/eval_full50k.py`, f32, PROTOCOL=train, BATCH=200)

| weights | top-1 | top-5 | bitmap |
|---|---|---|---|
| EMA e300 | **81.84** (40,920 — the trainer's own count) | 95.79 | `bitmaps/vitb_jax_e300_f32_ema.bin` |

`rescore_f32_ema.log`. Re-scored 2026-12-13.

⚠ **Only the EMA weights at e300 survive.** The trainer wrote `_e300.state.npz` and the final
`.state.npz` (`attempt.log`'s last lines), but by 2026-12-13 `~/vit_b_jax_2611/` held only
`_e299.state.npz` and the `.bin` weight files (e100/150/200/250/299 and the final) — removed in a
disk cleanup, not by `prune.sh`, which keeps every 50th epoch. The final `vit_b_imagenet_accum.bin` is
`params_to_file(ema_params)`, so the re-score reads its weights with `PARAMS_BIN=` and takes only the
layout from `_e299.state.npz`; its count matching the trainer's 40,920 is the check that the file is the
e300 EMA. The e300 live weights are gone, so there is no EMA-vs-live pairing at e300 (ViT-S had one,
p = 0.58); `_e299.state.npz` still has both at e299.

## Reading

* +0.04 over DeiT-B's 81.8 (top-5 +0.19): with ViT-Ti (72.31) and ViT-S (79.95), all three DeiT
  widths land on their papers on the JAX path.
* The peak is e290's 81.89; the last ten epochs move inside ±0.03.
* Its verified peer runs on a rented 4-card box (`vitb-default-emabf16-4gpu`, which writes a bitmap
  every epoch); the pairing is that run's e300 bitmap against `bitmaps/vitb_jax_e300_f32_ema.bin` with
  `scripts/demos/mcnemar.py`. Bitmaps are gitignored (`runs/**/*.bin`); this one is 50,000 bytes,
  40,920 set.
