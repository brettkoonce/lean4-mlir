# ResNet-50 RSB-A2 / ImageNet-1k, JAX REFERENCE path, 300 epochs — rented 4× RTX 5080 box, 2026-11-17 → 11-18

**✅ 79.42 % top-1 / 94.32 % top-5** (39,711 of 50,000), against RSB-A2's published 79.8 and the verified
run on the same box at 79.79 / 94.61 (`../2026-11-15-r50-a2-verified-300ep/`).

⚠ **Mixup/CutMix was drawn once per 2,048-row optimizer step.** The verified peer draws once per 256
rows, and the reference recipe draws per loader batch. The trainer that ran predates the chunked draw
(`mixChunks := 8`), so this run is not the like-for-like peer of the verified one.

* conf `scripts/jobs/r50-a2accum-jax-4gpu.conf` (effective batch 2048 as GRAD_ACCUM 4 micro-batches of
  4 × 128, LAMB 5e-3 with BCE-with-logits, 5-epoch warmup then per-epoch cosine, no EMA), trainer
  `generated_resnet50_imagenet_a2accum.py` as emitted at 8edc0db7
* fed by 8 pinned shim producer processes (`LEAN_MLIR_FEED_WORKERS=8`, producers' Mixup off, the
  trainer mixes): one tf.data process cannot keep these cards busy on this net
* the box: 4× RTX 5080, EPYC 7K62 (96 threads), right after the verified run finished on it
* three launches, no NaN: 05:34 UTC 11-17 → resumed from the full train state at e59 (13:02) and at
  e115 (23:32) → ✅ 21:35 UTC 11-18. 40.0 h wall-clock, ~408 s train + ~20 s eval an epoch.
  `queue.log` has the launch command

## Curve (in-training eval, all 50,000 val images)

| epoch | 50 | 100 | 150 | 200 | 250 | 290 | 295 | 300 |
|---|---|---|---|---|---|---|---|---|
| top-1 | 54.04 | 64.13 | 69.41 | 74.96 | 78.52 | 79.40 | 79.43 | 79.42 |

## Re-score and paired test

`rescore.sh` scores the e300 weights over all 50,000 images through an f32 forward and writes the
per-image bitmap the run did not dump: 39,711, the trainer's own count (`rescore_f32.log`). Paired
against the verified run's e300 bitmap: 3,728 discordant (1,771 JAX only / 1,957 verified only),
McNemar exact p = 0.0024 — see `../2026-11-15-r50-a2-verified-300ep/mcnemar_vs_jax.txt`. With the
draws mismatched, that is a difference between these two runs, not between the two paths.

## Not here

* The e300 weights, the full train state and the bitmap are kept off-tree with the run's archive.
* Whether to rerun this side with the chunked draw, or keep it with the mismatch disclosed, is open.
