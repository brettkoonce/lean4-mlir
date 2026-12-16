# ResNet-50 RSB-A2 / ImageNet-1k, VERIFIED path, 300 epochs — rented 4× RTX 5080 box, 2026-11-15 → 11-17

**✅ 79.79 % top-1 / 94.61 % top-5** (39,897 of 50,000; 95 % CI 79.44–80.14), against RSB-A2's published
79.8 and the JAX run on the same box at 79.42 / 94.32 (`../2026-11-17-r50-a2-jax-300ep/`).

* conf `scripts/jobs/r50-a2-bf16-4gpu.conf` (effective batch 2048 as 4 accumulated micro-batches of
  4 × 128, LAMB 5e-3 with BCE-with-logits, 5-epoch warmup then per-epoch cosine, no EMA), render
  `resnet50in_lambaccdp4x128wxclipdropbcebf16`, exe `resnet50-imagenet-verified`
* Mixup/CutMix drawn once per 256 rows (`SHIM_MIX_CHUNK=256`), 8 shim producers pinned to their own cores
* built from `perf/verified-multicard-step` at 1294d9eb, before it landed on main
* the box: 4× RTX 5080, EPYC 7K62 (96 threads)
* six launches on 11-15, each resumed from the epoch checkpoint, no NaN: paused at e11 and e43 while
  the same cards ran step-time probes, and relaunched at e70, e78 and e79 that evening; one launch from
  e79 to ✅ 05:33 UTC 11-17. 46.5 h wall-clock, ~9.3 min an epoch with the streamed eval every epoch.
  `queue.log` has the timeline

## Curve (in-training eval, all 50,000 val images)

| epoch | 50 | 100 | 150 | 200 | 250 | 290 | 295 | 300 |
|---|---|---|---|---|---|---|---|---|
| verified | 58.79 | 63.68 | 69.59 | 75.24 | 78.96 | 79.80 | 79.78 | 79.79 |
| JAX | 54.04 | 64.13 | 69.41 | 74.96 | 78.52 | 79.40 | 79.43 | 79.42 |

## Paired test (`scripts/demos/mcnemar.py`, the e300 bitmap against the JAX e300 re-score)

| against | discordant | McNemar exact p |
|---|---|---|
| JAX e300 (79.42) | 3,728 (1,957 verified only / 1,771 JAX only) | 0.0024 |

`mcnemar_vs_jax.txt`. Both bitmaps reproduce their logs' counts exactly (39,897 and 39,711). The JAX
bitmap comes from `../2026-11-17-r50-a2-jax-300ep/rescore.sh`.

## Reading

* The verified run lands on the paper's number. It finishes 186 images (0.37 points) above the JAX run,
  and paired on the same 50,000 images that gap is significant (p = 0.0024).
* The two did not draw Mixup/CutMix alike: verified once per 256 rows, JAX once per 2,048-row
  optimizer step. So this is a difference between these two runs, not a like-for-like comparison of
  the two paths, and one pair cannot say how much of it the draw accounts for.

## Not here

* The per-image top-1 bitmaps (every epoch) and the final checkpoint are kept off-tree with the run's
  archive.
