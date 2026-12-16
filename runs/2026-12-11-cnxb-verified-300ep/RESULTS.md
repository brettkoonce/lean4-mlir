# ConvNeXt-B / ImageNet-1k, VERIFIED path, 300 epochs — rented 8× RTX 5080 box (4 cards), 2026-12-11 → 12-15

**✅ 83.81 % top-1 / 96.70 % top-5** (EMA, 41,907 of 50,000; 95 % CI 83.49–84.13), against ConvNeXt-B's
published 83.8.

* conf `scripts/jobs/cnxb-default-emabf16-4gpu.conf` (effective batch 4096 as 16 accumulated
  micro-batches of 4 × 64, AdamW 4e-3, 20-epoch warmup then cosine, EMA 0.9999 from step 0), render
  `convnextbin_emaaccdp16xcycwxdroperfbf16` (one gradient exchange per accumulation cycle), exe
  `convnext-b-imagenet-verified`
* built from main at 4cf76ae4; `LEAN_MLIR_MEM_FRACTION=0.93` (the 16 GB Blackwell cards need the room;
  0.97 hangs NCCL there), `SHIM_WORKERS=8` (8 shim producers)
* the box: 8× RTX 5080 on 2× EPYC 7452; this job on cards 4–7 and one socket's cores, with the
  ConvNeXt-S run (`../2026-12-11-cnxs-verified-300ep/`) on the other four cards at the same time
* two launches, no NaN: 05:17 UTC 12-11 → relaunched at the e66 checkpoint 04:10 12-12, after one
  19-hour-old loader went slow and gated the round-robin read (20 → 32 min an epoch); from there one
  producer is replaced every 5 epochs (`LEAN_MLIR_SHIM_RESPAWN_EPOCHS=5`, the conf ships 10) →
  ✅ 08:37 UTC 12-15. 99.3 h wall-clock, ~20 min an epoch with the streamed eval every 5 epochs

## Curve (EMA, in-training eval, all 50,000 val images)

| epoch | 50 | 100 | 150 | 200 | 250 | 290 | 295 | 300 |
|---|---|---|---|---|---|---|---|---|
| top-1 | 23.40 | 76.24 | 80.56 | 82.26 | 83.45 | 83.83 | 83.82 | 83.81 |
| top-5 | 47.15 | 93.38 | 95.55 | 96.31 | 96.67 | 96.72 | 96.71 | 96.70 |

The best scored epoch is e280 at 83.84; the headline is e300. The shadow starts at the weights with a
constant decay, so the scored accuracy stays near zero for the first ~40 epochs.

## Not here

* No JAX peer yet, so no paired test. The per-image top-1 bitmaps (every scored epoch) and the final
  checkpoint are kept off-tree with the run's archive.
