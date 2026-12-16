# ConvNeXt-S / ImageNet-1k, VERIFIED path, 300 epochs — rented 8× RTX 5080 box (4 cards), 2026-12-11 → 12-14

**✅ 83.12 % top-1 / 96.44 % top-5** (EMA, 41,562 of 50,000; 95 % CI 82.79–83.45), against ConvNeXt-S's
published 83.1.

* conf `scripts/jobs/cnxs-default-emabf16-4gpu.conf` (effective batch 4096 as 16 accumulated
  micro-batches of 4 × 64, AdamW 4e-3, 20-epoch warmup then cosine, EMA 0.9999 from step 0), render
  `convnextsin_emaaccdp16xcycwxdroperfbf16` (one gradient exchange per accumulation cycle), exe
  `convnext-s-imagenet-verified`
* built from main at 4cf76ae4; `LEAN_MLIR_MEM_FRACTION=0.93` (the 16 GB Blackwell cards need the room;
  0.97 hangs NCCL there), 4 shim producers, the conf's loader settings
* the box: 8× RTX 5080 on 2× EPYC 7452; this job on cards 0–3 and one socket's cores, with the
  ConvNeXt-B run (`../2026-12-11-cnxb-verified-300ep/`) on the other four cards at the same time
* two launches, no faults, no NaN: 05:17 UTC 12-11 → stopped at the e63 checkpoint 23:15 for a
  loader probe → resumed 23:34 → ✅ 21:02 UTC 12-14. 87.8 h wall-clock, ~17.5 min an epoch with the
  streamed eval every 5 epochs

## Curve (EMA, in-training eval, all 50,000 val images)

| epoch | 50 | 100 | 150 | 200 | 250 | 290 | 295 | 300 |
|---|---|---|---|---|---|---|---|---|
| top-1 | 11.32 | 74.34 | 79.37 | 81.34 | 82.65 | 83.05 | 83.11 | 83.12 |
| top-5 | 28.22 | 92.29 | 94.95 | 95.84 | 96.31 | 96.42 | 96.43 | 96.44 |

The shadow starts at the weights with a constant decay, so the scored accuracy stays near zero for the
first ~40 epochs.

## Not here

* No JAX peer yet, so no paired test. The per-image top-1 bitmaps (every scored epoch) and the final
  checkpoint are kept off-tree with the run's archive.
