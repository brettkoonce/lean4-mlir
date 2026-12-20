# Recipe fixes of 2026-12-19: the checks behind them — ares (4× RTX 4060 Ti)

The commit this directory lands with moves five recipe items to what the reference code does: the
Mixup/CutMix draw per official per-GPU batch, DeiT's one-epoch schedule lag and live-weight scoring,
MobileNetV4's RandAugment translate constant, timm's ten cooldown epochs on the RSB tiers, and
PyTorch's `nn.Linear` default on the RSB classifier. Three sets of checks.

## ViT-B from scratch with the schedule lag, plain bf16 (`lag/`)

Twelve epochs of the verified ViT-B trainer, variant `emaaccdp2x128x4wxdropeps0000001smxerfbf16` (no f32
query/key path), with the rate trailing the epoch by one. Run from a binary that took the lag from an
environment knob (`LEAN_MLIR_SCHED_LAG=1`, `run.sh`); the committed driver passes `schedLagEpochs := 1`
instead and the knob is gone. Validation here scores the EMA shadow, not the live weights.

| epoch | train loss | rate | val top-1 /50,000 | block-0 max abs attention score |
|---|---|---|---|---|
| 1 | 6.9339 | 0.000001 | 51 | |
| 2 | 6.8801 | 0.000001 | 56 | |
| 3 | 6.7606 | 0.000201 | 45 | 59 |
| 4 | 6.5748 | 0.000401 | 209 | 115 |
| 5 | 6.5230 | 0.000600 | 344 | 552 |
| 6 | 6.6492 | 0.000800 | 521 | 3,873 |
| 7 | 6.7090 | 0.000999 | 691 | 8,748 |
| 8 | 6.6800 | 0.000999 | 700 | 10,139 |
| 9 | 6.5896 | 0.000999 | 797 | 10,186 |
| 10 | 6.4680 | 0.000998 | 814 | 8,976 |
| 11 | 6.3635 | 0.000998 | 809 | 7,919 |
| 12 | 6.2951 | 0.000997 | 851 | |

The run without the lag sat near 6.75 at epoch 10 (`runs/2026-12-17-vitb-qkf32-fix/`); this one peaks at
epoch 7 and falls after. The scores still grow to about 10,000 and then shrink, as they do in that
directory's `verified_qk` run under the same probe (`score_probe.out`: 9,424 at epoch 8, 8,824 at epoch 11).
One run: it shows the plain bf16 recipe can leave the plateau with the lag, not that it always does.
`score_probe.py` is an f32 evaluation forward over 16 validation rows; the 2026-12-17 figures came from a
different probe (training forward, saved drop masks), so compare within `score_probe.out` only. The epoch-12
weights were not probed.

## Draws, CPU (`draws/`)

`mixtest.py` is `runs/2026-12-17-mixup-chunk-tests/draws/mixtest.py` made to read a trainer without
gradient accumulation and a 160-pixel one. Every pair passes every check at the new draw sizes:

| pair | rows a draw | checks | Mixup λ, two-sample KS p | CutMix kept area, KS p |
|---|---|---|---|---|
| RSB-A3 (`a3.log`) | 512 | 17 | 0.135 | 0.968 |
| RSB-A2 (`a2.log`) | 512 | 17 | 0.135 | 0.322 |
| RSB-A1 (`a1.log`) | 512 | 17 | 0.239 | 0.322 |
| ConvNeXt-T, S, B (`cnxt.log`, `cnxs.log`, `cnxb.log`) | 128 | 18 | 0.059 | 0.642 |
| DeiT-Ti, S (`vitt.log`, `vits.log`) | 256 | 18 | 0.241 | 0.322 |
| DeiT-B, bf16 and `qkf32` (`vitb.log`, `vitbq.log`) | 64 | 18 | 0.187 | 0.258 |

## On the cards (`smoke/`)

`run.sh`: 200 optimizer steps each of five JAX trainers. `run2.sh`: the ViT-B one again, then one epoch
each of three verified trainers under their conf's environment on a scratch checkpoint tag.

| trainer | ran | loss | step time |
|---|---|---|---|
| JAX ConvNeXt-T, 32 draws a step | 200 steps | 6.8651 | 3,297 ms |
| JAX DeiT-Ti | 200 steps | 6.9453 | 516 ms |
| JAX RSB-A3 | 200 steps | 0.5699 | 855 ms |
| JAX MobileNetV4 | 200 steps | 6.7131 | 2,568 ms |
| JAX ViT-B `qkf32`, 16 draws a step | 200 steps | 6.9531 | 1,752 ms |
| verified RSB-A3 | epoch 1 | 0.4817, 48 /50,000 | |
| verified DeiT-Ti | epoch 1 | 6.9273, 74 /50,000 | |
| verified ConvNeXt-T | epoch 1 | 6.8930, 73 /50,000 | |

No NaN. The ViT-B trainer died `RESOURCE_EXHAUSTED` in `run.sh`, which left out its conf's
`XLA_PYTHON_CLIENT_MEM_FRACTION=0.97`; `run2.sh` sets it and the log kept is that one. Step times are
averages over the first 200 steps, warm-up included.

RSB-A3 starts more slowly than the landed runs on both paths: verified epoch-1 loss 0.4817 against 0.3738
(`runs/2026-10-12-r50-a3-rsb-bf16/`), JAX 0.5699 at step 200 against 0.4875
(`runs/2026-11-06-r50-a3mix8-jax/`). Not isolated to one change; the classifier init is the likely one
(half the weight range and a non-zero bias under LAMB's per-layer step), untested.

## Repeated-augmentation deal (`ra/`), 2026-12-20

After the commit above: an image's three copies go to three different per-GPU chunks of one step, as
timm's `RepeatAugSampler` deals them (`TrainConfig.repeatedAugReplicas`, the shim's `SHIM_RA_REPLICAS` /
`SHIM_RA_CHUNK`). `ra_deal_gate.out` is `scripts/gates/ra_deal_gate.py --timm --real`: every row at the
sampler's position for each loader layout, the adjacent loader as the red control, timm's own sampler at 4
and 16 ranks, and four producer processes on the real split.

Step time of the verified trainers under it (`run.sh`, a scratch checkpoint tag), every producer now
reading the whole stream and decoding its own rows:

| trainer | producers | ms a record | steps timed | before |
|---|---|---|---|---|
| RSB-A2 `r50-a2-bf16-4gpu` | 8 | 439 | 300-900 | 474 median (conf) |
| DeiT-Ti `vit-default-emabf16-4gpu` | 4 | 742 | 200-500 | 638 median, 803 p90 (conf) |
| DeiT-B `vitb-default-qkf32-4gpu` | 4 | 984 | 200-500 | about 1,026 from the conf's 42.8 min an epoch |

The DeiT-Ti figure was taken while repo gates ran on the same CPUs and is not a clean comparison.
