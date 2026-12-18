# Per-chunk Mixup/CutMix (db6277a1, bda837d8): the JAX draw against the verified shim's — ares, 2026-12-17

Two checks that the JAX references' `_mix_chunked` and the verified path's shim `_mix` now draw alike.

## Draws, CPU (`draws/`)

`mixtest.py <jax trainer> <shim> <shim chunk rows or 0> <shim record rows> [N]` imports both and compares
them on the same batches; `shimlam.py` re-draws the shim under other seeds. All four pairs pass every check:

| pair | checks | CutMix share JAX / shim | Mixup λ, two-sample KS p | CutMix kept area, KS p |
|---|---|---|---|---|
| RSB-A2 (`a2.log`) | 18 | 0.4965 / 0.4969 | 0.099 | 0.164 |
| RSB-A1 (`a1.log`) | 18 | 0.4965 / 0.4969 | 0.452 | 0.156 |
| ConvNeXt-S (`cnxs.log`) | 17 | 0.4918 / 0.4934 | 0.025 | 0.392 |
| ConvNeXt-B (`cnxb.log`) | 17 | 0.4918 / 0.4934 | 0.025 | 0.392 |

Structural checks, each path: one λ and one coin per 256-row chunk, the mirror partner inside the chunk,
targets summing to 1, pixel weights matching target weights, chunks differing, the chunks tiling the
micro-batch. A1 and ConvNeXt fold label smoothing 0.1 into the mixed target; the test un-smooths before
comparing. The ConvNeXt λ p of 0.025 is the weakest number here: the shim's seed-42 Mixup mean is 0.515, and
under seeds 7, 1234 and 99 (`shimlam.py`, output not saved) it is clean, so it is read as fluctuation.

## Three epochs on the cards (`smoke/`)

| trainer | loss e1, e2, e3 | val top-1 /50,000 e1, e2, e3 | train time an epoch |
|---|---|---|---|
| `generated_resnet50_imagenet_a2accum.py` | 0.3830, 0.0134, 0.0100 | 40, 1,036, 2,290 | 857 s |
| `generated_resnet50_imagenet_a1.py` | 0.3831, 0.0135, 0.0101 | 42, 1,055, 2,160 | 856 s |

No OOM, no NaN. The November A2 runs before the change read 0.3831, 0.0134, 0.0099 (JAX) and 0.3724, 0.0132,
0.0100 (verified) over the same three epochs. The ConvNeXt trainers were smoked in
`../2026-12-13-jax-cnx-mix16-smoke/`. Checkpoints stay off-tree.
