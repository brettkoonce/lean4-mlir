# ViT-B stall: bf16 attention scores, and the `qkf32` fix — ares (4× RTX 4060 Ti), 2026-12-17/18

The verified ViT-B run (`emaaccdp2x128x4wxdropeps0000001smxerfbf16`) sat at loss ~6.75 in the cloud.
`../2026-12-17-vitb-verified-stall-repro/` reproduces the first five epochs on ares. Every run below starts
from that cloud run's epoch-3 state and runs epochs 4–11; nothing here was run from scratch with the fix.
The fix itself is df7b9ec3. Checkpoints stay off-tree.

## Train loss, epochs 4–11

| epoch | JAX bf16 `accum` (control) | JAX `accum-qkf32` | verified, q/k dots f32 | verified, all attention dots f32 |
|---|---|---|---|---|
| 4  | 6.5531 | 6.5586 | 6.5465 | 6.5397 |
| 5  | 6.6769 | 6.6822 | 6.6750 | 6.6550 |
| 6  | 6.7242 | 6.7297 | 6.7329 | 6.7104 |
| 7  | 6.7342 | 6.6789 | 6.7104 | 6.6834 |
| 8  | 6.6958 | 6.6452 | 6.6764 | 6.6660 |
| 9  | 6.7531 | 6.6102 | 6.6407 | 6.6091 |
| 10 | 6.7618 | 6.6073 | 6.5845 | 6.5310 |
| 11 | 6.7648 | 6.5454 | 6.4971 | 6.4251 |
| val top-1 /50,000 at e10 | 751 | 936 | 871 | 968 |
| val top-1 /50,000 at e11 | — | — | 1,038 | 1,072 |
| train time an epoch | 2,034 s | 2,171 s | ~42.8 min | ~47.5 min |
| log | `jax_bf16_control/full.log` | `jax_qkf32/full.log` | `verified_qk/full.log` | `verified_f32attn/full.log` |

The JAX bf16 trainer stalls from the same state the verified run stalled from, so the stall is the recipe's
precision, not the verified path; the 81.84 JAX run (`../2026-11-11-vitb-jax-300ep/`) took a trajectory that
survived it. With the query/key path in f32 both paths leave the plateau. No NaN in any of the four logs. The
verified epoch times are from the gaps in `snap.log` (the bf16 render runs ~37.4 min).

## What each run is

- `jax_bf16_control/` — `generated_vit_b_imagenet_accum.py` as shipped, resumed from the cloud e3 state
  (`blob2state.py` in `tie/` makes the `.state.npz`). `keep.sh` kept each epoch's state.
- `jax_qkf32/` — the emitted `generated_vit_b_imagenet_accumqkf32.py` of df7b9ec3 (4 × 256), same state.
- `verified_qk/` — the shipped train step with the 504 query/key dots moved to f32 **by hand**
  (`patch_qk.py`), dropped into a scratch checkout under the shipped name, which is why the log names the
  `smxerfbf16` variant. The emitted `…smxqkf32erfbf16` render of df7b9ec3 was not trained: it has the
  hand-patched file's dot counts (528 bf16-result, 555 f32-result) and its gradient at the epoch-5 weights
  matches it at cosine 0.99998.
- `verified_f32attn/` — the same, with every attention dot in f32 (`patch_f32attn.py`); the first test,
  wider than needed.
- `jax_qkf32_memory/` — why the JAX recipe is 4 × 256. `fresh.log`: `accum-qkf32` at 512 × 2 fails at
  `XLA_PYTHON_CLIENT_MEM_FRACTION=0.97` asking for 12.24 GiB. `plat_*.log`: an allocator probe of both
  trainers at 512 × 2, where the failed request names the step's size — 8.71 GiB for `accum`, 12.24 GiB with
  q/k in f32. `fresh4.log`: the 4 × 256 recipe from scratch, no OOM (its 2,102 / 1,919 ms averages include
  warm-up).
- `tie/` — the scratch scripts behind the gradient and score probes, as they were; not a maintained tool.

## Read in-session, output not saved

These came from the `tie/` scripts and were not written to a log:

- Block-0 max |attention score| in the JAX bf16 control: 647 (e4), 3,753 (e5), 6,394 (e6), 13,250 (e8),
  22,027 (e10), 22,543 (e11). In `verified_qk`: 6,523 (e6), 8,956 (e8), 8,839 (e10), 8,646 (e11).
- Gradient cosine against JAX f32 at the repro's epoch-5 weights (whole / embed / block 0 / block 1):
  shipped bf16 0.18 / 0.12 / 0.19 / 0.44; q/k dots f32 by hand 0.7310 / 0.6589 / 0.8674 / 0.9076; emitted
  `qkf32` 0.7313 / 0.6591 / 0.8677 / 0.9080; all attention f32 0.5886 / 0.5003 / 0.7729 / 0.9770. f32
  against f64 is itself only ~0.89 at these weights.
