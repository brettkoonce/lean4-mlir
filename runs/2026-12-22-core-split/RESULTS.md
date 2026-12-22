# Step-time probes of the ten rerun pairs, and the core split — 2026-12-21/22

Short timed runs of every rerun conf on main at 6778385d: ares (4× RTX 4060 Ti, Threadripper PRO
5955WX, 16 cores / 32 threads) and mars (4× RTX 3060, Xeon w5-2455X, 12 cores / 24 threads). No
run's checkpoint was read or written. Logs and the probe scripts are in `ares/` and `mars/`.

## 1. Both paths on ares, shipped settings

Images a second at steady state. Verified: 160 timed steps, real data and `LEAN_MLIR_BENCH_SYNTH=1`.
JAX: the rate between optimizer steps 100 and 200.

| net | JAX | verified | verified, synthetic data | verified time against JAX | verified card use |
|---|---|---|---|---|---|
| ConvNeXt-T | 1,631 | 1,058 | 1,219 | +54% | 80% |
| RSB-A3 | 2,964 | 2,073 | 2,286 | +43% | 86% |
| RSB-A1 | 1,538 | 1,148 | 1,320 | +34% | 81% |
| RSB-A2 | 1,536 | 1,145 | 1,323 | +34% | 83% |
| ConvNeXt-S | 1,121 | 874 | 952 | +28% | 83% |
| ConvNeXt-B | 772 | 602 | 667 | +28% | 88% |
| DeiT-Ti | 1,918 | 1,547 | 3,556 | +24% | 39% |
| DeiT-B | 602 | 516 | 516 | +17% | 97% |
| DeiT-S | 1,693 | 1,542 | 1,571 | +10% | 85% |
| MobileNetV4 | 1,662 | 2,415 | 2,349 | −31% | 73% |

JAX held the cards at 97–100% except on DeiT-Ti (about 50%).

## 2. What the loader costs RSB-A1, and why

The trainer never waits for a batch (`LEAN_MLIR_PROBE_DUMP`: 0 ms in `IO.wait` on every step), and
the box is 48% idle. The step itself is slower while the producers run: the 294 MB upload takes
42 ms against 15, and launch, device and read-back each gain a few. Producer count does not move
it (4 / 8 / 12 / 16: 453 / 447 / 448 / 420 ms), nor does a 1 MB pipe (438).

Confining the trainer to its own cores does:

| RSB-A1, ares | ms a micro-step |
|---|---|
| shipped | 446 (450 over 500 steps) |
| trainer on 4 cores, producers on 12 | 388 (389 over 500 steps) |
| trainer on 2 cores, producers on 14 | 393 (392 over 500 steps) |
| synthetic data | 388 |

## 3. The split, every verified conf

ares, 160 timed steps, trainer on 4 cores (DeiT-Ti on 2); a 500-step run where one was made.

| net | shipped | split | 500 steps: shipped → split | set |
|---|---|---|---|---|
| RSB-A1 | 446 | 388 | 450 → 389 | 4 |
| RSB-A2 | 447 | 389 | | 4 |
| RSB-A3 | 247 | 225 | 245 → 226 | 4 |
| ConvNeXt-T | 242 | 220 | 237 → 217 | 4 |
| ConvNeXt-B | 425 | 400 | — → 408 mean | 4 |
| ConvNeXt-S | 293 | 294 | | off |
| DeiT-B | 993 | 995 | | off |
| MobileNetV4 | 212 | 217 | | off |
| DeiT-S | 664 | 692 | | off |
| DeiT-Ti | 662 | 559 | 631 → 662 mean (16 producers) | off |

DeiT-Ti is limited by the CPU (2% idle). Over 160 steps 16 producers with 2 cores reserved read a
median 398 ms; over 500 the mean is 662 against the shipped 631 — the short figure was the
producers' start-up stock. Its conf is unchanged.

mars, through `CORE_SPLIT` itself: RSB-A2 463 → 425 (2) → 416 (3); ConvNeXt-T 235 → 226 → 219;
RSB-A3 265 → 265 → 256 → 256 (4). Peak 9.4 GB a card on every net tried.

## 4. A loader that cannot start on a new box

Every generated shim built its TFRecord offset index with `struct.unpack` and did not import
`struct`. The index is cached under `~/.cache/lean_mlir`, so a box that had run a JAX trainer (which
does import it) never saw this; on mars the first verified probes died with `NameError` until a JAX
probe wrote the cache. Fixed in `Jax/Codegen.lean`; 36 shims change by that one line.
