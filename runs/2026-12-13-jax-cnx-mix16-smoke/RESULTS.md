# ConvNeXt-S/B JAX, per-chunk Mixup/CutMix (`mixChunks := 16`, 977abef9) — GPU smoke, ares (4× RTX 4060 Ti), 2026-12-13

On branch `jax/cnx-sb-mix16` (977abef9), jax 0.11.0, `jax/.lake/build` in sync. The trainers run directly under
`timeout` (`queue.sh`, `queue2.sh`), no `LEAN_MLIR_PARAMS_OUT`, so no checkpoint; `gpu_*.csv` every 5 s; windows
by `../2026-10-07-d17-reprobe/winrate.py` over the trainer's 100-step lines.

| net | env | ms / 4096-row step, mix16 | per-step draw (before) | OOM |
|---|---|---|---|---|
| ConvNeXt-S | default arena | **3,765** (3,762–3,782, steps 100→400, `cnxs_mix16_30m.log`) | 3,954 (`../2026-12-13-jax-a1-feed-cnxs-smoke/`) | none |
| ConvNeXt-B | `XLA_PYTHON_CLIENT_MEM_FRACTION=0.97` | **5,516** (steps 100→200, `cnxb_mix16.log`) | 5.63 s (`../2026-10-12-cnxb-jax-smoke/`) | none |

Computing both mixes on every 256-row chunk costs nothing measurable, and ConvNeXt-B's training step fits at
0.97. The first 15-min S window (`cnxs_mix16.log`) had only one log line, step 100 at a 5,473 ms average that
includes the first run's compile of the new step (the compile cache was cold for it); the 30-min rerun, warm,
read 4,040 at the same point. Not exercised: the every-5th-epoch f32 validation, which mix16 does not touch.
