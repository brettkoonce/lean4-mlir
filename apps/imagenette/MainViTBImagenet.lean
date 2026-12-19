module

public import LeanMlir.Verified.NetsCore
public import LeanMlir.Verified.Train

@[expose] public section

/-! # `vit-b-imagenet-verified` — ViT-**Base** (DeiT-B) on full ImageNet-1k, verified → XLA

The third width off one renderer, and the widest. ViT-B is ViT-Ti widened twice over:
`D = 768 = 12 heads × 64` against Small's `384 = 6 × 64` and Tiny's `192 = 3 × 64`, MLP 3072
against 1536 and 768, and everything else identical — same depth 12, same 16×16 patch grid, same
block structure, same drop-path ramp. 86,567,656 parameters — DeiT-B's published 86.57M — in the
SAME 200 tensors as Ti and S.

**The proof side needs nothing per width.** `Proofs.vitForwardKVHasVJP` is
`∀ heads d_head mlpDim k`, and it is a GLOBAL `HasVJP` rather than the pointwise `_at` form the
relu-family nets carry, because GELU/softmax/LayerNorm have no kink. The same theorem covers Tiny,
Small and Base at different arguments. The width lives in the RENDERER: `ViTRenderB.lean` threads a
`VitDims` record as a trailing defaulted parameter, so one renderer serves all three sizes. Every
ViT-Tiny artifact re-renders byte-identical, which is the gate that says the parameterisation is
inert.

**GLOBAL 512 FITS ON FOUR CARDS WITHOUT GRADIENT ACCUMULATION** (`runs/2026-08-27-vitb-global512/`;
the recipe before 2026-10-11). DeiT-B's own batch is 1024, which the pair render below reaches
as two accumulated micro-batches of 4 × 128.

The default arena is NOT what "the BFC allocator gets on a 16 GB card" — it is what it gets at the
CUDA plugin's `memory_fraction = 0.75` DEFAULT, which the verified path raises through the create
options `ffi/pjrt_ffi.c` passes. At `LEAN_MLIR_MEM_FRACTION=0.97`, `vitbin_adamdp128x4wxclipdrop`
executes on four cards (peaks: `runs/2026-08-27-vitb-global512/peak_memory.log`). The reproduction
is one environment variable: unset, the same bytes on the same four devices die
`RESOURCE_EXHAUSTED`.

  | variant                        | per-dev | global | fraction 0.75 | fraction 0.97 |
  |--------------------------------|---------|--------|---------------|---------------|
  | `adamdp128x4wxclipdrop`        |     128 |  **512** | OOM           | ✅            |
  | `adamdp128x4wxclipdropbf16`    |     128 |  **512** | ✅            | ✅            |

**And it is FASTER, not merely more faithful.** Global 512 takes a quarter of global 128's steps
per epoch, each less than four times the cost, so the 300-epoch schedule is shorter in both
precisions (the trainer probes and wall-clock table are in the run's README). Same
per-invoke-overhead amortisation R50's `4×128` shows over `8×64`.

**The LR.** `baseLR = 1e-3` is DeiT's rate at ITS batch of 1024 (5e-4 · 1024/512). The pair render
accumulates two micro-batches of 4 × 128 into one optimizer step of 1024, so nothing needs
rescaling; the clip renders at a single 4 × 128 = 512 are the batch-512 rate's, 5e-4, by hand.

**Only 4-replica variants are rendered for the DeiT batches**, so unlike the other ImageNet
drivers this one has no single-device default to fall back to. (`vitbin_adam128wxclipdrop` and its
bf16 peer exist at 1 replica, but they are a memory CONTROL — a graph with no collective in it, so
the all-reduce could be priced by difference — and they render global 128, not 512.)

ViT has no BatchNorm, so there is no running-stats eval forward. `vitbin_drop_fwd` plus the
train step is the complete artifact set for this net.

**Nothing has been trained.** The artifacts render, the shapes tie to `VLayer.toSpecs`, and the
parameter count is `#guard`ed. No accuracy has been measured. The wall clock HAS been probed on
four cards: the pair render in `runs/2026-10-11-vitb-default-emabf16-4gpu/` (the conf's ETA),
the 4 × 128 clip renders in `runs/2026-08-27-vitb-global512/`.

**Run it through the job config**, which is where the required options live and which refuses
to start without them:
```
scripts/supervise.sh vitb-default-emabf16-4gpu
DRY_RUN=1 scripts/supervise.sh vitb-default-emabf16-4gpu   # print the plan, run nothing
```
`vitb-default-emabf16-4gpu` is the pair job: `vitbin_emaaccdp2x128x4wxdropeps0000001smxerfbf16`, Tiny's
pair recipe as DeiT runs it (2026-10-11): DeiT-B's batch 1024 as TWO ACCUMULATED micro-batches of
4 × 128 (exact under LayerNorm; the `2` is read off the name by `VerifiedVariant.accK` and the graph
applies on every second micro-batch — the first accumulating ViT render), no gradient clip, EMA
0.99996 constant from step 0, timm's per-epoch cosine from 1e-6, timm/DeiT init, bf16, DeiT's
LayerNorm ε 1e-6, min lr 1e-5, the shifted softmax (`smx`) and the exact GELU at this width; its
eval forward is `vitbin_emaaccdp2x128x4wxdropeps0000001smxerfbf16_fwd.mlir` (the unshifted
`…erfbf16` pair stays committed beside it). Its reference is `vitb-accum-jax-4gpu`
(`vitBImagenetConfigAccum`, 512 × 2). The 4 × 128 clip render
`vitbin_emadp128x4wxclipdropeps0000001erfbf16` (the 10-06 recipe) stays committed; a checkpoint
under it cannot be resumed into this one (five blob regions against four).
`vitb-default-g512-4gpu` is the non-EMA f32 sibling. The `erf` marker is the exact GELU
`x · Φ(x)`, DeiT's own and the JAX reference's (`geluExact`); each render also exists without it,
at the tanh approximation the table above was measured on (the two forms cost the same).

By hand, at DeiT's global 512 (4 GPUs — and BOTH replica knobs are required):
```
CUDA_VISIBLE_DEVICES=0,1,2,3 PJRT_REPLICAS=4 LEAN_MLIR_REPLICAS=4 \
  LEAN_MLIR_MEM_FRACTION=0.97 \
  LEAN_MLIR_VARIANT=adamdp128x4wxclipdroperf LEAN_MLIR_BATCH=128 \
  SHIM_WORKERS=8 \
  .lake/build/bin/vit-b-imagenet-verified data
```
`LEAN_MLIR_MEM_FRACTION` is not optional in that command and its absence is not a slowdown —
the first step raises `RESOURCE_EXHAUSTED` on all four devices. And it only does anything if
`ffi/libpjrt_ffi.so` is built with the allocator options: that shim is **not a lake
target**, so `lake build` reports SUCCESS without recompiling it and the variable is then read by
nothing. `strings ffi/libpjrt_ffi.so | grep memory_fraction` is the check; the job config runs it.

**There is no `32×4` render.** Global 512 is DeiT's batch, it is faster per epoch, and it makes
the LR below correct; the measurements are in `runs/2026-08-27-vitb-global512/`. So there is no
small-batch fallback and the allocator option is not optional for THIS net:
`LEAN_MLIR_MEM_FRACTION` is checked before the first step, and `runViTBImagenet` refuses with a
sentence rather than letting XLA raise `RESOURCE_EXHAUSTED`.
-/

/-- 300 epochs and 128 per device — the DeiT schedule length. Four replicas of 128 is a 512-row
    micro-batch; the pair render accumulates two of them into DeiT-B's own 1024, which is the
    batch `baseLR` below (1e-3) is DeiT's rate at. The single 4 × 128 clip renders are batch 512
    and want 5e-4 by hand (`LEAN_MLIR_BASE_LR_U=500`). -/
def vitBImagenetConfig : VerifiedConfig where
  epochs    := 300
  batchSize := 128
  -- timm/DeiT init, as the Tiny driver and the JAX reference (`vitInit := true` in every JAX
  -- ViT base config since VT-1). Without it every transformer Linear is Glorot. Host-side, so no
  -- re-render.
  vitInit   := true
  -- The patch-embed BIAS on PyTorch's Conv2d default U(±1/√768) as well, where DeiT leaves it
  -- (`planning/recipe_prep.md` R4; init kind 8). The landed Ti pair started it at 0, disclosed in
  -- the book; this driver and the JAX reference (`initPatchEmbedBiasTorch`) take it. Host-side.
  patchEmbedBiasTorch := true

/-- Entry point. Defaults to the FOUR-REPLICA variant, unlike every other ImageNet driver here,
    because it is the only one rendered for this net. A plain invocation therefore needs
    `PJRT_REPLICAS=4` and `LEAN_MLIR_REPLICAS=4` or it fails at the first step on a replica-count
    refusal. That is the honest failure: the alternative is a single-device default that names an
    artifact which does not exist.

    **AND IT REFUSES WITHOUT `LEAN_MLIR_MEM_FRACTION`.** This is the only driver in the tree
    that does, because it is the only one whose sole fp32 render does not fit in the allocator's
    DEFAULT arena: the graph's peak exceeds what PJRT's CUDA plugin hands out unless asked
    (`runs/2026-08-27-vitb-global512/peak_memory.log`). The refusal exists because the failure it
    replaces is *misleading*, not merely unhelpful — `RESOURCE_EXHAUSTED: Out of memory` reads as
    "this card is too small for ViT-B", and that reading is wrong. A sentence naming the variable costs one `getEnv`.

    The bf16 twin DOES fit at the default (same log), so the check exempts it rather
    than refusing a run that would have worked. And the option only does anything if
    `ffi/libpjrt_ffi.so` is built with the allocator options — that shim is not a lake
    target, so `lake build` reports SUCCESS without recompiling it. This driver cannot see that
    from Lean; `scripts/jobs/vitb-default-g512-4gpu.conf` greps the binary for the string. -/
def runViTBImagenet (argv : List String) : IO Unit := do
  let variant := (← IO.getEnv "LEAN_MLIR_VARIANT").getD "adamdp128x4wxclipdroperf"
  -- `bf16` is a SUFFIX test and not a substring one: every variant this net renders ends in the
  -- marker or does not carry it, and a substring test would exempt a hypothetical `bf16`-prefixed
  -- spelling that is still fp32 in its optimizer tail. See `TestVariantPredicates`.
  if !(variant.endsWith "bf16") then
    if (← IO.getEnv "LEAN_MLIR_MEM_FRACTION").isNone then
      throw <| IO.userError <|
        "LEAN_MLIR_MEM_FRACTION is unset, and this net's fp32 render does not fit without it.
" ++
        "  The graph peaks at 13.99 GiB. PJRT's CUDA plugin defaults its BFC arena to
" ++
        "  memory_fraction = 0.75, i.e. 11.68 GiB of a 16 GB card, and the first step would
" ++
        "  die RESOURCE_EXHAUSTED on every device — which reads as a card being too small.
" ++
        "  It is not. Set LEAN_MLIR_MEM_FRACTION=0.97 (15.11 GiB; the graph then uses 93%).
" ++
        "  Or run the bf16 twin, which fits at the default:
" ++
        "    LEAN_MLIR_VARIANT=adamdp128x4wxclipdroperfbf16
" ++
        "  Or use the job config, which sets both this and the shim check:
" ++
        "    scripts/supervise.sh vitb-default-g512-4gpu"
  let bs := ((← IO.getEnv "LEAN_MLIR_BATCH").bind (·.toNat?)).getD vitBImagenetConfig.batchSize
  let baseLR := match (← IO.getEnv "LEAN_MLIR_BASE_LR_U").bind (·.toNat?) with
    | some u => u.toFloat * 1e-6
    | none   => 0.001    -- `vitBImagenetConfig.learningRate`: DeiT's 5e-4 · B/512 at its batch of
                         -- 1024, which the pair render reaches as 2 accumulated micro-batches of
                         -- 4 × 128. NOT retuned for B: DeiT-B uses the same rate. (The single
                         -- 4 × 128 clip renders are batch 512: pass LEAN_MLIR_BASE_LR_U=500 by hand.)
  let epochs := ((← IO.getEnv "LEAN_MLIR_EPOCHS").bind (·.toNat?)).getD vitBImagenetConfig.epochs
  -- DeiT's EMA decay, named because `trainAdamSched` defaults to 0.9999 (see the Tiny driver).
  -- Inert unless the variant starts with `ema`.
  vitBImagenetVerified.toNet.trainAdamSched
    { vitBImagenetConfig with batchSize := bs, epochs := epochs }
    (argv.head?.getD "data") baseLR 0.9 0.999 5 variant (emaDecay := 0.99996)
    -- DeiT `--min-lr 1e-5`, the reference's `vitBImagenetConfig.minLR`, as the Tiny driver.
    (minLR := 0.00001)
    -- DeiT's ModelEma holds its decay from step 0 (`vitBImagenetConfig.emaWarmup := false`), and
    -- its scheduler is timm's, stepped once an epoch from `--warmup-lr 1e-6` with the cosine over all
    -- 300 epochs (`schedPerEpoch` / `warmupLRInit`, 2026-10-11). Both are host-side: no re-render.
    (emaWarmup := false) (schedPerEpoch := true) (warmupLRInit := 0.000001)
    -- DeiT's `main.py` steps that scheduler AFTER each epoch, so an epoch trains at the previous
    -- epoch's rate and the first two at 1e-6 (`schedLagEpochs`), and it evaluates the trained
    -- model, not `model_ema` (`scoreLive`); the reference's `schedLagEpochs` / `evalLive`.
    (schedLagEpochs := 1) (scoreLive := true)

def main (argv : List String) : IO Unit := runViTBImagenet argv
