module

public import LeanMlir.Verified.NetsCore
public import LeanMlir.Verified.Train

@[expose] public section

/-! # `vit-s-imagenet-verified` — ViT-**Small** on full ImageNet-1k, verified → XLA

Added by WIDENING an existing net rather than by writing a new chain.
ViT-S is ViT-Ti widened: `D = 384 = 6 heads × 64` against Tiny's `192 = 3 × 64`, MLP 1536 against
768, and everything else identical — same depth 12, same 16×16 patch grid, same block structure,
same drop-path ramp. 22,050,664 parameters against Tiny's 5,717,416.

**The proof side needs nothing new.** `Proofs.vitForwardKVHasVJP` is
`∀ heads d_head mlpDim k`, and it is a GLOBAL `HasVJP` rather than the pointwise `_at` form the
relu-family nets carry, because GELU/softmax/LayerNorm have no kink. The same theorem covers Tiny
and Small at different arguments. The widths live in the RENDERER: `ViTRenderB.lean` threads a
`VitDims` record as a trailing defaulted parameter, so one renderer serves both sizes.

**Only the 4-replica variant is rendered**, so unlike the other ImageNet drivers this one has no
single-device default to fall back to. `adamdp128x4wxclipdroperf` at 128 per device × 4 = global
512 is the driver's default (the recipe before 2026-10-11; DeiT's own batch is the pair's 1024,
below). There is no `adam128` peer for ViT-S; asking for one fails at load. The `erf` marker is the exact GELU `x · Φ(x)`, DeiT's own and the JAX reference's
(`geluExact`); each render also exists without it, at the tanh approximation.

ViT has no BatchNorm, so there is no running-stats eval forward. `vitsin_drop_fwd` plus the
train step is the complete artifact set for this net.

**Nothing has been trained**, and no accuracy has been measured. The wall clock HAS been
probed on real ImageNet on four cards: the pair render in
`runs/2026-10-11-vits-default-emabf16-4gpu/` (the conf's ETA), the 4 × 128 clip renders fp32 and
bf16 in `runs/2026-08-27-vitb-global512/`.

**Run it through the job config**, which owns the device list, the epoch budget and the restart
policy:
```
scripts/supervise.sh vits-default-emabf16-4gpu
DRY_RUN=1 scripts/supervise.sh vits-default-emabf16-4gpu   # print the plan, run nothing
```
`vits-default-emabf16-4gpu` is the pair job: `vitsin_emadp256x4wxdropeps0000001smxerfbf16`, Tiny's
pair recipe as DeiT runs it (2026-10-11): DeiT's batch 1024 as 4 × 256 (one shot, exact under
LayerNorm), no gradient clip, EMA 0.99996 constant from step 0, timm's per-epoch cosine from 1e-6,
timm/DeiT init, bf16, DeiT's LayerNorm ε 1e-6, min lr 1e-5, the shifted softmax (`smx`) and the
exact GELU at this width; its eval forward is
`vitsin_emadp256x4wxdropeps0000001smxerfbf16_fwd.mlir` (the unshifted `…erfbf16` pair stays
committed beside it). The 4 × 128 clip render
`vitsin_emadp128x4wxclipdropeps0000001erfbf16` (the 10-06 recipe) stays committed; a checkpoint
under it cannot be resumed into this one. `vits-default-g512-4gpu` is the non-EMA f32 sibling.

By hand (4 GPUs — BOTH replica knobs are required):
```
CUDA_VISIBLE_DEVICES=0,1,2,3 PJRT_REPLICAS=4 LEAN_MLIR_REPLICAS=4 \
  LEAN_MLIR_VARIANT=adamdp128x4wxclipdroperf LEAN_MLIR_BATCH=128 \
  SHIM_WORKERS=8 \
  .lake/build/bin/vit-s-imagenet-verified data
```
**DO NOT SET `LEAN_MLIR_MEM_FRACTION` FOR THIS NET.** S's graph
fits the plugin's default arena — at 4 × 256 too: the pair render peaks inside it and executes there
(bare device, 4 replicas, `runs/2026-10-11-vits-default-emabf16-4gpu/device_probe.log`); ViT-B's does
not, which is why B's driver refuses
without the option. Setting it here looks like free headroom. It is not free: on ConvNeXt-S
and -B the same 0.97 makes both bf16 arms die
`CUDA_ERROR_OUT_OF_MEMORY` in `d2h(res)` — B with a core dump — where the identical runs complete
at the default, because a BFC pool at fraction 0.97 starves what lives OUTSIDE it (device-to-host staging, NCCL,
workspaces). Probed both ways, this net reads 528 → 319 with the option and **531 → 323 without**:
it buys nothing. The rule: raise the fraction for a graph that does not otherwise fit, and
leave it alone for one that does. `runs/2026-08-28-convnext-sb-jobs/`.
-/

/-- 300 epochs at 256 per device — the DeiT schedule length, and at four replicas DeiT's own
    global batch of 1024 (`vitSImagenetConfig.batchSize` on the JAX side). Same config as the
    Tiny driver: S changes the width, not the recipe. -/
def vitSImagenetConfig : VerifiedConfig where
  epochs    := 300
  batchSize := 256   -- PER REPLICA: 4 × 256 = DeiT's global 1024, as the Tiny driver since 2026-10-11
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
    artifact which does not exist. -/
def runViTSImagenet (argv : List String) : IO Unit := do
  let variant := (← IO.getEnv "LEAN_MLIR_VARIANT").getD "adamdp128x4wxclipdroperf"
  let bs := ((← IO.getEnv "LEAN_MLIR_BATCH").bind (·.toNat?)).getD vitSImagenetConfig.batchSize
  let baseLR := match (← IO.getEnv "LEAN_MLIR_BASE_LR_U").bind (·.toNat?) with
    | some u => u.toFloat * 1e-6
    | none   => 0.001    -- `vitSImagenetConfig.learningRate`: DeiT's 5e-4 · B/512 at its batch of
                         -- 1024 (4 × 256 here), as the Tiny driver. NOT retuned for S: DeiT-S uses
                         -- the same rate, so this matches the reference rather than being an
                         -- untuned carry-over.
  let epochs := ((← IO.getEnv "LEAN_MLIR_EPOCHS").bind (·.toNat?)).getD vitSImagenetConfig.epochs
  -- DeiT's EMA decay, named because `trainAdamSched` defaults to 0.9999 (see the Tiny driver).
  -- Inert unless the variant starts with `ema`.
  vitSImagenetVerified.toNet.trainAdamSched
    { vitSImagenetConfig with batchSize := bs, epochs := epochs }
    (argv.head?.getD "data") baseLR 0.9 0.999 5 variant (emaDecay := 0.99996)
    -- DeiT `--min-lr 1e-5`, the reference's `vitSImagenetConfig.minLR`, as the Tiny driver.
    (minLR := 0.00001)
    -- DeiT's ModelEma holds its decay from step 0 (`vitSImagenetConfig.emaWarmup := false`), and
    -- its scheduler is timm's, stepped once an epoch from `--warmup-lr 1e-6` with the cosine over all
    -- 300 epochs (`schedPerEpoch` / `warmupLRInit`, 2026-10-11). Both are host-side: no re-render.
    (emaWarmup := false) (schedPerEpoch := true) (warmupLRInit := 0.000001)
    -- DeiT's `main.py` steps that scheduler AFTER each epoch, so an epoch trains at the previous
    -- epoch's rate and the first two at 1e-6 (`schedLagEpochs`), and it evaluates the trained
    -- model, not `model_ema` (`scoreLive`); the reference's `schedLagEpochs` / `evalLive`.
    (schedLagEpochs := 1) (scoreLive := true)

def main (argv : List String) : IO Unit := runViTSImagenet argv
