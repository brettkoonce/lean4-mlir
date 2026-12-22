module

public import LeanMlir.Verified.NetsCore
public import LeanMlir.Verified.Train

@[expose] public section

/-! # `resnet50-imagenet-verified` — ResNet-50 on full ImageNet-1k, verified renderer → XLA/PJRT

The renderer needs nothing ImageNet-specific — `nClasses`, `B`, `replicas`, `opt` and `slug` are
all parameters of `resnet50TrainStepText`, so the four artifacts are four `#eval`s.

Before quoting anything from this: the optimizer follows the variant, and the book's two Ch. 6
rows are two of them — `momdp64bf16` (`r50-2018-bf16-4gpu`: the 2018 recipe, SGD + momentum at
4 × 64 = 256) and `lambaccdp4x128wxclipbcebf16` on the `resnet50in160` renders
(`r50-a3-wxclip4x128-bf16-4gpu`: RSB-A3, LAMB and BCE at the effective 2048 as four accumulated
micro-batches of 4 × 128). R50 has no incumbent render to tie against, so the swap license every
other net has does not exist here.

```bash
scripts/gen_shims.sh
gcc -fPIC -O2 -shared ffi/pjrt_ffi.c -ldl -o ffi/libpjrt_ffi.so
lake build resnet50-imagenet-verified
lake env lean tests/TestR50Contract.lean
CUDA_VISIBLE_DEVICES=0,1,2,3 PJRT_REPLICAS=4 LEAN_MLIR_REPLICAS=4 \
  SHIM_WORKERS=1 LEAN_MLIR_SKIP_EVAL=1 LEAN_MLIR_G2_STEPS=40 \
  .lake/build/bin/resnet50-imagenet-verified data
```

**One file, one binary, either lowerer.** The proven graph goes to whichever
trusted lowerer `$LEAN_MLIR_LOWERER` selects -- XLA/PJRT by default, IREE with
`=iree` -- resolved by dlopen at run time (`ffi/lowerer.h`). The target name has no
`-xla` suffix: the backend is a run-time choice about transport, not a different program.
-/

/-- 100 epochs — RSB-A3's own reference schedule at effective batch 2048, the length the
    composed A3 artifact (`lambaccdp8x64bce`) is specified for; on four cards at 160 px that is more
    than a day of wall clock.

    **THIS FIELD IS THE LR SCHEDULE, NOT JUST A LOOP BOUND.**
    `totalSteps := cfg.epochs * nb / accK` (`Verified.Train`) — the cosine anneals over
    exactly this many epochs. `LEAN_MLIR_MAX_EPOCHS` caps the LOOP (`min n cfg.epochs`) and does
    NOT touch the schedule, which is precisely what makes a capped run a resumable PREFIX of the
    full one rather than its own shorter experiment:

      LEAN_MLIR_MAX_EPOCHS=30   → epochs 0..29 of the 100-epoch cosine, checkpointed at 30.
      (then, unset)             → resumes at 30 and runs 30..99 on the SAME schedule.

    That is the intended way to take a look before committing the full run. It is NOT the same
    as `epochs := 30`, which anneals fully by epoch 30 and is a complete experiment.

    This is the config for EVERY variant of this driver, not just A3 — `adamdp64` and friends
    also schedule over 100 epochs. For the R34-comparable, fully-annealed 30-epoch tier
    you must set this field to 30, not pass `LEAN_MLIR_MAX_EPOCHS=30`. The run announces which
    it is every epoch (`Epoch {ep+1}/{cfg.epochs}`), so a log always says which schedule it ran. -/
def resnet50ImagenetConfig : VerifiedConfig where
  epochs    := 100
  batchSize := 64
  -- **0.9, NOT the driver's 0.99 default, and it MATCHES the JAX side.** `trainAdamSched`'s
  -- host-side BN EMA defaults to a decay of 0.99, as the JAX reference's `_bn` does: TF's
  -- EfficientNet value. R50's reference is timm, whose `BatchNorm2d` default `momentum = 0.1` is a
  -- decay of **0.9** (PyTorch's momentum weights the NEW batch). Read off
  -- `timm.create_model('resnet50')`, timm 1.0.28 — `momentum = 0.1, eps = 1e-5` on all 53 BN
  -- layers. `jax/MainResnet50Imagenet.lean` sets the same value, and the two must move together or
  -- the JAX ↔ verified comparison acquires a variable that no loss curve can show. At A3's `acc` k
  -- = 8 the driver compensates to `1 − 0.9^(1/8)` = 0.013084 per micro-batch, against `1 −
  -- 0.99^(1/8)` = 0.001256 at 0.99 — a 10× shorter window, as intended. EVAL-ONLY.
  bnMomentum := 0.9
  -- **Zero-γ, as the JAX reference.** Every recipe of `jax/MainResnet50Imagenet.lean` starts each
  -- bottleneck's last BN γ at 0 (`emitConvBnInit … (zeroGamma := true)`, timm's
  -- `zero_init_last`); RSB-A3 is written around it. The 16 kind-4 tensors of
  -- `VLayer.bottleneckStage`. Verified R50 runs before 2026-10-05 started them at 1;
  -- `LEAN_MLIR_ZERO_GAMMA=0` reproduces those from their seed.
  zeroGammaInit := true

/-- Entry point. Defaults to the 4-replica `adamdp64` artifact, since ImageNet-scale R50 on this
    box is a data-parallel job; `LEAN_MLIR_VARIANT=adam64` selects the single-device render. -/
def runResnet50Imagenet (argv : List String) : IO Unit := do
  let variant := (← IO.getEnv "LEAN_MLIR_VARIANT").getD "adamdp64"
  let bs := ((← IO.getEnv "LEAN_MLIR_BATCH").bind (·.toNat?)).getD resnet50ImagenetConfig.batchSize
  -- 0.001 is the AdamW rate and is the right default here — unlike R34/ImageNet, whose only
  -- render is heavy-ball, this net's artifacts are AdamW.
  let baseLR := match (← IO.getEnv "LEAN_MLIR_BASE_LR_U").bind (·.toNat?) with
    | some u => u.toFloat * 1e-6
    | none   => 0.001
  -- `LEAN_MLIR_EPOCHS` SETS the schedule where `LEAN_MLIR_MAX_EPOCHS` only CAPS it
  -- (`min n cfg.epochs`, and this file's own docstring above spells out why that distinction
  -- bites). `totalSteps := cfg.epochs * nb / accK` is what the cosine anneals over, so this is
  -- the knob that reaches the 90-epoch 2018 tier from a 100-epoch A3 default.
  let epochs := ((← IO.getEnv "LEAN_MLIR_EPOCHS").bind (·.toNat?)).getD resnet50ImagenetConfig.epochs
  -- `LEAN_MLIR_RES` picks the TRAIN resolution, which is not a knob but a choice of NET SPEC: it
  -- selects the slug (`resnet50in` vs `resnet50in160`), hence the artifact family, `d0`, and the
  -- shim. REFUSES on any other value rather than falling back to 224 — a silent fallback here is a
  -- run that looks correct and trains the wrong resolution.
  -- `LEAN_MLIR_RECIPE` picks the AUGMENTATION. Like `LEAN_MLIR_RES` it is not a knob but a
  -- choice of NET SPEC: it selects `shimScript`, hence what the producer actually streams.
  -- WHY IT EXISTS. `shimScript` is a field on the NET, and the `default` (RSB-A2) shim calls
  -- `_randaugment(img, 2, 7.0, 0.5)` unconditionally, so a 2018 run on the `default` spec trains
  -- 2018's optimizer on A2's augmentation — neither recipe, and not comparable to the JAX 2018
  -- number it exists to sit beside.
  -- REFUSES on any other value, for the same reason the resolution dispatch does: a silent
  -- fallback here is a run that looks correct and trains the wrong augmentation.
  let recipe := ((← IO.getEnv "LEAN_MLIR_RECIPE").getD "default").trimAscii.toString
  let net ← match (← IO.getEnv "LEAN_MLIR_RES") with
    | none | some "224" =>
        match recipe with
        | "default" => pure resnet50ImagenetVerified
        | "2018"    => pure resnet50Imagenet2018Verified
        -- RSB-A2 and A1. Each streams its own shim: the BCE target threshold 0.2 (both) and A1's
        -- Mixup α 0.2 and label smoothing 0.1 are target- and data-side, so they ride the shim.
        -- Each also needs its own TRAIN STEP, checked below: A1's weight decay 0.01 is baked
        -- (`…wd001`), A2's 0.02 is the unmarked default.
        | "a2"      => pure resnet50ImagenetA2Verified
        | "a1"      => pure resnet50ImagenetA1Verified
        | r => throw <| IO.userError s!"LEAN_MLIR_RECIPE={r}: at 224² only `default` (RSB-A2's \
            RandAugment), `2018` (random-resized-crop + hflip, no RandAugment), `a2` (RSB-A2 with \
            its BCE target threshold) and `a1` (A2's pack at Mixup α 0.2, ε 0.1) have shims. Naming \
            another needs a row in scripts/gen_shims.sh AND a VerifiedNetSpec carrying it."
    | some "160" =>
        if recipe == "default" then pure resnet50Imagenet160Verified
        else throw <| IO.userError s!"LEAN_MLIR_RECIPE={recipe} with LEAN_MLIR_RES=160: 160² IS \
            RSB-A3's train resolution and streams A3's own shim. Every other 224² recipe (`2018`, \
            `a2`, `a1`) is 224/224, so these two selectors cannot both be set away from their defaults."
    | some r     => throw <| IO.userError s!"LEAN_MLIR_RES={r}: only 160 and 224 are rendered. \
        160 is RSB-A3's train resolution (slug resnet50in160, d0 76800); 224 is the default \
        (slug resnet50in, d0 150528). Rendering another needs a new VerifiedNetSpec + artifacts."
  -- The recipe and the train step are two env vars naming one choice, and a mismatch trains and
  -- reports: A1's data on A2's decay, or an EMA shadow RSB's Table 2 does not have.
  if recipe == "a1" || recipe == "a2" then
    let wantWd := recipe == "a1"
    unless variant.startsWith "lambacc" && (variant.splitOn "wd001").length == (if wantWd then 2 else 1) do
      throw <| IO.userError s!"LEAN_MLIR_RECIPE={recipe} with LEAN_MLIR_VARIANT={variant}: RSB-{recipe.toUpper} \
        trains a no-EMA LAMB-accumulation step {if wantWd then "at the baked wd 0.01 (`…wd001`)" else "at wd 0.02 (no `wd001` marker)"}, \
        e.g. {if wantWd then "lambaccdp4x128wxclipdropbcewd001bf16" else "lambaccdp4x128wxclipdropbcebf16"}."
  -- ANNOUNCED, both states. Which resolution a run trained at is not recoverable from the loss
  -- curve.
  -- ANNOUNCED, shim included. Which AUGMENTATION a run trained on is no more recoverable from a
  -- loss curve than which resolution was.
  IO.println s!"  ▸ TRAIN RES: {net.imageH}×{net.imageW} (slug {net.slug}, d0 {net.d0}, shim {net.shimScript})"
  IO.println s!"  ▸ RECIPE: {recipe} — augmentation comes from {net.shimScript}"
  -- The 160 net is EVALUABLE. Its shim emits A3's split — 76,800 floats/img on train, 150,528 on
  -- val — and the driver reads the eval width off `@<slug>_fwd_eval` rather than reusing `net.d0`
  -- (`fwdRenderedShape`/`evalD0` in `Verified.Train`); the run announces "EVAL RES SPLIT".
  -- The RSB tiers — A3 (the 160² render), A2 and A1 (their 224² recipes) — step the cosine once
  -- an epoch as timm ran them, warming up from 1e-4 over 5 epochs to a floor of 1e-6 (A3's args
  -- files on discussion #924, the era's defaults for A1 / A2; the JAX peers' configs carry the same
  -- three). The 2018 recipe keeps the per-step schedule its reference trainer has.
  let rsb := (← IO.getEnv "LEAN_MLIR_RES") == some "160" || recipe == "a2" || recipe == "a1"
  -- timm `train.py` trains `--cooldown-epochs` more at `min_lr` once the cosine's cycle is over
  -- (`cooldown_epochs: 10` in A3's args files; the trainer's default, taken for A1 / A2): the run
  -- is `LEAN_MLIR_EPOCHS + 10` epochs and `LEAN_MLIR_EPOCHS` stays the cosine's length. The
  -- reference's `cooldownEpochs`.
  let cooldown := if rsb then 10 else 0
  net.toNet.trainAdamSched
    -- `headTorchLinear`: timm's ResNet leaves `fc` on PyTorch's `nn.Linear` default; the 2018 tier
    -- keeps the Glorot head its landed pair started from. The reference's `initHeadTorchLinear`.
    { resnet50ImagenetConfig with batchSize := bs, epochs := epochs + cooldown, headTorchLinear := rsb }
    (argv.head?.getD "data") baseLR 0.9 0.999 5 variant
    (minLR := if rsb then 0.000001 else 0.0) (schedPerEpoch := rsb) (warmupLRInit := if rsb then 0.0001 else 0.0)
    (cooldownEpochs := cooldown)

def main (argv : List String) : IO Unit := runResnet50Imagenet argv
