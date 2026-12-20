import Jax

/-! ResNet-50 (bottleneck) on full 1000-class ImageNet — Lean → JAX trainer.

    Architecture is `MainResnet50.lean`'s bottleneck backbone (3/4/6/3) with the
    head swapped to `dense 2048→1000` and the dataset kind set to `.imagenet`
    (tfds streaming), matching `MainResnetImagenet.lean` (the R34 ImageNet trainer).

    The recipe below is the LITERAL RSB-A2 — timm's "ResNet Strikes Back" A2
    300-epoch config (Wightman et al. 2021), the canonical modern ResNet-50
    baseline → 79.8% top-1. All four ingredients (LAMB, BCE, repeated-aug, the
    DeiT-style aug stack) are wired together here. -/

def resnet50Imagenet : NetSpec where
  name := "ResNet-50 (ImageNet)"
  -- torchvision's `Conv2d(3, 64, 7, stride=2, padding=3)`, not XLA 'SAME' — the net the
  -- verified render already implements. Bites only at the 7x7/s2 stem. See `PadStyle`.
  convPadStyle := .symmetric
  imageH := 224
  imageW := 224
  layers := [
    .convBn 3 64 7 2 .same,
    .maxPool 3 2,
    .bottleneckBlock   64  256 3 1,
    .bottleneckBlock  256  512 4 2,
    .bottleneckBlock  512 1024 6 2,
    .bottleneckBlock 1024 2048 3 2,
    .globalAvgPool,
    .dense 2048 1000 .identity
  ]

/-- Literal RSB-A2 (timm "ResNet Strikes Back" A2, Wightman et al. 2021) → 79.8%
    top-1. LAMB + BCE-with-logits over multi-hot targets, the DeiT-style aug pack
    (Mixup 0.1 + CutMix 1.0 + RandAugment m7-mstd0.5-inc1), Repeated Augmentation
    3×, stochastic depth 0.05, weight decay 0.02, model-EMA, 300 epochs with a
    5-epoch warmup + cosine.

    LR: RSB-A2's reference is lr 5e-3 @ batch 2048; LINEAR-scaled to our batch
    512 (2× 7900 XTX, 256/GPU) → 5e-3 × 512/2048 = 1.25e-3. No label smoothing —
    BCE over the mixup/cutmix soft targets subsumes it (the RSB recipe).

    Conv dtype: `bf16Conv := true` — R50 is conv-bound and its real home is the
    CUDA box (ares), where bf16 conv on cuDNN tensor cores is markedly faster
    (measured on 4× 4060 Ti, A2@224). On ROCm/MIOpen bf16
    conv is slower but still correct, so this stays on for both. RandAugment +
    3× repeated-aug are CPU-side tf.data — watch input throughput (the warmup
    ETA check confirms it's not input-bound). -/
def resnet50ImagenetConfig : TrainConfig where
  learningRate   := 0.00125  -- RSB-A2 lr 5e-3 @ batch 2048, linear-scaled to batch 512
  batchSize      := 512
  epochs         := 300
  optimizer      := .lamb
  weightDecay    := 0.02
  cosineDecay    := true
  warmupEpochs   := 5
  -- timm's cosine as the RSB runs stepped it: once an epoch, warmup from `warmup_lr` 1e-4 over the
  -- 5 epochs, floor `min_lr` 1e-6. The values are A3's args files (discussion #924) and the era's
  -- train.py defaults; no A1 / A2 args file was published, so A1 / A2 take the same two.
  schedPerEpoch  := true
  warmupLRInit   := 0.0001
  minLR          := 0.000001
  -- timm train.py's `--cooldown-epochs` (default 10; `cooldown_epochs: 10` in A3's args files): ten
  -- more epochs at min_lr once the cosine's cycle is over, so the runs behind the paper's numbers
  -- were 110 / 310 / 610 epochs long. `epochs` stays the cosine's length.
  cooldownEpochs := 10
  -- timm's `ResNet.init_weights` initialises the convs and the norms and leaves `fc` on PyTorch's
  -- `nn.Linear` default: weight and bias `U(±1/√2048)`. The runs before 2026-12 started the head at
  -- Glorot (four times the variance) with a zero bias.
  initHeadTorchLinear := true
  augment        := true     -- random-resized-crop + hflip (the base aug under RA)
  cropTorchvision := true    -- torchvision RandomResizedCrop (timm's), not TF's sampler
  trainResize    := .random  -- timm train.py's default interpolation: bilinear or bicubic per image (every RSB tier)
  labelSmoothing := 0.0      -- BCE over mixup/cutmix soft labels subsumes it (RSB)
  lossKind       := some .bce     -- BCE-with-logits, multi-hot (timm --bce-loss)
  useMixup       := true     -- RSB aug pack: Mixup α0.1...
  mixupAlpha     := 0.1
  useCutmix      := true     -- ...+ CutMix α1.0, one of the two drawn per batch...
  cutmixAlpha    := 1.0
  mixSwitchProb  := 0.5      -- timm Mixup(mixup_mode batch, switch_prob 0.5): CutMix with p 0.5, else Mixup
  useRandAugment := true     -- ...+ full RandAugment (color+geometric)...
  randAugmentGeometric := true
  randAugmentN   := 2
  randAugmentM   := 7.0      -- RSB rand-m7-...
  randAugmentMstd := 0.5     -- ...-mstd0.5-...
  randAugmentInc := true     -- ...-inc1 increasing-severity mappings
  randAugmentFillMean := true -- the geometric ops fill with timm's img_mean (124, 116, 104), not grey
  augBicubic     := true     -- PIL-bicubic RandAugment geometry, as timm (every RSB tier, A3 included)
  repeatedAug    := 3        -- RSB Repeated Augmentation 3×
  repeatedAugAdjacent := true -- the 3 copies in one optimizer step, as timm's RepeatAugSampler places them
  repeatedAugReplicas := 4    -- and on different GPUs of the RSB runs' 4: the sampler deals `indices[rank::4]`
  epochPermutation := true    -- a permutation of the whole split each epoch, as the samplers draw it
  pilUint8 := true          -- PIL's 8-bit pixels: resized crops rounded and clipped, torchvision's centre-crop offset, Posterize 0 bits black
  dropPath       := 0.05     -- stochastic depth, RSB-A2 value
  useEMA         := true     -- model EMA; eval + checkpoints use the shadow
  emaDecay       := 0.9999
  bf16           := true
  bf16Conv       := true     -- CUDA/cuDNN: bf16 conv markedly faster (R50 is conv-bound, ares is its home); slower-but-correct on ROCm
  f32StemHead    := true    -- classifier head in fp32, as every verified render keeps it
  evalF32        := true    -- the logged number is the f32 score, as the verified path's and timm's
  runningBN      := true     -- paper-faithful eval + bottleneck running-BN
  -- **0.9, NOT the emitter's 0.99 default, and it applies to the WHOLE FAMILY.**
  -- `Jax/Codegen.lean`'s `_bn` defaults to 0.99 for every net. That is TF's EfficientNet value; the
  -- reference this net is scored against is timm, whose BN is `torch.nn.BatchNorm2d` at its default
  -- `momentum = 0.1`, and PyTorch's momentum weights the NEW batch — so the decay is **0.9**.
  -- READ off timm rather than assumed: `timm.create_model('resnet50').modules()` reports
  -- `momentum = 0.1, eps = 1e-5` on all 53 `BatchNorm2d` (timm 1.0.28, `.venv-timm`).
  -- Every RSB tier and the 2018 torchvision recipe share that default, so INHERITING this is right
  -- and no derived recipe below overrides it. 0.99 averages ~1000 steps where the reference
  -- averages ~100. It is EVAL-ONLY — no gradient path — so nothing about a loss curve moves; what
  -- it changes is how stale the stats the eval normalises with are, worst early in a run.
  -- Direction unknown. A longer window is not automatically worse: it is lower-variance and
  -- higher-bias against a distribution that is still moving. The per-micro EMA under accumulation
  -- is compensated so k updates compose to one 0.9/step update.
  bnMomentum     := 0.9
  -- **0.95, NOT the emitter's 0.875 default.** Unset, `Jax/Codegen.lean` falls back to
  -- `_IMG_SIZE/(_IMG_SIZE+_CROP_PADDING)` = 0.875, so every recipe built on this config — the bs512
  -- A2 `default`, `a2-true-2048`, `a2-accum` and (through it) `a1` — would evaluate on an 8%
  -- narrower field of view than its reference. READ off timm rather than assumed:
  -- `timm.get_pretrained_cfg('resnet50.a{1,2,3}_in1k').crop_pct` is **0.95** for all three tiers
  -- (only `tv_in1k`, the 2018 torchvision weights, is 0.875 — which is why the 2018 recipe below
  -- correctly sets that value explicitly).
  -- `rsb-faithful`/`short` (A3) set 0.95 themselves, so this is INERT for them and for
  -- the 2018 recipe; it changes only the A2/A1 family, none of which has been run. On a FixRes
  -- recipe the eval crop is not a detail — object scale at test time is the thing the train/test
  -- resolution split is exploiting.
  testCropRatio  := 0.95
  -- **timm's `Lamb.__init__` DEFAULTS `max_grad_norm = 1.0` and clips the global gradient norm
  -- INSIDE the optimizer, every step.** The placement matches: the emitter puts `clipLine` after
  -- `grads = _gsum / _K` on the accumulation path, i.e. ONCE PER OPTIMIZER STEP on the averaged
  -- gradient — which is where timm applies it. A clip per micro-batch would be a different
  -- operator. The expected effect is modest: LAMB's update is approximately invariant to a uniform
  -- gradient rescale (Adam divides by √v, then the trust ratio renormalises again), so the clip
  -- largely cancels. The residual is second-order — the factor varies per step, so `m` and `v`
  -- accumulate differently-scaled gradients. Do not expect this to carry the gap to 78.1 on its
  -- own; `wdExcludeNormBias` and the trust guard are the one-sided ones.
  -- INHERITED BY EVERY DERIVED RECIPE, so the 2018 recipe below — SGD+momentum, whose torchvision
  -- reference clips nothing — sets it back to 0 explicitly.
  gradClipNorm   := 1.0

#eval resnet50Imagenet.validate!

/-- The short / validation tier is the **literal RSB-A3** (timm "ResNet Strikes
    Back" A3, the 100-epoch tier) → **78.1% top-1** — a faithful, far cheaper
    validation than truncating A2. Same LAMB + BCE core, but: 100 epochs, **train
    @160 / test @224 (crop 0.95)** — the resolution split cuts the pixels per image by
    (224/160)² ≈ 2, so A3 (a third of A2's 300 epochs, each about half the cost) is several
    times cheaper than A2.

    Deltas vs A2 (decoded from timm's a3 args
    `lamb-cosine-lr0.008-wd0.02-n0-rand-m6-mstd0.5-inc1-m0.1-sd0.0-d0.0-ls0.0-100`):
    lr 8e-3@2048 → 0.002@512, RandAugment m7→m6, NO repeated-aug (n0), NO stochastic
    depth (sd0.0), NO model-EMA, 100 ep, 160/224 split. Mixup 0.1 / CutMix 1.0,
    wd 0.02, BCE, geo-RA mstd0.5-inc1 all carry over from A2.
    The `short` recipe arg; writes a separate `_short.py`. -/
def resnet50ImagenetConfigShort : TrainConfig :=
  { resnet50ImagenetConfig with
      learningRate  := 0.002    -- RSB-A3 lr 8e-3 @ batch 2048, linear-scaled to 512
      epochs        := 100
      randAugmentM  := 6.0      -- A3 rand-m6 (A2 is m7)
      repeatedAug   := 1        -- A3: no repeated augmentation (n0)
      dropPath      := 0.0      -- A3: no stochastic depth (sd0.0)
      useEMA        := false    -- A3: no model EMA
      trainRes      := 160      -- A3: train @160×160
      testCropRatio := 0.95     -- A3: eval @224, center-crop ratio 0.95
      -- timm's A3 ran at 0.2 too: "you'll have to add --bce-target-thresh 0.2 as that was
      -- hardcoded when those runs were done" (rwightman, pytorch-image-models discussion #924).
      -- The August/September A3 pair (78.26 / 78.33) trained without it, on both paths; the
      -- 2026-10 rerun pair (77.74 / 77.91, the book's) carries it.
      bceTargetThresh := some 0.2
      -- timm's A3 as it was run — the two args files rwightman attached to discussion #924
      -- (`…-fusedlamb-cosine-lr0.00800-wd0.020000-n0-rand-m6-mstd0.5-inc1-m0.1-sd0.0-d0.0-ls0.0-
      -- 10{0,1}-100-resnet50-args.yaml.txt`, seeds 0 and 21): `mixup_mode batch`,
      -- `mixup_switch_prob 0.5`, `sched cosine` stepped per epoch with `warmup_lr 0.0001` over
      -- `warmup_epochs 5` and `min_lr 1.0e-06`, `cooldown_epochs 10` (`cooldownEpochs`, on the base
      -- config), RandAugment's fill at img_mean; `train_interpolation random` / `bicubic` (one run
      -- each; `trainResize := .random` here).
      mixSwitchProb       := 0.5
      schedPerEpoch       := true
      warmupLRInit        := 0.0001
      minLR               := 0.000001
      randAugmentFillMean := true
      evalF32             := true }  -- the logged number is the f32 score, as the verified path's

/-- **The 2018 recipe** — the ResNet-50 side of the blueprint's A3-vs-2018 recipe diff
    (`sec:r50_a3_vs_2018`), and the JAX peer of the verified `momdp64` run. It is the
    original paper's SGD-with-momentum plus the "bag of tricks" polish: cosine decay, 5-epoch
    warmup, label smoothing, random-resized-crop.

    **Every field here is set to the blueprint table's 2018 column**, not inherited by
    accident. `resnet50ImagenetConfig` is RSB-A2, so the deltas are large and each one is a
    row of that table: SGD+momentum 0.9 (not LAMB), bs 256 (not 2048-effective), lr 0.1 (not
    0.008@2048), 90 epochs (not 300), softmax CE (not BCE), label smoothing 0.1 (not 0.0),
    wd 1e-4 skipping norm/bias as A2 does (not 0.02), no Mixup, no CutMix, no RandAugment,
    no repeated aug, no stochastic depth, no EMA, and train/eval both at 224 (not 160/224).

    **The 224 train resolution is the wall-clock story.** A3 trains at 160, so it is
    cheaper per step by about the pixel ratio (224/160)² (FixRes); this recipe pays that back. Do not read a 2018-vs-A3
    per-epoch difference as an optimizer result. -/
def resnet50ImagenetConfig2018 : TrainConfig :=
  { resnet50ImagenetConfig with
      optimizer      := .sgd
      momentum       := 0.9      -- heavy-ball; `.sgd` + momentum > 0 is SGD-with-momentum
      initHeadTorchLinear := false  -- the landed 2018 pair's Glorot head, zero bias; an RSB item, not this recipe's
      learningRate   := 0.1      -- the 2018 peak LR at batch 256
      batchSize      := 256
      epochs         := 90
      weightDecay    := 0.0001   -- 1e-4; Bag of Tricks' no-bias-decay below (2026-10-19)
      -- Bag of Tricks §3.1 "no bias decay", the row every later recipe in the book shares
      -- (timm no_weight_decay). The landed 76.76 / 77.09 pair decayed every parameter; the
      -- rerun of both halves carries this. Zero-γ and BN decay 0.9 the base already sets.
      wdExcludeNormBias := true
      -- BACK TO 0, because the base above turned it on for timm's **Lamb** default and this
      -- recipe is SGD+momentum. torchvision's 2018 reference clips nothing, so inheriting the clip
      -- would make the A3-vs-2018 comparison a two-variable one.
      gradClipNorm   := 0.0
      lossKind       := some .classCE -- softmax cross-entropy, not BCE
      labelSmoothing := 0.1
      useMixup       := false
      useCutmix      := false
      -- The timm-recipe flags the base turned on for RSB (2026-10-11), each back off: torchvision's
      -- 2018 recipe is the landed pair's, and its trainer stays byte-identical to the one that ran it.
      mixSwitchProb  := 0.0
      schedPerEpoch  := false
      warmupLRInit   := 0.0
      minLR          := 0.0
      randAugmentFillMean := false
      repeatedAugAdjacent := false
      epochPermutation := false
      pilUint8 := false
      evalF32        := false
      useRandAugment := false
      repeatedAug    := 1
      dropPath       := 0.0
      useEMA         := false
      trainRes       := 224      -- no FixRes split: train and eval both at 224
      trainResize    := .bilinear -- torchvision RandomResizedCrop's default (PyTorch examples)
      testCropRatio  := 0.875 }

/-- Optimizer-regime probe (diagnosing why RSB-A3 at bs512 fell far short of the
    paper). Same A3 recipe but swaps LAMB→AdamW (LAMB is a large-batch optimizer; we run bs512) and adds
    the timm no_weight_decay skip-list (BN γ/β + biases excluded from wd).
    Keeps epochs=100 so the cosine LR schedule matches the baseline — the probe
    only RUNS the first ~10 epochs, so val@ep10 is comparable to the LAMB run. -/
def resnet50ImagenetConfigAdamProbe : TrainConfig :=
  { resnet50ImagenetConfigShort with
      optimizer         := .adam   -- AdamW; bs512-appropriate
      wdExcludeNormBias := true }  -- skip BN γ/β + biases from weight decay

/-- **RSB-faithful A3** — reproduces timm's LAMB @ **bs2048** on this 4×16 GB box via
    gradient accumulation (512 micro × 4 = effective 2048), so LAMB gets the
    large batch it was designed for. At bs512 LAMB, a large-batch optimizer, runs
    at 1/4 its intended batch, and A3 there fell far short of the paper's 78.1%.
    BN stats are per-micro-batch (**Ghost-BN**, Hoffer et al. 2017 — benign at
    micro=512). LR is restored to the paper's **8e-3 @ bs2048** (NOT the
    512-scaled 2e-3), and the timm no_weight_decay skip-list (BN γ/β + biases) — the other faithful-reproduction lever — is on.
    Grad-accum mechanics are GPU-validated; this config is the accuracy run. The `rsb-faithful` recipe arg; writes a
    separate `_rsbfaithful.py`. -/
def resnet50ImagenetConfigRSBFaithful : TrainConfig :=
  { resnet50ImagenetConfigShort with
      learningRate      := 0.008   -- RSB-A3 lr @ bs2048 (NOT the 512-scaled 0.002)
      gradAccumSteps    := 4       -- 512 micro × 4 = effective bs2048 on 4×16GB
      -- Mixup/CutMix per 512-row chunk, four draws a step: timm draws once per GPU batch and the
      -- A3 runs were "4xV100, batch 512 per card" (discussion #924; `batch_size: 512` in the args).
      mixChunks         := 4
      wdExcludeNormBias := true }  -- timm no_weight_decay: BN γ/β + biases skip wd

/-- **RSB-faithful A3, 256-row Mixup/CutMix** — `rsb-faithful` with the step's 2048 drawn as eight
    independent 256-row chunks (`mixChunks := 8`), HALF timm's 512-row GPU batch; kept as the
    recipe the 2026-11 A/B ran, not as the faithful one. The A/B for the reference's gap to the paper at A3
    (runs/2026-10-30-r50-a3-seeds/RESULTS.md): one draw per step makes every CutMix step whose
    minor share clears the BCE threshold two-hot on every image at once; everything else is
    `rsb-faithful` unchanged. -/
def resnet50ImagenetConfigRSBFaithfulMix8 : TrainConfig :=
  { resnet50ImagenetConfigRSBFaithful with mixChunks := 8 }

/-- **True bs2048** — the `rsb-faithful` recipe with the gradient-accumulation
    crutch removed: one single-forward batch of 2048 (`gradAccumSteps := 1`), which
    needs a big-memory card (**~80 GB**; a 48 GB card is borderline/OOM). This eliminates the Ghost-BN approximation
    of the accum path (each accum micro-step normalized over its own 512 rather than
    the full 2048), so LAMB and BN both see a genuine 2048-sample batch — the cleanest
    reproduction of timm's bs2048.

    BN CAVEAT: on a single device this normalizes over the full 2048 (one running-stat
    update/step). That is a LARGER BN batch than timm's *per-GPU* BN (timm trained
    multi-GPU, so its per-GPU BN batch was 2048/n_gpu). So this is "clean big-batch BN,"
    not a literal match of timm's per-GPU BN — a deliberate, documented trade. Same lr
    0.008@2048, wdExcludeNormBias, everything else identical to `rsb-faithful`.
    Selected with recipe arg `true-2048`. -/
def resnet50ImagenetConfigTrue2048 : TrainConfig :=
  { resnet50ImagenetConfigShort with
      learningRate      := 0.008   -- RSB-A3 lr @ bs2048 (native, no scaling)
      batchSize         := 2048    -- true single-forward bs2048 (needs ~80 GB; no grad-accum)
      mixChunks         := 4       -- Mixup/CutMix per 512 rows, timm's GPU batch
      wdExcludeNormBias := true }  -- timm no_weight_decay: BN γ/β + biases skip wd
      -- gradAccumSteps stays at the default 1: no accumulation.

/-- **A2 at true bs2048** — the literal RSB-A2 (300 epochs, 224px, the full aug pack,
    EMA, → **79.8%** top-1) at timm's native batch: single-forward bs2048, lr restored
    to the paper's **5e-3 @ bs2048** (NOT the 512-scaled 1.25e-3), plus the timm
    no_weight_decay skip-list. The headliner run for a rented big-memory GPU: @224px
    the single-forward batch needs ~(224/160)² × 80 GB ≈ **155–160 GB** of activations,
    i.e. a 192 GB card (MI300X) with modest headroom — if MIOpen workspace pushes it
    over, fall back to `gradAccumSteps := 2` (2×1024, Ghost-BN halved). Same clean-BN
    caveat as `true-2048`: one device normalizes over the full 2048, a LARGER BN batch
    than timm's per-GPU BN — deliberate, documented trade. Suspend/resume via
    `LEAN_MLIR_RESUME` (per-N-epoch `.state.npz`) makes the long run spot-safe.
    Selected with recipe arg `a2-true-2048`. -/
def resnet50ImagenetConfigA2True2048 : TrainConfig :=
  { resnet50ImagenetConfig with
      learningRate      := 0.005   -- RSB-A2 lr @ bs2048 (native, no scaling)
      batchSize         := 2048    -- true single-forward bs2048 @224px (~155-160 GB)
      mixChunks         := 4       -- Mixup/CutMix per 512 rows, timm's GPU batch
      wdExcludeNormBias := true }  -- timm no_weight_decay: BN γ/β + biases skip wd
      -- gradAccumSteps stays at the default 1: no accumulation.

/-- **RSB-A2 at effective bs2048 via grad-accum** — A2's counterpart to
    `rsb-faithful`, and the recipe to actually run A2 on a 4-GPU box. The `default`
    A2 above is bs512 with a linearly-scaled LR, which is precisely the regime that
    left A3 far short of the paper's 78.1%: LAMB is a large-batch optimizer and bs512
    starves it. Giving A3 its design batch through accumulation recovered it (the
    book's bestiary ResNet entry prints the run), so A2 should be run the same way.

    Deltas vs `default`: 512 micro × 4 = effective 2048, LR restored to the paper's
    **5e-3 @ bs2048** (not the 512-scaled 1.25e-3), and the timm no_weight_decay
    skip-list on. BN is per-micro-batch (Ghost-BN, benign at micro=512). Unlike
    `a2-true-2048` this needs no 160 GB card — peak is the same as bs512.

    Mixup/CutMix is drawn per 512-row chunk, four draws a step (`mixChunks := 4`): timm draws once
    per GPU batch, and the paper's Table 1 gives 4 GPUs at batch 2048 for all three tiers (512 a
    card is fetched for A3, discussion #924, and inferred for A1 / A2). The verified A2 and A1
    confs draw the same way, one draw per 512-row shim record (`SHIM_MIX_CHUNK=512`). -/
def resnet50ImagenetConfigA2Accum : TrainConfig :=
  { resnet50ImagenetConfig with
      learningRate      := 0.005   -- RSB-A2 lr @ bs2048 (native, not 512-scaled)
      gradAccumSteps    := 4       -- 512 micro × 4 = effective bs2048 (LAMB's design batch)
      wdExcludeNormBias := true    -- timm no_weight_decay: BN γ/β + biases skip wd
      useEMA            := false   -- RSB Table 2: no EMA for A1/A2/A3
      bceTargetThresh   := some 0.2    -- every mixed class a target of 1 (RSB §2.2; timm --bce-target-thresh 0.2)
      mixChunks         := 4 }     -- Mixup/CutMix per 512-row chunk, timm's per-GPU batch

/-- **RSB-A1** (timm "ResNet Strikes Back" A1) → **80.4%** top-1, the strongest of
    the three RSB tiers and the most expensive: 600 epochs, twice A2's schedule.

    A1 differs from A2 in four fields per the RSB paper's hyperparameter
    table — everything else (LAMB, BCE, RandAugment m7-mstd0.5-inc1, CutMix 1.0,
    repeated-aug 3×, stochastic depth 0.05, 224px) is shared:

      epochs  300 → 600
      wd      0.02 → 0.01
      mixup α 0.1 → 0.2
      label smoothing 0 → 0.1

    The smoothing is applied to the mixed target before the inherited
    0.2 threshold, as timm does, so it moves the cut from λ > 0.2 to λ·0.9 + 1e-4 > 0.2.

    Built on `a2-accum`, so it inherits the effective-bs2048 fix rather than the
    starved bs512 default. At 600 epochs this is the single longest run in the
    repo — budget accordingly, and note the per-epoch cost is identical to A2's,
    so it is exactly 2× the A2 wall clock. -/
def resnet50ImagenetConfigA1 : TrainConfig :=
  { resnet50ImagenetConfigA2Accum with
      epochs      := 600     -- A1: 600ep (A2 is 300)
      weightDecay := 0.01    -- A1: wd 0.01 (A2 is 0.02)
      mixupAlpha  := 0.2     -- A1: Mixup α0.2 (A2 is 0.1)
      labelSmoothing := 0.1 }  -- A1: ε 0.1 (A2 has none)

/-- A named training recipe: a `TrainConfig`, its generated-file name, and a
    one-line description. Recipe selection is a positional CLI arg
    (`resnet50-imagenet <recipe> [data_dir]`), listed by `--help`; the `LEAN_MLIR_*` env
    flags are honored as a fallback. -/
def resnet50ImagenetRecipes : List Recipe := [
  { name := "default",      cfg := resnet50ImagenetConfig,
    out := "generated_resnet50_imagenet.py",
    desc := "RSB-A2, 300 epochs, bs512 (the full recipe)" },
  { name := "short",        cfg := resnet50ImagenetConfigShort,
    out := "generated_resnet50_imagenet_short.py",
    desc := "RSB-A3, 100 epochs, bs512, train@160/eval@224" },
  { name := "rsb-faithful", cfg := resnet50ImagenetConfigRSBFaithful,
    out := "generated_resnet50_imagenet_rsbfaithful.py",
    desc := "RSB-A3 + gradient accumulation -> effective bs2048 (LAMB's design batch)" },
  { name := "rsb-faithful-mix8", cfg := resnet50ImagenetConfigRSBFaithfulMix8,
    out := "generated_resnet50_imagenet_rsbfaithful_mix8.py",
    desc := "rsb-faithful with Mixup/CutMix drawn per 256-row chunk, 8 a step (the 2026-11 A/B; the recipe draws per 512, timm's per-GPU batch)" },
  { name := "true-2048",    cfg := resnet50ImagenetConfigTrue2048,
    out := "generated_resnet50_imagenet_true2048.py",
    desc := "RSB-A3 at a real single-forward bs2048 (no grad-accum; needs ~80GB)" },
  { name := "a2-true-2048", cfg := resnet50ImagenetConfigA2True2048,
    out := "generated_resnet50_imagenet_a2true2048.py",
    desc := "literal RSB-A2 (300ep, 224px, 79.8% target) at single-forward bs2048 (needs ~160GB)" },
  { name := "a2-accum",     cfg := resnet50ImagenetConfigA2Accum,
    out := "generated_resnet50_imagenet_a2accum.py",
    desc := "RSB-A2 300ep at effective bs2048 via 4×512 accum — the A2 to run on a 4-GPU box" },
  { name := "a1",           cfg := resnet50ImagenetConfigA1,
    out := "generated_resnet50_imagenet_a1.py",
    desc := "RSB-A1 600ep at effective bs2048 (80.4% target); 2× the A2 wall clock" },
  { name := "adam-probe",   cfg := resnet50ImagenetConfigAdamProbe,
    out := "generated_resnet50_imagenet_adamprobe.py",
    desc := "A3 optimizer probe: AdamW + no-weight-decay on norm/bias" },
  { name := "2018",         cfg := resnet50ImagenetConfig2018,
    out := "generated_resnet50_imagenet_2018.py",
    desc := "the 2018 recipe: SGD+mom 0.9, 90 ep, bs256, lr 0.1, CE+LS, 224/224" }
]

def main (args : List String) : IO Unit :=
  runRecipeMain "resnet50-imagenet" resnet50Imagenet .imagenet resnet50ImagenetRecipes args
