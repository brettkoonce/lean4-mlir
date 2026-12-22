import Jax

/-! ResNet-34 on full 1000-class ImageNet — the Lean → JAX trainer.
    Identical body to `MainResnet.lean`'s Imagenette ResNet-34 but the head
    is dense 512→1000 and the dataset kind is `.imagenet` (tfds streaming).
    Mirrors the snippet in blueprint Ch 6 §"ImageNet recipe". -/

def resnet34Imagenet : NetSpec where
  name := "ResNet-34 (ImageNet)"
  -- torchvision's `Conv2d(3, 64, 7, stride=2, padding=3)`, not XLA 'SAME' — the net the
  -- verified render already implements. Bites only at the 7x7/s2 stem. See `PadStyle`.
  convPadStyle := .symmetric
  imageH := 224
  imageW := 224
  layers := [
    .convBn 3 64 7 2 .same,
    .maxPool 3 2,
    .residualBlock  64  64 3 1,
    .residualBlock  64 128 4 2,
    .residualBlock 128 256 6 2,
    .residualBlock 256 512 3 2,
    .globalAvgPool,
    .dense 512 1000 .identity
  ]

/-- The Bag of Tricks recipe (He et al. 2018) at 90 epochs: SGD + momentum 0.9, base lr 0.1 at
    batch 256, 5-epoch warmup, cosine decay, weight decay 1e-4 on the conv and dense weights
    only (BN γ/β and the biases are not decayed, `wdExcludeNormBias`), label smoothing 0.1,
    random-resized-crop + horizontal flip, zero-γ on every block's second BN, BN running-stat
    decay 0.9. The three rows after the smoothing landed 2026-10-19 (the user's call: the rows
    that the later chapters' recipes share); the pair the book prints predates them (every
    parameter decayed, γ = 1, decay 0.99). Still not the paper's: 120 epochs, NAG, Xavier init,
    the HSB jitter + PCA noise, and the net itself (the paper trains ResNet-50-D). The batch is sized to
    divide evenly across 6 NVIDIA GPUs (256 → BATCH_SIZE round-down per
    device * n_devices). Override via env if you want shorter validation
    runs (this is phase-2 codegen — you can just edit the spec). -/
def resnet34ImagenetConfig : TrainConfig where
  learningRate   := 0.1
  batchSize      := 256
  epochs         := 90      -- full paper recipe (4-GPU bf16 run)

  optimizer      := .sgd
  momentum       := 0.9
  weightDecay    := 1e-4
  cosineDecay    := true
  warmupEpochs   := 5
  augment        := true
  cropTorchvision := true   -- torchvision RandomResizedCrop (PyTorch examples), not TF's sampler
  trainResize    := .bilinear -- RandomResizedCrop's default interpolation
  labelSmoothing := 0.1
  -- Bag of Tricks §3.1, the three rows RSB / ConvNeXt / DeiT share (2026-10-19). Each is a
  -- training-time change: the landed 74.14 pair ran without them.
  wdExcludeNormBias := true  -- no bias decay: BN γ/β + biases take `%wdz` / the `_wd_mask` zero
  zeroGammaInit  := true     -- every block's second BN γ starts at 0 (timm `zero_init_last`)
  bnMomentum     := 0.9      -- torchvision / timm `BatchNorm2d(momentum=0.1)`; was the 0.99 default
  -- bf16 mixed precision (incl. bf16 conv): a CUDA/cuDNN recipe, faster than fp32
  -- on the 4060 Ti box. Its full-50k-val result is the note heading
  -- jax/runs/r34_imagenet_bf16_90ep/RESULTS.md and the book's ResNet-34 chapter;
  -- that file's own table is the SAME recipe without timm's val protocol + the
  -- symmetric-padding fix. On AMD/MIOpen
  -- set bf16Conv := false (bf16 conv is slower there); see reference_ares_pcie_aer.
  bf16           := true
  bf16Conv       := true
  f32StemHead    := true    -- classifier head in fp32, as every verified render keeps it
  runningBN      := true    -- paper-faithful eval: running BN stats, not eval-batch stats

#eval resnet34Imagenet.validate!

/-- Quick validation subrun: identical recipe at a 30-epoch tier (r34 trains
    fast; enough to confirm the curve climbs before the 90-epoch run). The
    `short` recipe arg; writes a separate `_short.py`. -/
def resnet34ImagenetConfigShort : TrainConfig :=
  { resnet34ImagenetConfig with epochs := 30 }

/-- Named training recipes, selected by a positional CLI arg
    (`resnet34-imagenet <recipe> [data_dir]`, listed by `--help`). -/
def resnet34ImagenetRecipes : List Recipe := [
  { name := "default", cfg := resnet34ImagenetConfig,
    out := "generated_resnet34_imagenet.py",
    desc := "full 90-epoch paper recipe, bs256, SGD+momentum, bf16 (-> 74.2% top-1)" },
  { name := "short",   cfg := resnet34ImagenetConfigShort,
    out := "generated_resnet34_imagenet_short.py",
    desc := "quick 30-epoch validation subrun (same recipe)" }
]

def main (args : List String) : IO Unit :=
  runRecipeMain "resnet34-imagenet" resnet34Imagenet .imagenet
    resnet34ImagenetRecipes args
