import Lake
open Lake DSL

package «jax» where
  version := v!"0.1.0"
  buildType := .release

-- Depend on the parent package for LeanMlir.Types and LeanMlir.Spec.
require «lean4-jax» from ".."

lean_lib «Jax» where
  roots := #[`Jax]

-- JAX codegen runners — one per architecture.
lean_exe «mnist-mlp» where
  root := `MainMlp

lean_exe «mnist-cnn» where
  root := `MainCnn

lean_exe «cifar-cnn» where
  root := `MainCifar

lean_exe «resnet34» where
  root := `MainResnet

lean_exe «resnet50» where
  root := `MainResnet50

lean_exe «mobilenet-v1» where
  root := `MainMobilenet

lean_exe «mobilenet-v2» where
  root := `MainMobilenetV2

lean_exe «mobilenet-v3» where
  root := `MainMobilenetV3

lean_exe «mobilenet-v4» where
  root := `MainMobilenetV4

lean_exe «efficientnet-b0» where
  root := `MainEfficientNet

lean_exe «efficientnet-v2s» where
  root := `MainEfficientNetV2

lean_exe «squeezenet» where
  root := `MainSqueezeNet

lean_exe «vgg16bn» where
  root := `MainVgg

lean_exe «vit-tiny» where
  root := `MainVit

-- ImageNet (full 1000-class) — tfds streaming. See blueprint Ch 6
-- §"ImageNet recipe".
lean_exe «resnet34-imagenet» where
  root := `MainResnetImagenet

-- ResNet-50 (bottleneck) on 1000-class ImageNet — RSB-A2 build host.
-- runningBN + bottleneck SD threaded.
lean_exe «resnet50-imagenet» where
  root := `MainResnet50Imagenet

-- ViT-Tiny on 1000-class ImageNet, bf16 mixed precision, 2-GPU.
lean_exe «vit-tiny-imagenet» where
  root := `MainVitImagenet

-- ViT-S/16 (DeiT-S) and ViT-B/16 (DeiT-B) on 1000-class ImageNet. Same spec
-- shape as ViT-Ti, widths only: 384/6heads/1536 and 768/12heads/3072.
lean_exe «vit-s-imagenet» where
  root := `MainVitSImagenet

lean_exe «vit-b-imagenet» where
  root := `MainVitBImagenet

-- MobileNetV2 on 1000-class ImageNet, bf16 incl. bf16 conv (the
-- inverted-residual blocks route through convdt — see Codegen.lean).
lean_exe «mobilenet-v2-imagenet» where
  root := `MainMobilenetV2Imagenet

-- MobileNetV4-Conv-M on 1000-class ImageNet. Faithful Conv-M block table
-- (~9.7M params) vs the Conv-S-sized Imagenette demo.
lean_exe «mobilenet-v4-imagenet» where
  root := `MainMobilenetV4Imagenet

-- EfficientNet-B0 on 1000-class ImageNet, bf16 incl. bf16 conv (the MBConv
-- expand/depthwise/project route through convdt; SE stays fp32).
lean_exe «efficientnet-b0-imagenet» where
  root := `MainEfficientNetImagenet

-- ConvNeXt-Tiny on Imagenette: Chapter 10's JAX reference on the shared
-- Imagenette recipe (the layer-scale init control).
lean_exe «convnext-tiny» where
  root := `MainConvNeXt

-- ConvNeXt-Tiny on 1000-class ImageNet, bf16 incl. bf16 conv. First JAX-path
-- port of ConvNeXt (depthwise-7×7 + channel-LN + LayerScale blocks).
lean_exe «convnext-tiny-imagenet» where
  root := `MainConvNeXtImagenet

-- ConvNeXt-S / ConvNeXt-B on 1000-class ImageNet. Same block table as -T with
-- the stage-3 depth at 27 (S and B) and the channel widths at 128× (B).
lean_exe «convnext-s-imagenet» where
  root := `MainConvNeXtSImagenet

lean_exe «convnext-b-imagenet» where
  root := `MainConvNeXtBImagenet

-- VJP oracle — one binary per axiom under test. Trainers live in
-- tests/vjp_oracle/phase2/ so jax/ isn't crowded with test-only files.
-- See tests/vjp_oracle/README.md at the repo root.
-- Verified-path oracle — the JAX reference for the three committed MNIST artifacts the proofs
-- tie (tests/vjp_oracle/run_verified.sh). Specs in LeanMlir/VjpOracleNets.lean, `VerifiedOracle`.
lean_exe «verified-oracle-linear» where
  root := `tests.vjp_oracle.phaseV.MainVerifiedOracleLinear

lean_exe «verified-oracle-mlp» where
  root := `tests.vjp_oracle.phaseV.MainVerifiedOracleMlp

lean_exe «verified-oracle-cnn» where
  root := `tests.vjp_oracle.phaseV.MainVerifiedOracleCnn

lean_exe «vjp-oracle-dense» where
  root := `tests.vjp_oracle.phase2.MainVjpOracleDense

lean_exe «vjp-oracle-dense-relu» where
  root := `tests.vjp_oracle.phase2.MainVjpOracleDenseRelu

lean_exe «vjp-oracle-conv» where
  root := `tests.vjp_oracle.phase2.MainVjpOracleConv

lean_exe «vjp-oracle-convbn» where
  root := `tests.vjp_oracle.phase2.MainVjpOracleConvBn

lean_exe «vjp-oracle-conv-pool» where
  root := `tests.vjp_oracle.phase2.MainVjpOracleConvPool

lean_exe «vjp-oracle-residual» where
  root := `tests.vjp_oracle.phase2.MainVjpOracleResidual

lean_exe «vjp-oracle-depthwise» where
  root := `tests.vjp_oracle.phase2.MainVjpOracleDepthwise

lean_exe «vjp-oracle-attention» where
  root := `tests.vjp_oracle.phase2.MainVjpOracleAttention

lean_exe «vjp-oracle-mbconv» where
  root := `tests.vjp_oracle.phase2.MainVjpOracleMbConv

lean_exe «vjp-oracle-global-avg-pool» where
  root := `tests.vjp_oracle.phase2.MainVjpOracleGlobalAvgPool

lean_exe «vjp-oracle-bottleneck» where
  root := `tests.vjp_oracle.phase2.MainVjpOracleBottleneck

lean_exe «vjp-oracle-mbconv-v3» where
  root := `tests.vjp_oracle.phase2.MainVjpOracleMbConvV3

lean_exe «vjp-oracle-fused-mbconv» where
  root := `tests.vjp_oracle.phase2.MainVjpOracleFusedMb

lean_exe «vjp-oracle-uib» where
  root := `tests.vjp_oracle.phase2.MainVjpOracleUib
