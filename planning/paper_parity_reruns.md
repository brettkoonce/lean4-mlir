# Paper parity: what is left, and the reruns — 2026-12-19

The goal is to replicate the papers. A recipe deviation gets fixed and the net rerun; a substitution
forced by hardware (bf16, gradient accumulation to reach the paper's batch) is an accepted judgment
call and stays. This file is the work list from here to the last rerun: what is already fixed, what
is still to fix before anything launches, the decisions that are open, and the runs with their cost.

Method, as it has paid off so far: debug and freeze every recipe on ares first, then rent the
8× RTX 5080 boxes on Vast (about $2 an hour) to grind the long runs.

## 1. Fixed on 2026-12-19 (e441e322)

Both paths, gates in the confs, checks in `runs/2026-12-19-recipe-fixes/`.

| item | nets | was | now |
|---|---|---|---|
| Mixup/CutMix draw size | RSB-A3/A2/A1 | per 256 rows (or per step) | per 512, timm's per-GPU batch |
| | ConvNeXt-T/S/B | per 256 (verified), per 4096 or 256 (JAX) | per 128 |
| | DeiT-Ti/S, DeiT-B | per 1024 or 512 | per 256, per 64 |
| Schedule lag | DeiT-Ti/S/B | epoch e at rate(e) | epoch e at rate(e − 1), as DeiT's `main.py` steps |
| Weights scored | DeiT-Ti/S/B | EMA shadow | live model |
| Cooldown | RSB-A3/A2/A1 | none | 10 epochs at min_lr (110 / 310 / 610 in all) |
| Classifier init | RSB-A3/A2/A1 | Glorot, zero bias | `nn.Linear` default, U(±1/√2048) on both |
| RandAugment translate | MobileNetV4 | constant 100 | constant 10 |

Checked and left alone: RSB-A1's smoothing followed by the BCE threshold matches timm's code.

## 2. Still to fix before any rerun (phase 0, on ares)

Everything here changes the training distribution, so it lands before the first run or the runs
happen twice.

1. **Repeated-augmentation sampler** (RSB-A2/A1, DeiT-Ti/S/B). Done 2026-12-20, uncommitted at the
   time of writing: an image's three copies go to three different per-GPU chunks of one step, as
   timm's `RepeatAugSampler` deals them, on both paths (`repeatedAugReplicas`, `SHIM_RA_REPLICAS`;
   gate `scripts/gates/ra_deal_gate.py`). Before, the copies were adjacent rows, so an RSB 512-row
   BatchNorm group held about 171 distinct images. DeiT-Ti's step time under it wants a clean
   re-measure.
2. **Epoch shuffle** (the PyTorch-derived recipes: RSB, DeiT, ConvNeXt). Every trainer shuffles an
   8,192-row window over a fixed file order; the references draw a full permutation each epoch.
   Fix: an index-level permutation per epoch. The TensorFlow-derived recipes (MobileNetV2,
   EfficientNet-B0, MobileNetV4) use a shuffle buffer in their references too; confirmed for
   EfficientNet, to be confirmed for the other two.
3. **Second hostile audit**, each net against its reference source after items 1 and 2, then the
   recipe freeze. Update the faithfulness ledger (`planning/archive/paper_faithfulness.md` is the
   last one) with what is matched, what is a judgment call, and what is unknown.
4. **Smoke and timing**, each frozen trainer: memory, NaN, and a measured step time on ares, and on
   one rented box before the long runs are priced.

## 3. Decisions open

| question | recommendation |
|---|---|
| ViT-B: keep the f32 query/key path? Plain bf16 with the lag left the plateau in one from-scratch run (loss 6.30 at epoch 12). | Keep it. One run is not proof and a stall costs hours of rented time. |
| ResNet-34 and ResNet-50 "2018": rerun under the full-epoch shuffle, or footnote? | Footnote. No published number to match and the effect should sit inside seed noise. |
| BatchNorm group size where the reference's is unknown (MobileNetV4) or differs by hardware (MobileNetV2 4 × 64 synced against 8 × 96) | Leave as judgment calls, stated in the ledger. |
| EfficientNet-B0 and MobileNetV2 per-step EMA/BN constants unscaled for our step count | Leave, stated in the ledger. |
| RSB starts more slowly with the new classifier init (verified A3 epoch-1 loss 0.4817 against 0.3738) | Faithful to timm; the A3 gate run decides whether it matters. |

## 4. What stands as landed

No rerun: ResNet-34, ResNet-50 "2018" (subject to the shuffle decision), MobileNetV2,
EfficientNet-B0. Their remaining differences are judgment calls or reference unknowns.

## 5. The reruns

Ten nets, both paths each. Hours are each conf's own estimate on ares (4× RTX 4060 Ti); the RSB-A2
and A1 verified figures predate the cooldown and want about 3 % more.

| net | JAX conf | ares h | verified conf | ares h |
|---|---|---|---|---|
| RSB-A3 | `r50-a3-jax-4gpu` | 15 | `r50-a3-wxclip4x128-bf16-4gpu` | 22 |
| RSB-A2 | `r50-a2accum-jax-4gpu` | 78 | `r50-a2-bf16-4gpu` | 99 |
| RSB-A1 | `r50-a1-jax-4gpu` | 153 | `r50-a1-bf16-4gpu` | 193 |
| ConvNeXt-T | `cnx-default-jax-4gpu` | 76 | `cnx-default-emabf16-4gpu` | 109 |
| ConvNeXt-S | `cnxs-default-jax-4gpu` | 106 | `cnxs-default-emabf16-4gpu` | 144 |
| ConvNeXt-B | `cnxb-default-jax-4gpu` | 151 | `cnxb-default-emabf16-4gpu` | 219 |
| DeiT-Ti | `vit-default-jax-4gpu` | 48 | `vit-default-emabf16-4gpu` | 70 |
| DeiT-S | `vits-accum-jax-4gpu` | 72 | `vits-default-emabf16-4gpu` | 72 |
| DeiT-B | `vitb-accumqkf32-jax-4gpu` | 182 | `vitb-default-qkf32-4gpu` | 215 |
| MobileNetV4 | `mnv4-full-jax-4gpu` | 112 | `mnv4-full-4gpu` | 75 |

About 2,210 ares-hours in all, three months on this box alone. On the 5080s, at the roughly 2.1×
per-card speed assumed so far, that is about 1,050 four-card-hours: an 8-card box runs two jobs at
once, so about 520 box-hours, 22 days, about $1,040 at $2 an hour. The 2.1× is an assumption until
phase 0 step 4 measures it on a rented box, and the loaders there may be the limit, as they were on
the A100 pod.

## 6. Order

Small before large, so a recipe fault shows on the cheap run.

1. **Gates, on ares** (about 12 days): RSB-A3 pair, ConvNeXt-T JAX, DeiT-Ti pair. Each is read
   against its paper number before its larger siblings are rented for.
2. **Middle, cloud:** ConvNeXt-T verified, RSB-A2 pair, DeiT-S pair, ConvNeXt-S pair, MobileNetV4
   pair.
3. **Large, cloud:** RSB-A1 pair, ConvNeXt-B pair, DeiT-B pair.

mars is the sandbox for other work and is not in the plan.

## 7. Campaign rules to settle before the first rental

- Whether a gate passing is standing permission to launch its siblings, or each launch is asked for.
- A spending cap on Vast, and who tears an instance down when its runs finish.
- Whether `runs/` directories for landed results may be committed without asking each time.
- Checkpoints of a paid run are copied off the instance before teardown and are not deleted from
  the box that holds them without asking.

## 8. Lineage

The reruns write under the `2612` checkpoint tag (verified) and `*_2612` directories (JAX). If
phase 0 items 1 or 2 change the recipe again, the tag moves with them, so a `2612` checkpoint is
never resumed by a later recipe.
