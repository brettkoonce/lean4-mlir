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

## 2. Phase 0, on ares

Everything here changes the training distribution, so it lands before the first run or the runs
happen twice.

Done:

1. **Repeated-augmentation sampler** (RSB-A2/A1, DeiT-Ti/S/B), 95284fa8: an image's three copies
   go to three different per-GPU chunks of one step, as timm's `RepeatAugSampler` deals them
   (`repeatedAugReplicas`, `SHIM_RA_REPLICAS`; gate `scripts/gates/ra_deal_gate.py`).
2. **Lean v4.37.1** (7682a12c): rebuilt on ares; every verified render and every unflagged JAX
   trainer is byte-identical under it.
3. **Epoch permutation** (RSB, DeiT, ConvNeXt), 2026-12-20: a fresh permutation of the whole split
   each epoch, cut as the reference samplers cut it, on both paths (`epochPermutation`,
   `SHIM_EPOCH_STEP_ROWS`; gate `scripts/gates/epoch_perm_gate.py`; evidence
   `runs/2026-12-20-epoch-shuffle/`). A restart goes on with unused orders and draws.
4. **Second hostile audit**, 2026-12-20: five reviewers, one per family, both paths against the
   reference source. No fault found in an optimizer, loss, schedule, block table or the sampler
   arithmetic. Findings are in section 2a.

5. **Audit fixes**, 2026-12-20 (section 2a): each finding re-read against the reference source,
   then fixed on both paths; evidence `runs/2026-12-20-audit-fixes/`.

To do:

6. The decisions of section 3 that change a recipe, then a recipe freeze and the faithfulness
   ledger (`planning/archive/paper_faithfulness.md` is the last one).
7. **Timing on a rented box**, to replace the assumed 2.1× before the long runs are priced.

## 2a. Audit findings, 2026-12-20

Fixed. Each was confirmed against the source first: timm 1.0.28 and torchvision 0.29 in
`.venv-timm`, tf-models' `augment.py` and `input_reader.py`.

| finding | nets | fix |
|---|---|---|
| RandAugment's geometric ops fill by reflection in tf-models (`transform`'s `fill_mode='reflect'`, the default since 2023); ours filled grey 128 | MobileNetV4 | `augFillReflect` |
| Train order: tf-models reshuffles the 1,024 files each pass, reads 10 at once, and shuffles a 10,000-record buffer; ours was the fixed file order and 8,192. A restart replayed it. | MobileNetV4 | `fileShuffleTf`; a pass's file order is drawn from (seed, pass), so a restart goes on. The producers are tf-models' input pipelines, each taking every W-th file. Gate `scripts/gates/file_shuffle_gate.py`. |
| Resized train crops were truncated to uint8 where PIL rounds (−0.5 level); eval pixels were neither rounded nor clipped | RSB, DeiT, ConvNeXt | `pilUint8` |
| Eval centre crop floored its offset where torchvision rounds (one pixel on RSB's 235 side) | RSB, DeiT, ConvNeXt | `pilUint8` |
| Posterize at 0 bits kept the top bit; PIL's gives a black image | RSB, DeiT, ConvNeXt | `pilUint8`; gate `scripts/gates/crop_sampler_gate.py` part 5 for all three |
| Patch-embed bias started at 0; the reference and our S/B draw PyTorch's default | DeiT-Ti | `initPatchEmbedBiasTorch` / `patchEmbedBiasTorch` set, the two confs' checks turned round. The book's §9.6 sentence describes the landed pair and wants a line once the rerun lands. |

Not done: a sweep of the stale comments the reviewers named, beyond the files these fixes touched.

## 3. Decisions open

| question | recommendation |
|---|---|
| ViT-B: keep the f32 query/key path? Plain bf16 with the lag left the plateau in one from-scratch run (loss 6.30 at epoch 12). | Keep it. One run is not proof and a stall costs hours of rented time. |
| BatchNorm group size where the reference's is unknown (MobileNetV4) or differs by hardware (MobileNetV2 4 × 64 synced against 8 × 96) | Leave as judgment calls, stated in the ledger. |
| EfficientNet-B0 and MobileNetV2 per-step EMA/BN constants unscaled for our step count | Leave, stated in the ledger. |
| ResNet-34 and ResNet-50 "2018" are not torchvision's recipe: cosine with warmup against step decay, label smoothing 0.1 against none, BatchNorm and biases exempt from decay, zero-initialised block-closing BatchNorm scale; eval resize bicubic against bilinear. | Decided 2026-12-21: a Bag-of-Tricks subset on torchvision's script, no published number claimed, no rerun. The recipe page's source column cites Bag of Tricks on those five rows. |
| DeiT: the code that trained the published weights decayed `pos_embed` and `cls_token` (a wrapper hid `no_weight_decay`; fixed upstream 2021-01-16). Ours exempts both. | Open: the paper's run or the intended recipe. |
| RSB RandAugment resampling: the two A3 args files disagree (random per op against bicubic); ours is bicubic ops under a random crop resize, matching neither. | Take the seed-21 file: bicubic throughout. |
| JPEG decode: TensorFlow's default IDCT differs from PIL's by about one level; `INTEGER_ACCURATE` matched PIL bit for bit in one test. `decode_and_crop_jpeg` returns a wrong last column for some windows. | Measure the CPU cost first. |
| Init distributions: verified draws a variance-matched sum of three uniforms everywhere; JAX draws uniform where torchvision and timm draw normal for convs. | Open. |
| MobileNetV4 Contrast (ours matches neither tf-models master nor the paper-era code) and strided-conv padding (ours symmetric, tf-models `same`). | Open. |
| EfficientNet-B0 and MobileNetV2 averaging horizons are 8× and 3× short in epochs at our batch. | Ledger; both landed pairs meet their reference numbers. |
| DeiT-B at 16 × 64 is the README's launch; whether the published run used it or 8 × 128 is unknown. | Ledger. |
| RSB starts more slowly with the new classifier init (verified A3 epoch-1 loss 0.4817 against 0.3738) | Faithful to timm; the A3 gate run decides whether it matters. |

## 4. What stands as landed

No rerun: MobileNetV2 and EfficientNet-B0 (the audit's verdict for both: stands as landed).
ResNet-34 and ResNet-50 "2018" stand as landed too, labelled a Bag-of-Tricks subset (section 3,
2026-12-21). Their remaining differences are judgment calls or reference unknowns.

The Recipes workflow's summary page carries this as a table, a row a net, from `RERUNS` in
`scripts/gates/recipe_sources.py`: move both together.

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
phase 0 item 7 measures it on a rented box, and the loaders there may be the limit, as they were on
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

The reruns write under the `2612` checkpoint tag (verified) and `*_2612` directories (JAX). The
epoch permutation and the section 2a fixes change the recipe again, so the tag moves before the
first launch and a `2612` checkpoint is never resumed by a later recipe.
