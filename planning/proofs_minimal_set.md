# proofs_minimal_set.md — a "minimum working set" for the proof suite

Goal: make `LeanMlir/Proofs/` approachable. A newcomer should be able to read the
*whole idea* in one sitting from a handful of small files, without being dropped into
the 5–7k-line monoliths. Written 2026-06-20 (from the structure audit that session).

## The thesis the proofs establish (two halves)

For a net, we prove two things, and the minimal set must show both:
1. **Faithfulness** — the *emitted* StableHLO train-step denotes the *certified*
   forward + loss-gradient + SGD-update math (`*FaithfulPoC` / `*Render` files).
2. **Descent** — that SGD step provably *decreases the loss* (`SgdDescent*` files).

## Current state (verified via import-closure trace, 2026-06-20)

The **Linear** example is already the smallest end-to-end story. Per-net payload is tiny:

| file | lines | role |
|------|-------|------|
| `LinearTrainStep.lean` | 249 | the linear train-step spec + ops |
| `LinearFaithfulPoC.lean` | 143 | **capstone**: emitted train-step denotes certified gradient/SGD |
| `SgdDescentLinear.lean` | 255 | **capstone**: that step decreases the loss |

→ ~650 lines of genuinely per-net proof. That's the readable core.

**But** the import closure of those capstones drags in the shared foundation:

| foundation file | lines | note |
|-----------------|-------|------|
| `StableHLO.lean` | **5452** | MONOLITH — Linear+MLP+CNN fwd+bwd+SGD + denotation + pretty, all in one. `LinearTrainStep` imports the whole thing for a fraction of it. |
| `Tensor.lean` | 1973 | chain-rule / Mathlib `fderiv` foundation (irreducible, read-once, shared by all) |
| `FloatBridge.lean` | 1774 | binary32 rounding model |
| `IRPrint.lean` | 1883 | IR AST + denotation semantics |
| `IR.lean` | 825 | backward-graph denotation = `fderiv` |
| `SpecVJP.lean` | 808 | math VJP for the ch2/3 specs |

Closure ≈ 13.8k lines, but the *unique-to-Linear payload is ~650*. **Almost all the
bulk is shared, read-once foundation** — not per-net work. The flat directory layout
hides this, so the suite *looks* like a wall of huge files.

Verified import edges:
- `LinearFaithfulPoC` → `LinearTrainStep` → `StableHLO` → {Tensor, FloatBridge, IR, IRPrint}
- `SgdDescentLinear` → `SgdDescent` (213) → `Tensor`;  also → `LinearTrainStep`, `FloatBridge`
- `MlpFaithfulPoC` → {`MlpTrainStep`, `MlpRender`, `LinearFaithfulPoC`} (MLP reuses Linear)

The monoliths a newcomer should NOT start in: `SgdDescentCnn` (6771), `StableHLO`
(5452), `Attention` (3792), `ViTBackB0` (2145). (`MlirCodegen` 7551 is codegen, not proofs.)

## Deliverables

### 1. `LeanMlir/Proofs/README.md` — tiered reading path (pure curation, no code)

- **Start here — the idea in miniature (~650 L):**
  `LinearTrainStep` → `LinearFaithfulPoC` (faithfulness) → `SgdDescentLinear` (descent).
- **Foundation (read once; shared by every net, don't re-read per net):**
  `Tensor`, `StableHLO`-core, `FloatBridge`, `IR`/`IRPrint`, `SpecVJP`.
- **Per-net chapters (small; each repeats the Linear pattern):**
  MLP (`Mlp{TrainStep,Render,FaithfulPoC}` + `SgdDescentMlp`) → CNN (`Cifar8*`) →
  ResNet34 → MobileNetV2 → EfficientNet → ConvNeXt → ViT. Note the per-net stage
  vocabulary (`BackB0` → `ChainClose` → `Render`/`RenderPC` → `FaithfulPoC` → `TiePoC`
  → `Live`/`Seal`) once, here.
- **Advanced / not the on-ramp:** `SgdDescentCnn`, `Attention`, `ViTBackB0`,
  full-paper variants. Explicitly: "you don't need these to understand the approach."

### 2. `ProofsMinimal` lake target — the suite's "hello world"

A library root in the root `lakefile.lean` whose closure is *only* the Linear minimal
set (the 3 capstones + their foundation). `lake build ProofsMinimal` = fast typecheck of
the core thesis; the thing to point a newcomer's first build at. Contrast the existing
all-of-it `Proofs` target (100+ roots).
(Optional follow-on: `ProofsCore` = foundation + layer bridges, `ProofsNets` = the
per-network chapters, so the foundation can typecheck before the long net suite.)

### DISCOVERY (2026-06-20): StableHLO is an import chokepoint, not just a big file

Tracing imports during implementation: `StableHLO.lean` itself imports
`CifarCNN, StridedConv, PerChannelBN, Depthwise, MobileNetV2, LayerNorm, EfficientNet,
ConvNeXt` (+ `IR`). So **`LinearTrainStep → StableHLO → ~the entire layer-proof suite`**.
Consequence: the `ProofsMinimal` target (capstones `LinearFaithfulPoC` + `SgdDescentLinear`)
*compiles*, but its closure is NOT lightweight — it drags in MobileNetV2/EfficientNet/
ConvNeXt via StableHLO. It's "minimal in capstone files," not "minimal in compile closure."
**The StableHLO split below is what actually unlocks a lightweight minimal closure** — it's
now the high-value item, not a nice-to-have.

Also: the file's sections are **interleaved**, not contiguous by chapter — linear
faithfulness (`fwdGraph_faithful` ~L1008) and MLP graphs (~L1149) come *before* the
denotation/serialization core (`Raw` ~L2147, `Tok` ~L2392), and the text emitters at
~L4018–4800 mix linear/mlp/cnn `*ModuleV` defs together. The heavy layer imports are only
needed from ~L1206 onward (conv/cnn/convnext faithfulness). So the split must disentangle
interleaved defs and re-order by dependency, then survive a slow full rebuild — bigger and
riskier than the doc's first estimate. Do it as a focused effort with build verification at
each step (a worktree is ideal), not a quick inline edit.

### DISCOVERY 2 (2026-06-20): the split is a core-TYPE restructure, not a file move — DEFER it

Reading the code: `den` (L761) matches over all `SHlo` constructors; `batchOp` (L430) denotes
via `batchMap N (denOp op)` (L889), and `denOp` (L732) maps conv/depthwise/dense/seBlock to the
**proven layer forwards**. So the AST's denotation is coupled to the whole layer library *by
construction* — there is no "Denotation core that imports only IR." A genuinely lightweight
minimal closure would require splitting the `SHlo` inductive AND `den` into a simple-ops type
(linear: operand/dot/add/softmax/sub/sgd) vs a layer-ops type (batchOp/conv), each with its own
`den`. That's deep surgery on the core type used by 200+ theorems already pinned at the
heartbeat ceiling (file note L50-56). **High risk; the only payoff is build time, not the
reading experience.**

**Revised recommendation: DO NOT split now.** Steps 1–2 (the README on-ramp + the named
`ProofsMinimal` target) already meet the actual goal — "minimum working set / don't overwhelm
people": a newcomer reads three small files and is told which big files to skip. The heavy
compile closure underneath is invisible to that reader. The closure-shrinking split is an
optional build-time optimization to revisit *only* if `lake build ProofsMinimal` time becomes
a real pain — and even then it's an inductive restructure to scope carefully, not a quick reorg.

What still ships from this plan: **README on-ramp ✅**, **`ProofsMinimal` target ✅** (named
entry point; its closure is heavy today but that's an implementation detail). The "split
StableHLO" section below is retained as the design *if/when* closure time matters — but it's
deferred, and it must be the inductive split above, not a naive file chop.

### 3. (DEFERRED) Split `StableHLO.lean` (5452) — the one structural change that shrinks the set

It's on the critical path of *even the Linear example*, dragging in CNN backward bulk
the minimal reader doesn't need. Proposed split (preserve a re-export `StableHLO.lean`
so existing imports keep working):
- `StableHLO/Denotation.lean` — the AST + `den` denotation + `pretty` rendering, the R4
  semantic core (~3k). What everything depends on.
- `StableHLO/Linear.lean` — chapter-2 linear forward/backward/SGD faithfulness.
- `StableHLO/Cnn.lean` — chapter-4 CNN faithfulness (the heavier backward cases).
- keep `StableHLOParse.lean` (243) as-is.
Then `LinearTrainStep` imports `StableHLO/Denotation` + `StableHLO/Linear` (~3.5k) instead
of the full 5452 — the minimal reader's foundation drops accordingly. `Tensor` (1973)
stays as the irreducible math foundation.

Concrete section map (line refs as of 2026-06-20, for the extraction):
- **Denotation** (imports `IR` only): `BatchableOp` (L86), `SHlo` (L108), `den`, `Raw`
  (L2147), `Tok` (L2392), `pretty`/serialization helpers. The semantic core; no layer-proof
  imports.
- **Linear** (imports Denotation): `fwdGraph`/`fwdGraph_faithful` (L1008), `mlpFwdGraph`/
  `mlpBackGraph` (L1149–1205), and the linear/MLP text emitters `linearFwdModuleV`/
  `mlpFwdModuleV`/`mlpTrainStepText` (L4018–4118). Needs no MobileNet/EfficientNet/ConvNeXt.
- **Cnn** (imports Denotation + the heavy layer proofs `CifarCNN/StridedConv/Depthwise/
  PerChannelBN/MobileNetV2/LayerNorm/EfficientNet/ConvNeXt`): `convBack_faithful` (L1206),
  `cnnFwdGraph` (L1487), `convNextFwdGraph` (L1968), `cnnBackGraph_faithful` (L2091), the
  `cnnFwdModuleV`/`cnnTrainStepText` emitters (L4092+), deeper 8-conv CIFAR (L4806).
- Watch: the emitters at L4018–4800 interleave linear/cnn defs — separate them by which
  graph they render. Verify each extracted file builds before moving the next.

## Suggested order of work (when we pick this up)

1. **README first** (zero risk, immediate ROI) — write the tiered reading path; it makes
   the suite navigable even before any file moves.
2. **`ProofsMinimal` lake target** (low risk) — pure additive lakefile root; gives a
   concrete, buildable minimal set to validate the README's claim.
3. **StableHLO split** (medium risk — import churn) — do last; mechanical but touches the
   busiest dependency. Keep the re-export shim so nothing downstream breaks; verify with a
   full `lake build Proofs` + the StableHLO-dependent tests.

## Risks / notes

- Splitting `StableHLO` is the only churn-y step; the re-export shim contains the blast
  radius. Confirm no proof relies on definitional unfolding across the split boundary
  (whnf cost can shift — the agent flagged per-chapter whnf as a reason this *helps*).
- Don't reorganize the flat `Proofs/` namespace into per-net subdirs — high import-churn
  cost for low benefit; the README + naming conventions solve discoverability instead.
- This is presentation/onboarding work; it changes *no theorem statements* and should
  leave the axiom profile untouched. Re-run the axiom audit (`tests/AuditAxioms.lean`)
  after the StableHLO split to confirm.

## Related
- Structure audit (this session) — the full LeanMlir/ + jax/ map this doc distills.
- `planning/render_close_handoff.md` — the per-net stage progression vocabulary.
- blueprint chapters mirror the per-net proof chapters (Linear → … → ViT).
