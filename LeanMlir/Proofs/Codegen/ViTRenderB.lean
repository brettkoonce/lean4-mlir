module

public import LeanMlir.Proofs.Codegen.ViTRender
meta import LeanMlir.Proofs.Codegen.ViTRender -- shake: keep

@[expose] public section

/-! # ViT at the BATCHED index `N := B` — forward, backward and AdamW renders

The ViT peer of `ConvNeXtRenderB` / `ResNet34RenderB` / `MobileNetV2RenderB`, and the reason it
exists is the same one: **stochastic depth's mask is per-EXAMPLE**, and in the per-example-indexed
render (`ViTRender.lean`) a node denotes ONE example — `pretty B` lifts it across the batch, so the
node cannot see `j`. `vitTinyImagenetConfig` sets `dropPath 0.1` (24 sites, two per block).

**ON ViT THE INDEX COLLISION IS IN THE SOURCE TEXT, NOT ONLY IN THE SEMANTICS.** The per-example
renderer names its TOKEN axis `N` — `denseRowF {N a c}`, `clsSliceF {N D}`, `headSliceF {N heads d}`
— and a batched constructor names the BATCH `N`. Both are `Nat`, both appear multiplied, and the
swap type-checks in either direction. Every batched call below therefore passes the token count as
an EXPLICIT named argument (`(N := 197)`, `(tk := 196)`) and never positionally; the batch is `vbB`
and appears only as `pretty`'s argument and as `(N := vbB)` on the `*B` constructors.

The sharpest instance is `clsSlice`, which CONTRACTS `(tk+1)*D → D`. A render reading the batch as
the token axis takes `(N+1)*D → D` — it keeps ONE example and drops the rest — and at `N = tk` it
type-checks *and agrees*. `den_batchOp_clsSlice_per_example` is what pins those apart.

**What this file is: the writer of every ViT artifact but one.** The forward, the backward
traversal `vitBackAllB` and, through `ViTRender.vitAdamTrainStepText`, the AdamW/EMA train
steps.

**The one exception is `vit_train_step.mlir`**, the SGD-inline step, which `ViTRender` writes:
`vitBackAllB` has no fused-SGD arm (it emits the raw gradient only), and `ViTStepTie`'s
200-parameter tie is stated at exactly those bytes.

**The denotation differs from the per-example chain at the same bytes.** See the CLS-token
emission below: this chain's `denseBiasGradB (N := vbB)` sums the batch inside `den` where the
per-example one writes `(N := 1)` and lets `pretty B` lift outside the AST.
`Proofs.ViTFoldGB.clsGrad_denB` (in `ViTFoldGB`) is the theorem stated at it.

**The gate** (`lake build vit-fwd-b-tie`): the committed artifacts are this chain's, so the gate
renders the independent PER-EXAMPLE chain (`vitFwdRenderV`, `vitAdamTrainStepText`) and
requires it to emit `verified_mlir/vit_fwd.mlir` and `vit_adam_train_step.mlir` **byte for byte**. That is available *because* every batched form was built to emit
its per-example peer's text byte-for-byte and [`tests/TestBatchedEmitTie.lean`](https://github.com/brettkoonce/lean4-mlir/blob/main/tests/TestBatchedEmitTie.lean) pins each
batched form individually — so the whole-net claim is the per-form claim composed, and when it fails that file
localises which form did it in one run.
-/

open Proofs Proofs.StableHLO

namespace Proofs.StableHLO

/-! ## The batched shapes

Restated, not re-derived — `ViTRender`'s own `vEPS`/`vSCALE`/`vDEPTH` are shared (they stopped
being `private` for this file), but the shape numbers are spelled here so that a drift between the
two renderers fails the BYTE tie loudly rather than propagating silently. That is the same choice
`ConvNeXtRenderB` made and for the same reason.

ViT-Tiny: patch 16×16/s16 over 224² ⇒ **196 patch tokens, 197 with CLS**; `D = 192 = 3 heads × 64`;
MLP 768; depth 12. -/
-- **THE BATCH IS A PARAMETER.** It has to be one to render ViT's SHIPPING data-parallel artifact:
-- an ImageNet run loads the DP render, and the DP peer must be at batch **128** to match
-- `vitTinyImagenetConfig`.
--
-- It is threaded as a parameter NAMED `vbB` on purpose: all 134 uses in this file are function
-- BODIES, and the one name keeps every one of them byte-identical — at `vbB := 32` every committed
-- artifact must re-render unchanged.
--
-- ConvNeXt has the same shape (`cBS`, a private constant, 104 uses); making it a parameter is the
-- prerequisite for the stronger split-identity gate. Same move, and it is cheap: the bodies do not
-- move.
-- (`VitDims` and the Ti/S instances live in `ViTRender.lean`: the parameter-signature
-- builders there need them too, and this file imports that one.)



/-! ## The sites, one per per-example site in `ViTRender.lean` -/

/-- One **transformer block** forward, batched: LN1 → Q/K/V dense → per-head SDPA
    (slice → QKᵀ → scale → softmax → ·V → pad, summed) → out dense → +res → LN2 → fc1 → GELU →
    fc2 → +res.

    **THE TWO `matmulFB`s ARE THE POINT OF THE WHOLE INCREMENT.** `QKᵀ` and `·V` have BOTH
    operands per-example, where every other batched binary in the kit (`addVB`, `subB`) is
    pointwise-same-shape. `den_matmulFB_per_example` states what that means: example `k`'s output is
    `Qₖ·Kₖᵀ` — its own `Q` against its own `K`. A descriptor would hand every example operand 0's
    left factor, and a `den` reading the batched index as one big matrix would multiply the whole
    batch together; **both type-check and both emit the identical `dot_general`**. -/
def vBlockFwdB (gf : GeluForm) (V : VitDims) (vbB : Nat) (pfx xin : String) (drop : Option Nat := none)
    -- bf16 TRAILING and defaulted, the `wx`/`clip`/`sd` idiom — so every existing call site
    -- elaborates unchanged and every committed artifact re-renders byte-identically.
    -- It reaches the SIX matmuls and the TWO SDPA products only. LN, GELU, softmax, the
    -- transposes, the head slices/pads, the residual adds and the whole AdamW tail stay f32 —
    -- the same carve-out every bf16 render in this repo makes.
    (bf16 : Bool := false)
    -- **LayerNorm ε, as printed** — TRAILING and defaulted to `vEPS` (1e-5), so every committed
    -- artifact re-renders byte-identically. DeiT builds its blocks at 1e-6
    -- (`partial(nn.LayerNorm, eps=1e-6)`); the `eps0000001` variants pass `"1.0e-6"`. The
    -- certificates are generic in ε (`vit_block_tiedGB`/`vit_finalLN_tiedGB` take `epsStr` and the
    -- real ε separately, `ViTWholeBackCertifiedTieB` needs only `0 < ε`); as everywhere, nothing
    -- proves the string spells the real — the literal is trusted, at 1e-5 as at 1e-6.
    (eps : String := vEPS)
    -- **The attention softmax MAX-SHIFTED** (`softmaxRowShift` / `softmaxRowBackShiftB`),
    -- TRAILING and defaulted `false`, so every committed artifact re-renders byte-identically. The
    -- plain `exp` overflows f32 above a score of 88.72; the DeiT-recipe verified ViT-Ti hit 90.0
    -- at epoch 3 and went NaN (runs/2026-10-14-vit-deit-verified-nan-diag). Same function
    -- (`rowSoftmaxShiftFlat_eq`, `den_softmaxRowBackShiftB_eq`); variant marker `smx`.
    (smShift : Bool := false)
    -- **The query/key path in f32 inside a bf16 render**, TRAILING and defaulted `false`, so every
    -- committed artifact re-renders byte-identically. At `bf16 && qkF32` the Wq and Wk
    -- projections and each head's `Q·Kᵀ` are emitted as the f32 dots an f32 render emits; Wv, the
    -- `P·V` product, the out-projection and the MLP stay bf16. Measured on ViT-B at DeiT's recipe
    -- (2026-12-17, verified and JAX, the same epoch-3 state): the block-0 scores reach the
    -- thousands in warmup, a bf16 score at that size is rounded to steps the softmax cannot
    -- resolve, the early blocks' gradient is noise and the run sits at loss 6.75; with these
    -- sites in f32 it leaves the plateau, at +14% step time against +27% for all of attention.
    -- Variant marker `qkf32`, after `smx`. No effect at `bf16 := false`.
    (qkF32 : Bool := false) :
    StateM Proofs.StableHLO.EmitS (String × BSaves) := do
  let vbTok := V.tok
  let vbD := V.d
  let vbH := V.heads
  let vbHd := V.hd
  let vbM := V.m
  -- `drop = some i` is the BLOCK index; the two mask ordinals are `vitSiteIdx i 0` (attention) and
  -- `vitSiteIdx i 1` (MLP). They must be DIFFERENT inputs at the SAME keep — one mask per block
  -- halves the noise and no structural check sees it.
  let dpA := drop.map (fun i => dpName (vitSiteIdx i 0))
  let dpM := drop.map (fun i => dpName (vitSiteIdx i 1))
  let (c1, ln1) ← vecLnSiteB vbB V.tok V.d eps s!"%{pfx}g1" s!"%{pfx}bt1" xin
  -- the precision of the query/key sites: bf16 only where the render is and `qkF32` is not set
  let bfQK := bf16 && !qkF32
  let qkv := fun (bf : Bool) (w b : String) => pretty vbB (.batchOp (N := vbB)
      (.denseRowAt bf (N := vbTok) (a := vbD) (c := vbD) zrnd w b (0 : Mat vbD vbD)
          (0 : Vec vbD))
      (.operand ln1 (0 : Vec (vbB*(vbTok*vbD)))))
  let (cq, q) ← qkv bfQK s!"%{pfx}Wq" s!"%{pfx}bq"
  let (ck, k) ← qkv bfQK s!"%{pfx}Wk" s!"%{pfx}bk"
  let (cv, v) ← qkv bf16 s!"%{pfx}Wv" s!"%{pfx}bv"
  let mut code := c1 ++ cq ++ ck ++ cv
  let mut acc : String := ""
  let mut qss : Array String := #[]; let mut kss : Array String := #[]; let mut vss : Array String := #[]
  let mut scs : Array String := #[]; let mut sms : Array String := #[]
  for hh in [0:vbH] do
    -- `Nat.mod_lt` rather than `omega`, and the positivity comes from the RECORD: `vbH` is a field
    -- (omega sees an opaque `Nat`), so `by decide` cannot close `0 < V.heads` either. That is the
    -- whole reason `VitDims` carries `heads_pos`.
    let h : Fin vbH := ⟨hh % vbH, Nat.mod_lt _ V.heads_pos⟩
    let hslice := fun (src : String) => pretty vbB (.batchOp (N := vbB)
        (.headSlice (N := vbTok) (heads := vbH) (d := vbHd) h)
        (.operand src (0 : Vec (vbB*(vbTok*(vbH*vbHd))))))
    let (cqs, qs) ← hslice q
    let (cks, ks) ← hslice k
    let (cvs, vs) ← hslice v
    let (ckt, kt) ← pretty vbB (.batchOp (N := vbB) (.transpose (m := vbTok) (n := vbHd))
        (.operand ks (0 : Vec (vbB*(vbTok*vbHd)))))
    let (cmm, qk) ← pretty vbB (.matmulFBAt bfQK (N := vbB) (m := vbTok) (k := vbHd) (n := vbTok)
          zrnd
          (.operand qs (0 : Vec (vbB*(vbTok*vbHd))))
          (.operand kt (0 : Vec (vbB*(vbHd*vbTok)))))
    let (csc, sc) ← pretty vbB (.scaleB (N := vbB) (n := vbTok*vbTok) vSCALE 0
        (.operand qk (0 : Vec (vbB*(vbTok*vbTok)))))
    let (csm, sm) ← if smShift then
        pretty vbB (.batchOp (N := vbB) (.softmaxRowShift (m := vbTok) (n := vbTok))
          (.operand sc (0 : Vec (vbB*(vbTok*vbTok)))))
      else pretty vbB (.batchOp (N := vbB) (.softmaxRow (m := vbTok) (n := vbTok))
        (.operand sc (0 : Vec (vbB*(vbTok*vbTok)))))
    let (cpv, pv) ← pretty vbB (.matmulFBAt bf16 (N := vbB) (m := vbTok) (k := vbTok) (n := vbHd)
          zrnd
          (.operand sm (0 : Vec (vbB*(vbTok*vbTok))))
          (.operand vs (0 : Vec (vbB*(vbTok*vbHd)))))
    let (cpd, pd) ← pretty vbB (.batchOp (N := vbB)
        (.headPad (N := vbTok) (heads := vbH) (d := vbHd) h)
        (.operand pv (0 : Vec (vbB*(vbTok*vbHd)))))
    code := code ++ cqs ++ cks ++ cvs ++ ckt ++ cmm ++ csc ++ csm ++ cpv ++ cpd
    qss := qss.push qs; kss := kss.push ks; vss := vss.push vs; scs := scs.push sc; sms := sms.push sm
    if hh == 0 then
      acc := pd
    else
      let (cad, s) ← pretty vbB (.addVB (.operand acc (0 : Vec (vbB*(vbTok*vbD))))
          (.operand pd (0 : Vec (vbB*(vbTok*vbD)))))
      code := code ++ cad; acc := s
  let (co, o) ← pretty vbB (.batchOp (N := vbB)
      (.denseRowAt bf16 (N := vbTok) (a := vbD) (c := vbD) zrnd s!"%{pfx}Wo" s!"%{pfx}bo"
          (0 : Mat vbD vbD) (0 : Vec vbD))
      (.operand acc (0 : Vec (vbB*(vbTok*vbD)))))
  -- SITE 1 of 2: the ATTENTION branch, between the out-dense and the skip add. The reference's
  -- `x = x + _drop_branch(mhsa(…), ka, keep_prob)` — the drop scales `mhsa`, never `x`.
  let (cdA, oD) ← match dpA with
    | some m => pretty vbB (.dropPathB (N := vbB) (n := vbTok*vbD) m (fun _ => 0 : Vec vbB)
                              (.operand o (0 : Vec (vbB*(vbTok*vbD)))))
    | none   => pure ("", o)
  let (ch, hres) ← pretty vbB (.addVB (.operand xin (0 : Vec (vbB*(vbTok*vbD))))
      (.operand oD (0 : Vec (vbB*(vbTok*vbD)))))
  let (c2, ln2) ← vecLnSiteB vbB V.tok V.d eps s!"%{pfx}g2" s!"%{pfx}bt2" hres
  let (cf1, f1) ← pretty vbB (.batchOp (N := vbB)
      (.denseRowAt bf16 (N := vbTok) (a := vbD) (c := vbM) zrnd s!"%{pfx}Wfc1" s!"%{pfx}bfc1"
          (0 : Mat vbD vbM) (0 : Vec vbM))
      (.operand ln2 (0 : Vec (vbB*(vbTok*vbD)))))
  let (cg, g) ← pretty vbB (.batchOp (N := vbB) (.gelu gf (n := vbTok*vbM))
      (.operand f1 (0 : Vec (vbB*(vbTok*vbM)))))
  let (cf2, f2) ← pretty vbB (.batchOp (N := vbB)
      (.denseRowAt bf16 (N := vbTok) (a := vbM) (c := vbD) zrnd s!"%{pfx}Wfc2" s!"%{pfx}bfc2"
          (0 : Mat vbM vbD) (0 : Vec vbD))
      (.operand g (0 : Vec (vbB*(vbTok*vbM)))))
  -- SITE 2 of 2: the MLP branch, between fc2 and the skip add.
  let (cdM, f2D) ← match dpM with
    | some m => pretty vbB (.dropPathB (N := vbB) (n := vbTok*vbD) m (fun _ => 0 : Vec vbB)
                              (.operand f2 (0 : Vec (vbB*(vbTok*vbD)))))
    | none   => pure ("", f2)
  let (cr, bout) ← pretty vbB (.addVB (.operand hres (0 : Vec (vbB*(vbTok*vbD))))
      (.operand f2D (0 : Vec (vbB*(vbTok*vbD)))))
  pure (code ++ co ++ cdA ++ ch ++ c2 ++ cf1 ++ cg ++ cf2 ++ cdM ++ cr,
    { xin, ln1, qss, kss, vss, scs, sms, att := acc, hres, ln2, f1, g, bout })

/-- **The depth-12 ViT-Tiny forward at the batched index.** Node for node the same chain
    `vitFwd12` emits — patch embed (16×16/s16, 196 patches + CLS + pos) → 12 blocks → final
    vector-LN → CLS slice → dense head.

    Every node is a `batchOp`/`*B` form, so `den` is a `batchMap`/`batchMapAux` at `N := vbB` and
    the batch is an index of the AST rather than a number only `pretty` knows. That is the entire
    content of the move; the emitted text is unchanged, which the tie checks. -/
def vitFwd12B (gf : GeluForm) (V : VitDims) (vbB : Nat) (nClasses : Nat) (sd : Bool := false)
    -- bf16 TRAILING, per the same rule. The classifier head below stays f32 in every net —
    -- one `[192,1000]` dense against 12 blocks of six, and it is where the loss is read.
    (bf16 : Bool := false)
    -- **`bf16Conv` IS A SEPARATE AXIS FROM `bf16`, AND ON ViT IT MUST BE `false`** — measured,
    -- not assumed. See `vitBackAllB`'s note: the stem's WEIGHT GRADIENT has no usable bf16 cuDNN
    -- kernel at ViT's shape and costs more than every dot in the net gains. The name matches the
    -- JAX side's own per-net knob (`TrainConfig.bf16Conv`), which has always been separate from
    -- `bf16` for exactly this class of reason.
    (bf16Conv : Bool := false)
    -- LayerNorm ε, `vBlockFwdB`'s; it reaches all 25 LN sites (2 per block + the final one).
    (eps : String := vEPS)
    -- `vBlockFwdB`'s, to all 12 blocks.
    (smShift : Bool := false)
    -- `vBlockFwdB`'s, to all 12 blocks.
    (qkF32 : Bool := false) :
    StateM Proofs.StableHLO.EmitS (String × FwdSaves) := do
  let vbTk := V.tk
  let vbTok := V.tok
  let vbD := V.d
  -- **The 16×16/s16 patchify stem — the ONE `convolution` in this net**, and therefore the one
  -- op here that takes the conv emit shape (bf16-TYPED result + convert) rather than the dot one.
  let (ce, embed) ← pretty vbB (.batchOp (N := vbB)
      (.patchEmbedAt (bf16 && bf16Conv) (ic := 3) (H := 224) (W := 224) (P := 16) (N := vbTk)
          (D := vbD) zrnd "%wConv" "%bConv" "%cls" "%pos"
          (0 : Kernel4 vbD 3 16 16) (0 : Vec vbD) (0 : Vec vbD) (0 : Mat vbTok vbD))
      (.operand "%x" (0 : Vec (vbB*(3*224*224)))))
  let mut code := ce
  let mut cur := embed
  let mut blocks : Array BSaves := #[]
  for i in [0:vDEPTH] do
    let (cb, sv) ← vBlockFwdB gf V vbB s!"b{i}_" cur (if sd then some i else none) bf16 eps smShift qkF32
    code := code ++ cb; cur := sv.bout; blocks := blocks.push sv
  let (cf, fl) ← vecLnSiteB vbB V.tok V.d eps "%gF" "%btF" cur
  -- `(N := vbTk)` is the PATCH count (196), so the operand's token axis is 197 and the result is
  -- one `[192]` row per example. Passing the batch here instead type-checks and keeps example 0.
  let (cs, sl) ← pretty vbB (.batchOp (N := vbB) (.clsSlice (N := vbTk) (D := vbD))
      (.operand fl (0 : Vec (vbB*(vbTok*vbD)))))
  let (cl, logits) ← pretty vbB (.batchOp (N := vbB)
      (.dense "%Wc" "%bc" (0 : Mat vbD nClasses) (0 : Vec nClasses))
      (.operand sl (0 : Vec (vbB*vbD))))
  pure (code ++ cf ++ cs ++ cl, { blocks, flnIn := cur, clsTok := sl, logits })

/-- **`@vit_fwd` from the batched chain** — the batched-index peer of `vitFwdRenderV`, same
    signature (200 parameters at ViT-Tiny) and same `%x`. It writes every committed ViT forward:
    `vit_fwd.mlir`, `vit_drop_fwd.mlir`, `vitin_fwd.mlir`, `vitin_drop_fwd.mlir`, `vitsin_fwd.mlir`,
    `vitsin_drop_fwd.mlir` and `vitbin_fwd.mlir`. `vit-fwd-b-tie` renders `@vit_fwd` with the
    per-example `vitFwdRenderV` and compares it with the committed `vit_fwd.mlir` byte for byte. -/
def vitFwdRenderB (gf : GeluForm) (funcName : String := "vit_fwd_b") (nClasses : Nat := 10)
    -- TRAILING.
    (sd : Bool := false)
    -- `vbB` LAST and defaulted, so every existing positional call site is untouched and the
    -- committed artifacts re-render byte-identically at 32. See the note on `vbB` above.
    (vbB : Nat := 32) (V : VitDims := vitTiDims)
    -- bf16, and NO bf16 forward artifact is written — exactly ConvNeXt's choice. The parameter
    -- exists so this render can be tied against a bf16 train step if one ever
    -- needs a `forward ⊂ train-step` partner; writing an artifact nothing loads is the
    -- silent-hyperparameter hazard this file warns about two comments up.
    (bf16 : Bool := false) (bf16Conv : Bool := false)
    -- LayerNorm ε (`vBlockFwdB`'s note). A train step at a non-default ε needs its OWN forward
    -- at that ε (`<slug>_<variant>_fwd.mlir`), or the trainer scores a different net;
    -- `checkLnEpsWorld` refuses that pairing.
    (eps : String := vEPS)
    -- `vBlockFwdB`'s. A `smx` train step scores through a `smx` forward: the eval forward has
    -- the same overflow.
    (smShift : Bool := false) : String :=
  let vbTok := V.tok
  let vbD := V.d
  let (body, sv) := (vitFwd12B gf V vbB nClasses sd bf16 bf16Conv eps smShift).run' (0, [])
  let res := sv.logits
  -- `fun i => blkArgSig i V`, NOT `.map blkArgSig`: the bare form passes only `i` and lets
  -- `V` fall back to its Tiny default, which renders a ViT-S body under a ViT-Tiny block
  -- signature. It type-checks and the artifact is wrong.
  let blkSigs := String.intercalate ", " ((List.range vDEPTH).map (fun i => blkArgSig i V))
  let argSig := s!"%x: {ty [vbB, 3*224*224]}, %wConv: {ty [vbD,3,16,16]}, %bConv: {ty [vbD]}, " ++
    s!"%cls: {ty [vbD]}, %pos: {ty [vbTok,vbD]}, " ++ blkSigs ++
    s!", %gF: {ty [vbD]}, %btF: {ty [vbD]}, %Wc: {ty [vbD,nClasses]}, %bc: {ty [nClasses]}" ++
    -- The mask inputs go LAST, after every parameter, matching the train step and the driver's
    -- blob layout. Mid-list they would capture an existing positional slot.
    vitDropSig vbB sd
  "module @m {\n" ++ s!"  func.func @{funcName}({argSig}) -> {ty [vbB, nClasses]} " ++ "{\n" ++
  "    %one = stablehlo.constant dense<1.0> : tensor<f32>\n" ++
  "    %zero = stablehlo.constant dense<0.0> : tensor<f32>\n" ++
  "    %sc = stablehlo.constant dense<0.0> : tensor<f32>\n" ++
  body ++ s!"    return {res} : {ty [vbB, nClasses]}\n" ++ "  }\n}\n"

end Proofs.StableHLO

-- ════════════════════════════════════════════════════════════════════════════════════════
-- § The BACKWARD at `N := B` — node-by-node reverse of `vBlockFwdB`/`vitFwd12B`
-- ════════════════════════════════════════════════════════════════════════════════════════
--
-- **AdamW only, deliberately**, exactly as `ConvNeXtRenderB` is. The per-example traversal serves
-- both renders off one `adam` flag; this one does not, because the SGD path bakes `lr` as a literal
-- where AdamW takes it as a runtime `%lr` operand, and an SGD render at the batched index is not
-- something any config asks for. Adding the flag later is cheap; adding an artifact nobody loads is
-- the silent-hyperparameter hazard.
--
-- THREE OPS CHANGE THEIR `N` FROM 1 TO THE BATCH AND EMIT THE SAME TEXT. `denseBiasGradB`,
-- `shiftB` and `divConstB` are written `(N := 1)` in the per-example render — a batch-unit
-- convention used nowhere else. Their emits read the width off `n` and ignore `N`, so the
-- text is identical either way; what changes is the DENOTATION, and for `denseBiasGradB` it changes
-- from "sum one thing" to "sum the batch", which is what a shared parameter's gradient must be.
-- That is the entire batched-index move in one line, and it is invisible to the byte tie.

namespace Proofs.StableHLO

/-- One **vector-LN backward** site, batched. Returns `(code, dxin, dγ, dβ)`. -/
def vlnBackB (V : VitDims) (vbB : Nat) (gName _btName xin dyOut : String)
    (eps : String := vEPS) :
    StateM Proofs.StableHLO.EmitS (String × String × String × String) := do
  let vbTok := V.tok
  let vbD := V.d
  let (cb, nb) ← pretty vbB (.rowDenseBiasGradB (N := vbB) (R := vbTok) (c := vbD)
      (.operand dyOut (0 : Vec (vbB*(vbTok*vbD)))))
  let (cg, ng) ← pretty vbB (.veclnGammaGradB (N := vbB) (R := vbTok) (D := vbD) xin eps 0
      (0 : Vec (vbB*(vbTok*vbD))) (.operand dyOut (0 : Vec (vbB*(vbTok*vbD)))))
  let (cs, da) ← pretty vbB (.batchOp (N := vbB)
      (.rowScale (m := vbTok) (n := vbD) gName (0 : Vec vbD))
      (.operand dyOut (0 : Vec (vbB*(vbTok*vbD)))))
  let (cn, dx) ← pretty vbB (.lnRowBackB (N := vbB) (m := vbTok) (n := vbD) "%one" xin eps 0 1
      (0 : Vec (vbB*(vbTok*vbD))) (.operand da (0 : Vec (vbB*(vbTok*vbD)))))
  pure (cb ++ cg ++ cs ++ cn, dx, ng, nb)

/-- One **transformer block backward**, batched. Returns `(code, dxin, the 16 gradient SSAs in
    `blkArgSig` order)`.

    The per-head SDPA backward is where `matmulFB` earns the increment: `dsm = dpv·vsᵀ`,
    `dvs = smᵀ·dpv`, `dqs = dqk·ks`, `dkt = qsᵀ·dqk` — four matmuls, every one with BOTH operands
    per-example. A descriptor would pair example `k`'s cotangent with example 0's saved activation:
    it type-checks, it emits the identical `dot_general`, and it trains. -/
def vBlockBackB (gf : GeluForm) (V : VitDims) (vbB : Nat) (pfx : String) (sv : BSaves) (dyOut : String)
    (drop : Option Nat := none)
    -- bf16 TRAILING. It reaches the six input-VJPs, the six WEIGHT gradients and the four SDPA
    -- backward matmuls. Every BIAS gradient beside them stays f32, in this net as in all six:
    -- `Σ dy` is a reduction, not a contraction, and there is nothing for a tensor core to do.
    -- And the backward is where the money is — it is the larger share of a conv step, and a
    -- forward-only arm measured close to no gain. A render that flipped only `vBlockFwdB` would
    -- look wired and buy almost nothing.
    (bf16 : Bool := false)
    -- LayerNorm ε, the forward's (`vBlockFwdB`); both LN backward sites read it.
    (eps : String := vEPS)
    -- `vBlockFwdB`'s: the backward recomputes `p` from the saved scores, so it overflows where
    -- the forward does.
    (smShift : Bool := false)
    -- `vBlockFwdB`'s: here it reaches the two score-gradient products of each head
    -- (`dqs = dqk·ks`, `dkt = qsᵀ·dqk`) and Wq's and Wk's input-VJP and weight gradient, the
    -- backward of exactly the sites the forward keeps f32. `dsm` and `dvs` stay bf16.
    (qkF32 : Bool := false) : StateM Proofs.StableHLO.EmitS (String × String × List String) := do
  let bfQK := bf16 && !qkF32
  let vbTok := V.tok
  let vbD := V.d
  let vbH := V.heads
  let vbHd := V.hd
  let vbM := V.m
  let p := pfx
  let zTok : Vec (vbB*(vbTok*vbD)) := fun _ => 0
  let dpA := drop.map (fun i => dpName (vitSiteIdx i 0))
  let dpM := drop.map (fun i => dpName (vitSiteIdx i 1))
  -- ─ MLP sublayer back ─
  -- THE DROP'S BACKWARD IS THE SAME OP AT THE SAME MASK (`Proofs.dropPath_vjp_is_self`).
  -- IT FEEDS **THREE** CONSUMERS AND THE SKIP FAN-IN MUST NOT BE ONE OF THEM. `bout = hres + s⊙f2`
  -- ⇒ `df2 = s ⊙ dyOut` and `dhres ⊇ dyOut` RAW. All three of fc2's input-VJP, its weight gradient
  -- and its bias gradient read the cotangent at the fc2 OUTPUT, so all three take the dropped one.
  -- ConvNeXt's LayerScale-γ hazard (one consumer) with the count multiplied: feeding any of them
  -- the undropped cotangent type-checks, trains and descends.
  let (cdM, dyD) ← match dpM with
    | some m => pretty vbB (.dropPathB (N := vbB) (n := vbTok*vbD) m (fun _ => 0 : Vec vbB)
                              (.operand dyOut zTok))
    | none   => pure ("", dyOut)
  let (c1, dg) ← pretty vbB (.batchOp (N := vbB)
      (.denseRowBackAt bf16 (rows := vbTok) (a := vbM) (c := vbD) zrnd s!"%{p}Wfc2"
          (0 : Mat vbM vbD))
      (.operand dyD zTok))
  let (c2, nWfc2) ← pretty vbB (.rowDenseWeightGradBAt bf16 (N := vbB) (tk := vbTok) (a := vbM)
        (c := vbD) zrnd
        sv.g (0 : Vec (vbB*(vbTok*vbM))) (.operand dyD zTok))
  let (c3, nbfc2) ← pretty vbB (.rowDenseBiasGradB (N := vbB) (R := vbTok) (c := vbD)
      (.operand dyD zTok))
  let (c4, df1) ← pretty vbB (.geluBackB gf sv.f1 (0 : Vec (vbB*(vbTok*vbM)))
      (.operand dg (0 : Vec (vbB*(vbTok*vbM)))))
  let (c5, dln2) ← pretty vbB (.batchOp (N := vbB)
      (.denseRowBackAt bf16 (rows := vbTok) (a := vbD) (c := vbM) zrnd s!"%{p}Wfc1"
          (0 : Mat vbD vbM))
      (.operand df1 (0 : Vec (vbB*(vbTok*vbM)))))
  let (c6, nWfc1) ← pretty vbB (.rowDenseWeightGradBAt bf16 (N := vbB) (tk := vbTok) (a := vbD)
        (c := vbM) zrnd
        sv.ln2 zTok (.operand df1 (0 : Vec (vbB*(vbTok*vbM)))))
  let (c7, nbfc1) ← pretty vbB (.rowDenseBiasGradB (N := vbB) (R := vbTok) (c := vbM)
      (.operand df1 (0 : Vec (vbB*(vbTok*vbM)))))
  let (c8, dhresLn2, ng2, nbt2) ← vlnBackB V vbB s!"%{p}g2" s!"%{p}bt2" sv.hres dln2 eps
  let (c9, dhres) ← pretty vbB (.addVB (.operand dyOut zTok) (.operand dhresLn2 zTok))
  -- ─ Attention sublayer back ─
  -- The ATTENTION branch's site, same shape: `hres = xin + s⊙o` ⇒ `do = s ⊙ dhres`, and the
  -- res₁ fan-in below keeps the RAW `dhres`.
  let (cdA, dhD) ← match dpA with
    | some m => pretty vbB (.dropPathB (N := vbB) (n := vbTok*vbD) m (fun _ => 0 : Vec vbB)
                              (.operand dhres zTok))
    | none   => pure ("", dhres)
  let (c10, dacc) ← pretty vbB (.batchOp (N := vbB)
      (.denseRowBackAt bf16 (rows := vbTok) (a := vbD) (c := vbD) zrnd s!"%{p}Wo"
          (0 : Mat vbD vbD))
      (.operand dhD zTok))
  let (c11, nWo) ← pretty vbB (.rowDenseWeightGradBAt bf16 (N := vbB) (tk := vbTok) (a := vbD)
        (c := vbD) zrnd
        sv.att zTok (.operand dhD zTok))
  let (c12, nbo) ← pretty vbB (.rowDenseBiasGradB (N := vbB) (R := vbTok) (c := vbD)
      (.operand dhD zTok))
  let mut code := cdM ++ c1 ++ c2 ++ c3 ++ c4 ++ c5 ++ c6 ++ c7 ++ c8 ++ c9 ++ cdA ++ c10 ++ c11 ++ c12
  let mut dqAcc : String := ""; let mut dkAcc : String := ""; let mut dvAcc : String := ""
  let zHd : Vec (vbB*(vbTok*vbHd)) := fun _ => 0
  let zAtt : Vec (vbB*(vbTok*vbTok)) := fun _ => 0
  let zHdT : Vec (vbB*(vbHd*vbTok)) := fun _ => 0
  for hh in [0:vbH] do
    let h : Fin vbH := ⟨hh % vbH, Nat.mod_lt _ V.heads_pos⟩
    let (ca, dpv) ← pretty vbB (.batchOp (N := vbB)
        (.headSlice (N := vbTok) (heads := vbH) (d := vbHd) h)
        (.operand dacc (0 : Vec (vbB*(vbTok*(vbH*vbHd))))))
    let (cb, vsT) ← pretty vbB (.batchOp (N := vbB) (.transpose (m := vbTok) (n := vbHd))
        (.operand (sv.vss[hh]!) zHd))
    let (cc, dsm) ← pretty vbB (.matmulFBAt bf16 (N := vbB) (m := vbTok) (k := vbHd) (n := vbTok)
          zrnd
          (.operand dpv zHd) (.operand vsT zHdT))
    let (cd, smT) ← pretty vbB (.batchOp (N := vbB) (.transpose (m := vbTok) (n := vbTok))
        (.operand (sv.sms[hh]!) zAtt))
    let (ce, dvs) ← pretty vbB (.matmulFBAt bf16 (N := vbB) (m := vbTok) (k := vbTok) (n := vbHd)
          zrnd
          (.operand smT zAtt) (.operand dpv zHd))
    -- Each example's softmax backward reads its own saved scores
    -- (`den_softmaxRowBackB_per_example`), as each `matmulFB` reads its own operands.
    let (cf, dsc) ← if smShift then
        pretty vbB (.softmaxRowBackShiftB (N := vbB) (m := vbTok) (n := vbTok)
          (sv.scs[hh]!) zAtt (.operand dsm zAtt))
      else pretty vbB (.softmaxRowBackB (N := vbB) (m := vbTok) (n := vbTok)
        (sv.scs[hh]!) zAtt (.operand dsm zAtt))
    let (cg2, dqk) ← pretty vbB (.scaleB (N := vbB) (n := vbTok*vbTok) vSCALE 0
        (.operand dsc zAtt))
    let (ch, dqs) ← pretty vbB (.matmulFBAt bfQK (N := vbB) (m := vbTok) (k := vbTok) (n := vbHd)
          zrnd
          (.operand dqk zAtt) (.operand (sv.kss[hh]!) zHd))
    let (ci, qsT) ← pretty vbB (.batchOp (N := vbB) (.transpose (m := vbTok) (n := vbHd))
        (.operand (sv.qss[hh]!) zHd))
    let (cj, dkt) ← pretty vbB (.matmulFBAt bfQK (N := vbB) (m := vbHd) (k := vbTok) (n := vbTok)
          zrnd
          (.operand qsT zHdT) (.operand dqk zAtt))
    let (ck, dks) ← pretty vbB (.batchOp (N := vbB) (.transpose (m := vbHd) (n := vbTok))
        (.operand dkt zHdT))
    let hpad := fun (src : String) => pretty vbB (.batchOp (N := vbB)
        (.headPad (N := vbTok) (heads := vbH) (d := vbHd) h) (.operand src zHd))
    let (cl, dqH) ← hpad dqs
    let (cm, dkH) ← hpad dks
    let (cn, dvH) ← hpad dvs
    code := code ++ ca ++ cb ++ cc ++ cd ++ ce ++ cf ++ cg2 ++ ch ++ ci ++ cj ++ ck ++ cl ++ cm ++ cn
    if hh == 0 then
      dqAcc := dqH; dkAcc := dkH; dvAcc := dvH
    else
      let (cq, dqs2) ← pretty vbB (.addVB (.operand dqAcc zTok) (.operand dqH zTok))
      let (cr, dks2) ← pretty vbB (.addVB (.operand dkAcc zTok) (.operand dkH zTok))
      let (cs, dvs2) ← pretty vbB (.addVB (.operand dvAcc zTok) (.operand dvH zTok))
      code := code ++ cq ++ cr ++ cs; dqAcc := dqs2; dkAcc := dks2; dvAcc := dvs2
  -- Q/K/V dense backward
  let qkvBack := fun (bf : Bool) (w acc : String) => do
    let (c1', dln) ← pretty vbB (.batchOp (N := vbB)
        (.denseRowBackAt bf (rows := vbTok) (a := vbD) (c := vbD) zrnd w (0 : Mat vbD vbD))
        (.operand acc zTok))
    let (c2', nW) ← pretty vbB (.rowDenseWeightGradBAt bf (N := vbB) (tk := vbTok) (a := vbD)
          (c := vbD) zrnd
          sv.ln1 zTok (.operand acc zTok))
    let (c3', nb') ← pretty vbB (.rowDenseBiasGradB (N := vbB) (R := vbTok) (c := vbD)
        (.operand acc zTok))
    pure (c1' ++ c2' ++ c3', dln, nW, nb')
  let (cQ, dln1q, nWq, nbq) ← qkvBack bfQK s!"%{p}Wq" dqAcc
  let (cK, dln1k, nWk, nbk) ← qkvBack bfQK s!"%{p}Wk" dkAcc
  let (cV, dln1v, nWv, nbv) ← qkvBack bf16 s!"%{p}Wv" dvAcc
  let (cs1, dln1a) ← pretty vbB (.addVB (.operand dln1q zTok) (.operand dln1k zTok))
  let (cs2, dln1) ← pretty vbB (.addVB (.operand dln1a zTok) (.operand dln1v zTok))
  let (cl1, dxinLn1, ng1, nbt1) ← vlnBackB V vbB s!"%{p}g1" s!"%{p}bt1" sv.xin dln1 eps
  let (cx, dxin) ← pretty vbB (.addVB (.operand dhres zTok) (.operand dxinLn1 zTok))
  let names := [ng1, nbt1, nWq, nbq, nWk, nbk, nWv, nbv, nWo, nbo, ng2, nbt2,
                nWfc1, nbfc1, nWfc2, nbfc2]
  pure (code ++ cQ ++ cK ++ cV ++ cs1 ++ cs2 ++ cl1 ++ cx, dxin, names)

/-- **The whole-net batched traversal** — forward + cotangent + all 200 parameter gradients, the
    batched peer of `vitBackAll bs nClasses lrStr true (some …)`. Returns
    `(code, gradients-in-func-arg-order, softmaxSSA)`, the same shape, so the AdamW tail in
    `ViTRender.lean` can consume either. -/
def vitBackAllB (gf : GeluForm) (vbB : Nat) (nClasses : Nat) (smooth : Option (String × String × String) := none)
    (sd : Bool := false) (V : VitDims := vitTiDims)
    -- bf16, TRAILING and defaulted, so every existing render is byte-identical.
    -- The loss, the softmax, the label smoothing, the classifier head and its two gradients, the
    -- LN/GELU/softmax backwards, every bias gradient, the global-norm clip and the whole AdamW tail
    -- stay f32 — the carve-out every bf16 render in this repo makes. Those
    -- carve-outs are NOT a fixed tax: they cost MobileNetV2 nothing and EfficientNet-B0 almost
    -- everything, so what they cost ViT is a question for the measurement, not for this comment.
    (bf16 : Bool := false)
    -- **ViT'S TWO CONVOLUTIONS GET THEIR OWN FLAG AND IT DEFAULTS TO `false`. MEASURED.**
    -- Turning the stem and its weight gradient bf16 alongside the dots makes the whole step
    -- nearly twice as SLOW as f32, and an `nsys` profile says why in one line: the
    -- bf16 arm's `__cudnn$convBackwardFilter` lowers to
    -- `sm80_xmma_wgrad_implicit_gemm_indexed_bf16bf16_bf16f32_f32_nhwckrsc_nhwc_*`, several times
    -- slower than the f32 arm's same op, which lowers to `conv2d_grouped_direct_kernel<float>`
    -- (planning/archive/bf16_renderer.md §19).
    --
    -- The shape is why. This wgrad is the transpose trick — `[3,B,224,224] × [192,B,209,209]`
    -- with the DILATED cotangent as the filter — so cuDNN sees a 209×209 window. It has a direct
    -- f32 kernel for that and no bf16 one, so bf16 falls back to implicit GEMM over a window 170×
    -- larger than any real kernel, plus an NCHW→NHWC layout transform.
    --
    -- **THIS IS THE DEPTHWISE LESSON ON A NEW OP**: the bf16 gate proves the operands are bf16; it
    -- proves NOTHING about whether cuDNN picked a good kernel for the shape.
    (bf16Conv : Bool := false)
    -- And the stem's FORWARD is split from its WEIGHT GRADIENT, because the two do not behave the
    -- same and lumping them would have hidden which one costs. See the probe numbers below.
    (bf16ConvW : Bool := false)
    -- LayerNorm ε (`vBlockFwdB`'s note), one string for the forward AND the backward, so the two
    -- halves of the step cannot disagree on it.
    (eps : String := vEPS)
    -- The max-shifted attention softmax (`vBlockFwdB`'s note), one flag for both halves, for
    -- `eps`'s reason.
    (smShift : Bool := false)
    -- The f32 query/key path (`vBlockFwdB`'s note), one flag for both halves.
    (qkF32 : Bool := false) :
    StateM Proofs.StableHLO.EmitS (String × List String × String) := do
    let vbTk := V.tk
    let vbTok := V.tok
    let vbD := V.d
    let (fwd, sv) ← vitFwd12B gf V vbB nClasses sd bf16 bf16Conv eps smShift qkF32
    let zCls : Vec (vbB*nClasses) := fun _ => 0
    let (cSm, nSm) ← pretty vbB (.batchOp (N := vbB) (.softmaxDiv (n := nClasses))
        (.batchOp (N := vbB) (.expe (n := nClasses)) (.operand sv.logits zCls)))
    -- The softmax above, then `smoothedCotB`: together `pretty` of `smoothedLossCotGraphDiv`.
    let (cD, nDy) ← match smooth with
      | none => pretty vbB (.subB (.operand nSm zCls) (.operand "%onehot" zCls))
      | some (aStr, negAK, bStr) => smoothedCotB vbB nClasses aStr negAK bStr nSm
    let cDy := cSm ++ cD
    -- head
    let (cDc, dcls) ← pretty vbB (.batchOp (N := vbB)
        (.dotOut (m := vbD) (n := nClasses) "%Wc" (0 : Mat vbD nClasses)) (.operand nDy zCls))
    let (cWc, nWc) ← pretty vbB (.weightGradB (N := vbB) (m := vbD) (n := nClasses) sv.clsTok
        (0 : Vec (vbB*vbD)) (.operand nDy zCls))
    let (cbc, nbc) ← pretty vbB (.biasGradB (N := vbB) (n := nClasses) (.operand nDy zCls))
    let (cPad, dfln) ← pretty vbB (.batchOp (N := vbB) (.clsPad (N := vbTk) (D := vbD))
        (.operand dcls (0 : Vec (vbB*vbD))))
    let (cFln, dflnIn, ngF, nbtF) ← vlnBackB V vbB "%gF" "%btF" sv.flnIn dfln eps
    let mut code := fwd ++ cDy ++ cDc ++ cWc ++ cbc ++ cPad ++ cFln
    let mut dcur := dflnIn
    let mut blkNames : Array (List String) := #[]
    for j in [0:vDEPTH] do
      let i := vDEPTH - 1 - j
      let (cb, dx, names) ← vBlockBackB gf V vbB s!"b{i}_" (sv.blocks[i]!) dcur
        (if sd then some i else none) bf16 eps smShift qkF32
      code := code ++ cb; dcur := dx; blkNames := blkNames.push names
    -- patch-embed params
    let zTok : Vec (vbB*(vbTok*vbD)) := fun _ => 0
    -- **The stem weight grad — ViT's second and last `convolution`.** There is no
    -- `patchEmbedBack` in this traversal and therefore no bf16 twin of one: the stem's input is
    -- `%x`, so it has no input gradient. ConvNeXt's `convStride4` exactly, and the reason
    -- this net needs six ops rather than seven.
    let (cwC, nwConv) ← pretty vbB (.patchEmbedWeightGradBAt (bf16 && bf16ConvW) (N := vbB)
        (ic := 3) (H := 224) (W := 224) (P := 16) (tk := vbTk) (D := vbD) zrnd "%ximg"
        (0 : Vec (vbB*(3*224*224))) (.operand dcur zTok))
    let (cbC, nbConv) ← pretty vbB (.patchEmbedBiasGradB (N := vbB) (tk := vbTk) (c := vbD)
        (.operand dcur zTok))
    let (cClSl, dclsRow) ← pretty vbB (.batchOp (N := vbB) (.clsSlice (N := vbTk) (D := vbD))
        (.operand dcur zTok))
    -- THE ONE LINE WHERE `N := 1 → N := vbB` CHANGES THE FUNCTION. The CLS token is ONE shared
    -- `[192]` parameter, so its gradient is the sum of every example's CLS-row cotangent. The
    -- per-example render writes `(N := 1)` and gets "sum one thing" — correct there, because
    -- `pretty B` does the batch lift outside the AST. Here the AST owns the batch, so the sum
    -- must be over it. Same emitted text either way (the emit reduces the `B` axis); the byte tie
    -- cannot see this and `den_rowDenseBiasGradB_at_one`'s argument is why.
    let (cCl, ncls) ← pretty vbB (.denseBiasGradB (N := vbB) (c := vbD)
        (.operand dclsRow (0 : Vec (vbB*vbD))))
    -- The positional table is shared too, so its gradient sums the batch; at `N = 1` that sum
    -- has one term (`den_posEmbedGradB_at_one`), so only a gate at `N > 1` sees it.
    let (cPo, npos) ← pretty vbB (.posEmbedGradB (N := vbB) (tk := vbTk) (D := vbD)
        (.operand dcur zTok))
    let blkOutOrdered := (List.range vDEPTH).flatMap (fun i => blkNames[vDEPTH - 1 - i]!)
    pure (code ++ cwC ++ cbC ++ cClSl ++ cCl ++ cPo,
          [nwConv, nbConv, ncls, npos] ++ blkOutOrdered ++ [ngF, nbtF, nWc, nbc], nSm)

end Proofs.StableHLO

namespace Proofs.StableHLO

/-- **The ViT-Tiny AdamW train step at the batched index.** It is the SAME renderer the
    per-example path uses — `vitAdamTrainStepText` with `traversal` pointed at `vitBackAllB` —
    not a copy.

    That is possible because the AdamW tail is entirely **parameter-space**: `adamMNextF`,
    `adamVNextF`, `adamWParamF`, `gradSumSqAccF` and `clipScaleF` are indexed by the parameter's own
    size and never see the batch. So "the AdamW tail at the batched index" is no work at all — the
    batch is already factored out of it by the ops' own shapes, and the only thing that moves
    is which traversal produced the gradients. ConvNeXt's AdamW tail is the same, and it
    generalises: the optimizer is where the batch has already been summed away. -/
def vitAdamTrainStepBText (gf : GeluForm) (funcName : String := "vit_adam_train_step_b")
    (bStr : String := "32.0") (replicas : Nat := 1) (nClasses : Nat := 10)
    (alpha : Float := 0.1) (ema : Bool := false)
    (wdExclude : Bool := false) (wdStr : String := "0.0001")
    (clip : Bool := false) (clipStr : String := "1.0") (sd : Bool := false)
    -- LAST and defaulted, for `vitFwdRenderB`'s reason.
    (vbB : Nat := 32) (V : VitDims := vitTiDims)
    -- bf16, TRAILING and defaulted.
    -- **ViT's ENTRY-NAME ROUTE IS THE THIRD ONE, NOT THE FIRST TWO.** `cnxAdamVariant` DERIVES
    -- ConvNeXt's entry name from its variant, so a flag that misses that call writes a mismatched
    -- artifact; `vitAdamTrainStepText` takes `funcName` EXPLICITLY, so here the risk is route
    -- (c) — the artifact PATH and the `#eval`'s `funcName` disagreeing. The `#guard`s under the
    -- bf16 `#eval` pin the two spellings against each other, which is the check that fits this
    -- route.
    (bf16 : Bool := false)
    -- `bf16Conv`, defaulted `false`. It adds NO variant marker: it is not a recipe choice, it
    -- is a measured statement that this net's two convolutions have no usable bf16 kernel, and a
    -- marker would invite someone to flip it. `vitBackAllB` carries the measurement.
    (bf16Conv : Bool := false) (bf16ConvW : Bool := false)
    -- LayerNorm ε, TRAILING and defaulted (`vBlockFwdB`'s note). Its name marker is
    -- `bnEpsMarker eps` (`eps0000001` at 1e-6), spelled into `funcName` by the caller — the
    -- `#guard`s under each `#eval` pin the two.
    (eps : String := vEPS)
    -- Gradient accumulation over `acc` micro-batches (`vitAdamTrainStepText`'s `acc`), TRAILING
    -- and defaulted to 1. The traversal does not see it: the accumulator is parameter-space, one
    -- `momVNextF` per gradient in the AdamW tail, so the batched backward is the same at any `k`.
    (acc : Nat := 1)
    -- The max-shifted attention softmax (`vBlockFwdB`'s note), TRAILING and defaulted. Its name
    -- marker is `smx`, after the ε marker and before `erf`, spelled into `funcName` by the
    -- caller and pinned by the `#guard`s under its `#eval`.
    (smShift : Bool := false)
    -- The f32 query/key path (`vBlockFwdB`'s note), TRAILING and defaulted. Its name marker is
    -- `qkf32`, after `smx` and before `erf`, spelled into `funcName` by the caller.
    (qkF32 : Bool := false) : String :=
  let alphaStr := fmt6 alpha
  let negAlphaKStr := "-" ++ alphaOverK nClasses alpha
  -- `sd` IS SPELLED ONCE AND REACHES BOTH HALVES FROM HERE — the traversal (which places the 24
  -- sites) and the wrapper (which declares the 24 inputs, the 24 pass-through outputs and the
  -- signature). Letting a caller set them independently is a recurring shape of defect; here there
  -- is nothing to keep in step.
  vitAdamTrainStepText gf funcName bStr replicas vbB nClasses alpha ema wdExclude wdStr clip clipStr
    -- AND HERE. `bf16` reaching this traversal is what makes the graph bf16; nothing else in
    -- this function's body needs it, because the AdamW tail is parameter-space and stays f32.
    (traversal := some (vitBackAllB gf vbB nClasses (some (alphaStr, negAlphaKStr, bStr)) sd V bf16 bf16Conv bf16ConvW eps smShift qkF32))
    (V := V)
    (sd := sd)
    (acc := acc)

end Proofs.StableHLO

-- ════════════════════════════════════════════════════════════════
-- § THE STOCHASTIC-DEPTH ARTIFACTS
-- ════════════════════════════════════════════════════════════════
--
-- 24 sites, TWO per block, at 12 keeps: the reference splits one sub-key per residual branch
-- (`ka, km = split(drop_key)`) and gives both the same `keep_prob`. One mask per BLOCK instead
-- would halve the noise and pass every structural check.

#eval IO.FS.writeFile "verified_mlir/vit_adamdrop_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vit_adamdrop_train_step" "32.0" 1 10 0.1
    (ema := false) (wdExclude := false) (wdStr := "0.0001") (clip := false) (clipStr := "1.0")
    (sd := true))

-- Its prefix partner. The SD variant gets its OWN forward rather than reusing `vit_fwd`: letting
-- the SD trainer eval through the drop-free forward is what the reference literally does, but it
-- would leave the SD train step with no `forward ⊂ train-step` partner at all — i.e. SPEND one of
-- the two load-bearing structural gates in the repo rather than pay 24 dead multiplies at eval.
#eval IO.FS.writeFile "verified_mlir/vit_drop_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .tanh "vit_drop_fwd" 10 (sd := true))

-- BOTH SCALES and the DP peer: a feature is not done when its Imagenette artifact renders, and an
-- ImageNet run loads the DP render. `wx` ++ `clip` ++ `drop` at wd 0.05 is
-- `vitTinyImagenetConfig`'s optimizer-and-regulariser set entire.
#eval IO.FS.writeFile "verified_mlir/vitin_adamwxclipdrop_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitin_adamwxclipdrop_train_step" "32.0" 1 1000 0.1
    (ema := false) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true))

-- ════════════════════════════════════════════════════════════════════════════════════════
-- § THE bf16 ARM
-- ════════════════════════════════════════════════════════════════════════════════════════
--
-- **THE ISOLATED-MATMUL MEASUREMENT PREDICTS ALMOST NOTHING.** ViT-Tiny's own matmuls, timed at
-- B = 32 in f32, in bf16 in THIS emit shape, and in bf16 with activations staying bf16 BETWEEN
-- ops (`planning/archive/bf16_dtype_ir.md`, which also records that the committed artifact did
-- better than the isolated stack): this emit shape barely beats f32, and only the
-- bf16-between-ops arm pays. ViT's matmuls are skinny (contracting dim 192, or 768 at the MLP)
-- and bandwidth-bound on the activations, so the f32→bf16→f32 round trip at every op costs about
-- what the tensor cores save. That is NOT true of the convnets — ConvNeXt keeps most of its
-- saving through the same boundary, because a convolution reuses each loaded input across many
-- output positions.
--
-- **SINGLE-DEVICE, deliberately**: a 1-GPU pair is what isolates the RENDERER, and a 4-replica
-- number is a system result carrying the shim feed, the f32 all-reduce and the parameter round
-- trip.
--
-- **THE ENTRY NAME.** ViT takes `funcName` explicitly rather than deriving it from
-- `vitAdamVariant`, so the defect route here is (c) — the artifact PATH and this string
-- disagreeing — not (a)/(b), which are ConvNeXt's and EfficientNet's. The `#guard`s below pin the
-- two spellings against each other and against the driver's three substring predicates.
#eval IO.FS.writeFile "verified_mlir/vitin_adamwxclipdropbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitin_adamwxclipdropbf16_train_step" "32.0" 1 1000 0.1
    (ema := false) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true) (bf16 := true))

-- **HOW THE `bf16Conv`/`bf16ConvW` DEFAULTS WERE ESTABLISHED, so the claim can be re-run rather
-- than believed.** Three probe renders, identical to the `#eval` above except for the two flags,
-- written outside `verified_mlir/` and timed with `scripts/probes/bf16_device_step.py` against the f32
-- peer (bare device, B = 32, median of 25). They are NOT committed: a probe under `verified_mlir/`
-- is what the driver loads, and one living there is the silent-hyperparameter hazard this file
-- warns about above.
-- The four-arm timing table is in planning/archive/bf16_renderer.md §19.
--
-- **One op, one site, and it costs more than every dot in the net gains.** The stem forward is
-- within noise either way; the bf16 weight gradient alone makes the step slower than f32.

-- ── The entry-name guards, route (c). ────────────────────────────────────────────────────────
-- The bf16 slug is the f32 one with `bf16` APPENDED, so every committed spelling is untouched.
#guard "vitin_adamwxclipdropbf16_train_step" ==
  "vitin_" ++ Proofs.StableHLO.vitAdamVariant 32 1 false true true true ++ "bf16" ++ "_train_step"
-- And the DRIVER's three substring predicates, which size the checkpoint blob off this string.
-- `cdOn` is a test for `"do"`, not for `"cd"` — a false positive silently adds a blob region.
#guard !(Proofs.StableHLO.vitAdamVariant 32 1 false true true true ++ "bf16").startsWith "ema"
#guard !(Proofs.StableHLO.vitAdamVariant 32 1 false true true true ++ "bf16").contains "do"
#guard !(Proofs.StableHLO.vitAdamVariant 32 1 false true true true ++ "bf16").contains "acc"
-- `drop` must survive the append: the driver reads it to declare the 24 mask inputs, and the
-- bf16 arm has the same 24 sites as its f32 peer.
#guard ((Proofs.StableHLO.vitAdamVariant 32 1 false true true true ++ "bf16").splitOn "drop").length == 2
-- **THE SHIPPING DATA-PARALLEL RENDER — the artifact an ImageNet run actually loads.**
-- `vitin_adamdp128x4wxclip` (201 all_reduce) declares **zero** `%dp<n>` mask inputs, and
-- `vitin_adamwxclipdrop` (24 inputs, 0 all_reduce) is batch 32 and single-device, while
-- `vitTinyImagenetConfig` sets `dropPath 0.1`. This render carries both.
--
-- List what the artifact bakes rather than reading a recipe matrix: a matrix records a capability;
-- only the artifact records the state.
--
-- **Batch 128, and that is why `vbB` is a parameter.** 128 × 4 replicas = global
-- 512 = `vitTinyImagenetConfig.batchSize`, matching `vitin_adamdp128x4wxclip`'s geometry so the two
-- are comparable. At batch 32 the step count would be 4× the reference's, which is the axis
-- accuracy actually tracks — a render nobody should pair-run.
#eval IO.FS.writeFile "verified_mlir/vitin_adamdp128x4wxclipdrop_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitin_adamdp128x4wxclipdrop_train_step" "128.0" 4 1000
    0.1 (ema := false) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true) (vbB := 128))

-- **The 4-replica bf16 peer of the shipping DP render**, at the same 128×4 = global 512 geometry.
-- A 4-replica ms/step is a SYSTEM result — shim feed and f32 all-reduce included. ViT's
-- RENDERER number is the single-device bare-device one (planning/archive/bf16_renderer.md §20),
-- and that is what the emit is worth. This artifact exists so the net can be scheduled and costed at the geometry an ImageNet
-- run actually uses, not to restate the speedup.
-- `bf16Conv`/`bf16ConvW` stay at their measured defaults (both false) — the stem weight
-- gradient is several times slower than its f32 peer and the replica axis does not change that.
#eval IO.FS.writeFile "verified_mlir/vitin_adamdp128x4wxclipdropbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitin_adamdp128x4wxclipdropbf16_train_step" "128.0" 4
    1000 0.1 (ema := false) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true) (vbB := 128) (bf16 := true))
#guard "vitin_adamdp128x4wxclipdropbf16_train_step" ==
  "vitin_" ++ Proofs.StableHLO.vitAdamVariant 128 4 false true true true ++ "bf16" ++ "_train_step"

-- ── THE FULL-RECIPE PAIR RENDER: EMA **AND** wx + clip + drop, bf16 ──────────────────────────
-- **THE COMBINATION `vitin_emadp128x4` LACKS.** That EMA render is at this exact 128×4 geometry
-- but with ONLY `(ema := true)`, so `wdExclude`, `clip` and `sd` all fall to their `false`
-- defaults. Picking that artifact to get EMA therefore silently gives up **gradient clipping**,
-- which blueprint §9.6 measures as load-bearing for this net: without it ViT-Ti collapses to
-- chance the moment warmup ramps past ~1.6e-4 and never recovers.
--
-- It is one call, not new machinery: `vitAdamTrainStepBText` already takes all four flags,
-- and `vitAdamVariant` already composes the name from all four (`ema` REPLACES the `adam` prefix,
-- then `wx` ++ `clip` ++ `drop` append). The driver predicate already routes it —
-- `VerifiedVariant.emaOn` is `startsWith "ema"`, and `emadp128x4wxclipdrop` does.
--
-- **EMA + dropPath together.** EMA adds a FOURTH blob region and takes the scalar tail 3 → 5;
-- dropPath adds 24 mask operands (12 blocks × 2 branches).
-- Each is exercised alone. `tests/TestVitEmaDropRender.lean` is where that composition gets gated —
-- a wrongly-packed region TRAINS and REPORTS A LOSS.
--
-- bf16 because the reference run this pairs against is bf16 (§9.6): an f32 verified run
-- would differ from it in PRECISION as well as in lowerer, and the comparison is about the lowerer.
-- Same argument as the R50-2018 pair.
#eval IO.FS.writeFile "verified_mlir/vitin_emadp128x4wxclipdropbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitin_emadp128x4wxclipdropbf16_train_step" "128.0" 4
    1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true) (vbB := 128) (bf16 := true))
#guard "vitin_emadp128x4wxclipdropbf16_train_step" ==
  "vitin_" ++ Proofs.StableHLO.vitAdamVariant 128 4 true true true true ++ "bf16" ++ "_train_step"
#guard !(Proofs.StableHLO.vitAdamVariant 128 4 false true true true ++ "bf16").contains "do"
#guard ((Proofs.StableHLO.vitAdamVariant 128 4 false true true true ++ "bf16").splitOn "drop").length == 2

-- ── THE SAME PAIR RENDER AT DeiT's LayerNorm ε (1e-6) ────────────────────────────────────────
-- DeiT builds its blocks with `partial(nn.LayerNorm, eps=1e-6)`; every render above, and the JAX
-- reference until 2026-10-01, ran PyTorch's default 1e-5. This is the artifact above with one
-- string changed at all 25 LN sites (forward and backward from one `eps`), and its JAX partner is
-- `vitTinyImagenetConfig.lnEps := 1e-6`. ε reaches no operand, no all-reduce and no mask, so
-- the signature, the 831-operand layout and the driver's blob are the 72.35 run's.
-- `eps0000001` sits before `bf16`, `wx`/`ls`-style (`bnEpsMarker`).
#eval IO.FS.writeFile "verified_mlir/vitin_emadp128x4wxclipdropeps0000001bf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitin_emadp128x4wxclipdropeps0000001bf16_train_step"
    "128.0" 4 1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := true)
    (clipStr := "1.0") (sd := true) (vbB := 128) (bf16 := true) (eps := "1.0e-6"))
#guard "vitin_emadp128x4wxclipdropeps0000001bf16_train_step" ==
  "vitin_" ++ Proofs.StableHLO.vitAdamVariant 128 4 true true true true ++
    Proofs.StableHLO.bnEpsMarker "1.0e-6" ++ "bf16" ++ "_train_step"
-- The driver's predicates on the longer name: still EMA, still 24 drop masks, no `do`/`acc`.
#guard "emadp128x4wxclipdropeps0000001bf16".startsWith "ema"
#guard !"emadp128x4wxclipdropeps0000001bf16".contains "do"
#guard !"emadp128x4wxclipdropeps0000001bf16".contains "acc"
#guard ("emadp128x4wxclipdropeps0000001bf16".splitOn "drop").length == 2
-- **ITS OWN EVAL FORWARD, and it is not optional.** ViT has no BN, so `evalTag` never fires and
-- the trainer falls back to `vitin_fwd.mlir` (1e-5) when this file is absent: a run that TRAINS
-- at 1e-6 and SCORES at 1e-5. `checkLnEpsWorld` (Verified/Train.lean) refuses that pairing; this
-- is the file it wants. Entry = file name (the path == entry audit); the driver calls the entry
-- its chosen forward declares. Batch 256 and f32, `vitin_fwd.mlir`'s geometry.
#eval IO.FS.writeFile "verified_mlir/vitin_emadp128x4wxclipdropeps0000001bf16_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .tanh "vitin_emadp128x4wxclipdropeps0000001bf16_fwd" 1000 (vbB := 256)
    (eps := "1.0e-6"))

-- The **2-GPU** peer: 256 per replica × 2 = the same global 512 the 128×4 render above trains at,
-- so the recipe, the steps/epoch and the LR are unchanged and the two wall-clocks are comparable.
-- ViT is the one net whose slug spells the replica count (`128x4` → `256x2`), so BOTH numbers
-- move here and the name is passed explicitly rather than derived — which also means the entry
-- name, the artifact path and `LEAN_MLIR_VARIANT` are three copies of one string. `vbB` is the
-- fourth and is easiest to miss: it must track the per-replica batch or the render disagrees with
-- its own geometry.
#eval IO.FS.writeFile "verified_mlir/vitin_adamdp256x2wxclipdrop_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitin_adamdp256x2wxclipdrop_train_step" "256.0" 2 1000
    0.1 (ema := false) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true) (vbB := 256))

-- **256 per replica does not RUN on gfx1100**: MIOpen refuses the patch-embed convolution at
-- that batch — `Failed to enqueue convolution on stream: miopenStatusUnknownError`, a returned
-- status rather than a crash, on the first step. 128 per replica is the same net at half the
-- per-card batch (global 256 instead of 512), which is what this render is for: it keeps ViT
-- runnable on two cards while the 256 variant stays as the recipe-matched artifact for boxes whose
-- MIOpen accepts it. The two differ ONLY in `B` (and `vbB`, which must track it).
#eval IO.FS.writeFile "verified_mlir/vitin_adamdp128x2wxclipdrop_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitin_adamdp128x2wxclipdrop_train_step" "128.0" 2 1000
    0.1 (ema := false) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true) (vbB := 128))

#eval IO.FS.writeFile "verified_mlir/vitin_drop_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .tanh "vitin_drop_fwd" 1000 (sd := true))

-- ════════════════════════════════════════════════════════════════════════════════════════
-- § ViT-**Small** on ImageNet-1k — the same renderer at `vitSDims`
-- ════════════════════════════════════════════════════════════════════════════════════════
--
-- **These artifacts need nothing above this line but the `V` parameter.** S is
-- Tiny widened: `D = 384 = 6 × 64` instead of `192 = 3 × 64`, MLP 1536 instead of 768. Same depth
-- (12), same patch grid (196 + CLS), same block chain, same backward. That is why the proof side
-- needs nothing: `vitForwardKVHasVJP` is already `∀ heads d_head mlpDim k` and it is a GLOBAL
-- `HasVJP`, since GELU/softmax/LayerNorm carry no kink.
--
-- Only the DP train step and the forward are rendered, and that is the complete set for this
-- net: ViT has no BatchNorm, so there is no running-stat eval forward to pair with them. The
-- 10-class `vit_*` artifacts stay ViT-Tiny — they come from the per-example renderer, which is
-- still pinned at Tiny by ~154 dim literals (`ViTRender.lean`). Widening THAT is a separate job.
#eval IO.FS.writeFile "verified_mlir/vitsin_adamdp128x4wxclipdrop_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitsin_adamdp128x4wxclipdrop_train_step" "128.0" 4 1000
    0.1 (ema := false) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true) (vbB := 128) (V := Proofs.StableHLO.vitSDims))

-- **S's bf16 peer.** One `(bf16 := true)`, no new operator: S is Tiny WIDENED, so every bf16 op it
-- needs is one Tiny already instantiates, at a wider shape.
-- `bf16Conv`/`bf16ConvW` STAY FALSE, as in Tiny's bf16 render, and for a reason:
-- this net's stem weight gradient is several times slower in bf16 than f32 — a 209×209 window
-- with no bf16 cuDNN kernel — and the width axis does not touch the stem. So the one op where
-- bf16 is a LOSS on this architecture stays out of the emit at every size, which is why a green
-- gate here is allowed to mean what it usually means.
#eval IO.FS.writeFile "verified_mlir/vitsin_adamdp128x4wxclipdropbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitsin_adamdp128x4wxclipdropbf16_train_step" "128.0" 4
    1000 0.1 (ema := false) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true) (vbB := 128) (V := Proofs.StableHLO.vitSDims) (bf16 := true))
#guard "vitsin_adamdp128x4wxclipdropbf16_train_step" ==
  "vitsin_" ++ Proofs.StableHLO.vitAdamVariant 128 4 false true true true ++ "bf16" ++ "_train_step"

-- S's pair render: Tiny's `vitin_emadp128x4wxclipdropbf16` at `vitSDims`. EMA **and** wx + clip +
-- drop, since the S reference (`vits-accum-jax-4gpu`) trains with EMA and the non-EMA
-- `adamdp` renders above would give it up. `vit-ema-drop-render vitsin` gates the layout.
#eval IO.FS.writeFile "verified_mlir/vitsin_emadp128x4wxclipdropbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitsin_emadp128x4wxclipdropbf16_train_step" "128.0" 4
    1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true) (vbB := 128) (V := Proofs.StableHLO.vitSDims) (bf16 := true))
#guard "vitsin_emadp128x4wxclipdropbf16_train_step" ==
  "vitsin_" ++ Proofs.StableHLO.vitAdamVariant 128 4 true true true true ++ "bf16" ++ "_train_step"

-- S's pair render at DeiT's LayerNorm ε 1e-6: Tiny's `eps0000001` pair (above) at `vitSDims`, one
-- string at all 25 LN sites. Its JAX partner is `vitSImagenetConfig.lnEps := 1e-6`. The layout is
-- the 1e-5 render's; its own eval forward follows, for the reason Tiny's note gives
-- (`checkLnEpsWorld`).
#eval IO.FS.writeFile "verified_mlir/vitsin_emadp128x4wxclipdropeps0000001bf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitsin_emadp128x4wxclipdropeps0000001bf16_train_step"
    "128.0" 4 1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := true)
    (clipStr := "1.0") (sd := true) (vbB := 128) (V := Proofs.StableHLO.vitSDims) (bf16 := true)
    (eps := "1.0e-6"))
#guard "vitsin_emadp128x4wxclipdropeps0000001bf16_train_step" ==
  "vitsin_" ++ Proofs.StableHLO.vitAdamVariant 128 4 true true true true ++
    Proofs.StableHLO.bnEpsMarker "1.0e-6" ++ "bf16" ++ "_train_step"
#eval IO.FS.writeFile "verified_mlir/vitsin_emadp128x4wxclipdropeps0000001bf16_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .tanh "vitsin_emadp128x4wxclipdropeps0000001bf16_fwd" 1000
    (V := Proofs.StableHLO.vitSDims) (eps := "1.0e-6"))

#eval IO.FS.writeFile "verified_mlir/vitsin_drop_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .tanh "vitsin_drop_fwd" 1000 (sd := true) (V := Proofs.StableHLO.vitSDims))

-- The driver loads `<slug>_fwd.mlir` by NAME for its eval pass, so the `*_drop_fwd` above does
-- not satisfy it — `vitsin_drop_fwd` declares the 24 `%dp<n>` mask inputs an eval forward has no
-- values for. ViT-Tiny has both and so must S. Without it the trainer fails with
-- `cannot open verified_mlir/vitsin_fwd.mlir`; no build-time check covers an artifact NAME.
#eval IO.FS.writeFile "verified_mlir/vitsin_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .tanh "vitsin_fwd" 1000 (V := Proofs.StableHLO.vitSDims))

-- **NO `32×4` ViT-B PAIR**: it has no axis to win on. The 128×4 pair below fits and runs once
-- the CUDA plugin's `memory_fraction` is 0.97 rather than its 0.75 default. Against it, `32×4` is
-- global 128 where DeiT's recipe is **512**, it applies the reference's batch-512 LR to a batch
-- four times too small, and it is **slower** per epoch, in both precisions, because a quarter of
-- the per-device batch pays the
-- per-invoke overhead four times as often. The measurements are kept in
-- `runs/2026-08-27-vitb-global512/`.

-- ════════════════════════════════════════════════════════════════════════════════════════
-- § ViT-Base at **128 per device** — the probe that asks whether an accumulation loop
--     is needed at all
-- ════════════════════════════════════════════════════════════════════════════════════════
--
-- **The memory budget is the plugin's, not the card's.** ViT-B OOMs at 4×128 against the arena
-- the CUDA plugin's BFC `memory_fraction = 0.75` DEFAULT reserves, not against the card.
-- `ffi/pjrt_ffi.c` passes the option and `LEAN_MLIR_MEM_FRACTION=0.97` raises the arena (XLA's
-- own log line, quoted in the run README below).
--
-- **Why this matters beyond a batch size.** DeiT's recipe is global **512**. At 32×4 this net
-- renders at global 128, which is a RECIPE deviation rather than a hardware footnote — a ViT-B
-- number produced at global 128 is not comparable to DeiT-B's published result even in principle. 128×4 is
-- 512 in one shot, and one shot is what removes the need for `ViTRenderB` to grow an accumulation
-- loop it does not have.
--
-- **IT FITS, AND IT EXECUTES** (`runs/2026-08-27-vitb-global512/`). Not a compile
-- figure: four 4060 Ti, ten steps each, `scripts/probes/bf16_device_step.py --replicas 4`.
--
-- That README has each render's peak, budget share and device ms/step: at 0.97 both
-- `adamdp128x4wxclipdrop` and its `…dropbf16` twin fit and run; at the default the fp32
-- one dies `RESOURCE_EXHAUSTED` and the bf16 one runs.
--
-- **The control is the finding.** The fp32 artifact above is ONE ENVIRONMENT VARIABLE from
-- failing: unset, the same bytes on the same four cards die *"Out of memory while trying to
-- allocate …"* (the run README has the line). So an accumulation loop is not a ViT-B fact; the limit is an unset
-- `memory_fraction`.
--
-- **And the un-rematerialised graph really is larger than the card** — XLA says so in its own
-- words when compiled against the default budget (*"Can't reduce memory use below … by
-- rematerialization"*, quoted in the run README). The measured peak is what rematerialisation
-- buys, which is why a peak must be quoted with the budget it was taken against: this pair reads
-- lower at the default than at 0.97, because XLA rematerialises less when it has room (R50 shows
-- the same).
--
-- **The all-reduce costs nothing measurable in the peak**, which is what the 1-replica peers
-- below were rendered to establish — priced by DIFFERENCE rather than assumed absent. A graph
-- with no collective in it at all reads the same peaks.
--
-- **The 128×4 shape is not new to this renderer**, which is why this is four `#eval`s and not a
-- feature: `vitsin_adamdp128x4wxclipdrop` and `vitin_adamdp128x4wxclipdrop` both ship.
#eval IO.FS.writeFile "verified_mlir/vitbin_adamdp128x4wxclipdrop_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitbin_adamdp128x4wxclipdrop_train_step" "128.0" 4
    1000 0.1 (ema := false) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true) (vbB := 128) (V := Proofs.StableHLO.vitBDims))
#guard "vitbin_adamdp128x4wxclipdrop_train_step" ==
  "vitbin_" ++ Proofs.StableHLO.vitAdamVariant 128 4 false true true true ++ "_train_step"

#eval IO.FS.writeFile "verified_mlir/vitbin_adamdp128x4wxclipdropbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitbin_adamdp128x4wxclipdropbf16_train_step" "128.0" 4
    1000 0.1 (ema := false) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true) (vbB := 128) (V := Proofs.StableHLO.vitBDims) (bf16 := true))
#guard "vitbin_adamdp128x4wxclipdropbf16_train_step" ==
  "vitbin_" ++ Proofs.StableHLO.vitAdamVariant 128 4 false true true true ++ "bf16" ++ "_train_step"

-- B's pair render, the same one call at `vitBDims`. The EMA shadow is a fourth parameter-sized
-- region (86.6 M floats per replica) on top of the bf16 twin's peak at 0.97
-- (`runs/2026-08-27-vitb-global512/`), so it runs under `LEAN_MLIR_MEM_FRACTION=0.97`; probe the peak before a launch.
#eval IO.FS.writeFile "verified_mlir/vitbin_emadp128x4wxclipdropbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitbin_emadp128x4wxclipdropbf16_train_step" "128.0" 4
    1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true) (vbB := 128) (V := Proofs.StableHLO.vitBDims) (bf16 := true))
#guard "vitbin_emadp128x4wxclipdropbf16_train_step" ==
  "vitbin_" ++ Proofs.StableHLO.vitAdamVariant 128 4 true true true true ++ "bf16" ++ "_train_step"

-- B's pair render at DeiT's LayerNorm ε 1e-6 (S's note above), with its own eval forward. The
-- peak is the 1e-5 render's: ε reaches no operand.
#eval IO.FS.writeFile "verified_mlir/vitbin_emadp128x4wxclipdropeps0000001bf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitbin_emadp128x4wxclipdropeps0000001bf16_train_step"
    "128.0" 4 1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := true)
    (clipStr := "1.0") (sd := true) (vbB := 128) (V := Proofs.StableHLO.vitBDims) (bf16 := true)
    (eps := "1.0e-6"))
#guard "vitbin_emadp128x4wxclipdropeps0000001bf16_train_step" ==
  "vitbin_" ++ Proofs.StableHLO.vitAdamVariant 128 4 true true true true ++
    Proofs.StableHLO.bnEpsMarker "1.0e-6" ++ "bf16" ++ "_train_step"
#eval IO.FS.writeFile "verified_mlir/vitbin_emadp128x4wxclipdropeps0000001bf16_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .tanh "vitbin_emadp128x4wxclipdropeps0000001bf16_fwd" 1000
    (V := Proofs.StableHLO.vitBDims) (eps := "1.0e-6"))

-- **The 1-replica peers are a CONTROL, not a second recipe.** "The all-reduce buffer is not in a
-- single-device peak" cannot be checked without a graph that has no all-reduce in it. These two are
-- that graph — same net, same batch, same flags, `replicas := 1` — so the collective's cost is the
-- DIFFERENCE between two measurements rather than a correction someone estimates.
-- They render at global 128, so they are not a DeiT recipe and must not be quoted as one.
#eval IO.FS.writeFile "verified_mlir/vitbin_adam128wxclipdrop_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitbin_adam128wxclipdrop_train_step" "128.0" 1
    1000 0.1 (ema := false) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true) (vbB := 128) (V := Proofs.StableHLO.vitBDims))
#guard "vitbin_adam128wxclipdrop_train_step" ==
  "vitbin_" ++ Proofs.StableHLO.vitAdamVariant 128 1 false true true true ++ "_train_step"

#eval IO.FS.writeFile "verified_mlir/vitbin_adam128wxclipdropbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitbin_adam128wxclipdropbf16_train_step" "128.0" 1
    1000 0.1 (ema := false) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true) (vbB := 128) (V := Proofs.StableHLO.vitBDims) (bf16 := true))
#guard "vitbin_adam128wxclipdropbf16_train_step" ==
  "vitbin_" ++ Proofs.StableHLO.vitAdamVariant 128 1 false true true true ++ "bf16" ++ "_train_step"


#eval IO.FS.writeFile "verified_mlir/vitbin_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .tanh "vitbin_fwd" 1000 (V := Proofs.StableHLO.vitBDims))

-- The 2-replica peer, and the replica count is not a choice: `drop-shard-check`'s known answer is
-- exact only at TWO (f32 addition is commutative; above two the collective is a tree and
-- associativity does not hold).
#eval IO.FS.writeFile "verified_mlir/vit_adamdpdrop_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vit_adamdpdrop_train_step" "32.0" 2 10 0.1
    (ema := false) (wdExclude := false) (wdStr := "0.0001") (clip := false) (clipStr := "1.0")
    (sd := true))

-- ViT takes `funcName` EXPLICITLY where ConvNeXt derives it from the variant, so the entry name
-- and the artifact path are two writers for one fact here. These pin them against each other.
#guard Proofs.StableHLO.vitAdamVariant 32 1 false false false true == "adamdrop"
#guard Proofs.StableHLO.vitAdamVariant 32 2 false false false true == "adamdpdrop"
#guard Proofs.StableHLO.vitAdamVariant 32 1 false true true true == "adamwxclipdrop"
-- The marker must not LEAD: the driver keys its 4-region blob off `startsWith "ema"`.
#guard (Proofs.StableHLO.vitAdamVariant 32 1 true false false true).startsWith "ema"

-- ════════════════════════════════════════════════════════════════
-- § EVERY DROP-FREE ViT ARTIFACT
-- ════════════════════════════════════════════════════════════════
--
-- These nineteen writers call the batched wrapper, so every ViT artifact but one comes from
-- `vitBackAllB`. All nineteen render BYTE-IDENTICALLY to the PER-EXAMPLE traversal
-- (`vitAdamTrainStepText` / `vitFwdRenderV`), which is what `TestBatchedEmitTie.lean`'s
-- per-form ties predict.
--
-- The bytes agree and the DENOTATION differs, on exactly one parameter. The CLS token is
-- one shared `[192]` vector, so its gradient is the sum of every example's CLS-row cotangent —
-- `denseBiasGradB (N := vbB)` here against `(N := 1)` there, where `pretty B` did the batch lift
-- outside the AST. `Proofs.ViTFoldGB.clsGrad_denB` is the statement at the batched index, and
-- `ViTFoldG.clsGrad_den` is the same theorem at `N = 1`. See the note on that emission above.
--
-- `vit_train_step.mlir` is written by `ViTRender.lean`: `vitBackAllB` has no fused-SGD arm, and
-- `ViTStepTie.lean`'s 200-parameter tie is stated at those bytes.

-- The Imagenette forward, off the BATCHED chain — byte-identical to what `vitFwdRenderV` writes,
-- which `vit-fwd-b-tie` asserts.
#eval IO.FS.writeFile "verified_mlir/vit_fwd.mlir" (Proofs.StableHLO.vitFwdRenderB .tanh "vit_fwd")

-- The **AdamW** train step, `pretty(provenGraph)` — the artifact `vit-verified-adam` trains on, and
-- this `#eval` is its ONLY writer.
--
-- `lake build vit-adam-tie` ties it to the hand-written render (one AdamW step,
-- all 16,579,041 returned floats): gradient norm-rel 1e-6, **%loss bit-exact**, 0/200 parameters
-- disagreeing, against a bit-exact A-vs-A determinism floor. `%loss` carries real weight here — ViT
-- has no BN, so it is the only output that reads the forward directly. To re-run the tie, recover
-- the hand-written render:
--   git show 2957188:verified_mlir/vit_adam_train_step.mlir > /tmp/retired.mlir
--   .lake/build/bin/vit-adam-tie /tmp/retired.mlir verified_mlir/vit_adam_train_step.mlir
-- α = 0.1 and K = nClasses are the knobs; −α/K is DERIVED, batch 32 —
-- `vitTinyConfig`'s label smoothing + mean.
#eval IO.FS.writeFile "verified_mlir/vit_adam_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vit_adam_train_step" "32.0")

-- The DATA-PARALLEL render, the ViT peer of `resnet34_adamdp_train_step`: the same
-- graph plus one `all_reduce(add)/N` per parameter gradient before its AdamW triple. Selected at
-- run time by `LEAN_MLIR_VARIANT=adamdp`, and `2` must match `PJRT_REPLICAS` because the graph
-- bakes `replica_groups`. Rendering to its OWN path keeps a DP render from clobbering the
-- single-device artifact the trainer runs.
--
-- The `replicas = 1` re-render is byte-identical (so the insertion is provably inert), and the
-- 2-GPU numeric gate `vit-dp-check` reproduces the single-device step BIT-EXACTLY on all
-- 16,579,041 returned floats on a duplicated batch, against a sum-not-mean control that fires at
-- 0.996.
#eval IO.FS.writeFile "verified_mlir/vit_adamdp_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vit_adamdp_train_step" "32.0" 2)

-- ── The LARGER-BATCH pair (bs 64 per device) ───────────────────────────────────────────────────
-- The number in a variant name is the PER-DEVICE batch, matching `adam128`/`adamdp128` on
-- EfficientNet and ResNet-34. So `adamdp64` on two replicas is GLOBAL batch 128.
--
-- Two things that must move together, because the batch is baked into the graph rather than
-- being a runtime dimension:
--   * the cotangent divisor `bStr` — the render means over its OWN device's batch, and the
--     `all_reduce(add)/N` then averages across devices, so per-device mean × N-average = global
--     mean. A `bStr` left at "32.0" here would silently double every gradient.
--   * `LEAN_MLIR_BATCH=64` at run time. A mismatch is a shape error at the first invoke, not a
--     silent limp — which is the good failure mode.
--
-- **bs64 REQUIRES `MIOPEN_DEBUG_CONV_GEMM=0`; bs32 does not.** At bs64 the MIOpen im2col fault is
-- RELIABLE rather than an occasional flake as at bs32 — without the variable,
-- `vit_adam64_train_step` dies at execution with `miopenStatusUnknownError`; with it,
-- `vit-dp-check` on the bs64 pair is BIT-EXACT on all 16,579,041 floats against a sum-not-mean
-- control that fires at 1.003.
-- Why the batch matters: XLA requests the patch-embed weight-grad conv (an interior-dilated `pad`
-- fused in as `rhs_dilation = 16`) with a **zero-byte workspace**, which confines MIOpen to
-- no-workspace solvers; it lands on `GemmFwdRest`, whose `MIOpenIm2d2Col.cpp` uses the OpenCL
-- builtins `get_global_id`/`get_global_size` but is JIT-compiled through HIPRTC, where they do not
-- exist. That im2col workspace is LINEAR IN BATCH — MIOpen asks for 6,422,528 bytes at bs32 and
-- exactly 2× that, 12,845,056, at bs64 — so the larger batch pushes solver selection onto the
-- broken kernel deterministically. The variable drops that solver family, at a small throughput cost.
-- Diagnosis + a 20-line JAX reproducer: `historical/upstream-issues/2026-06-jax-rocm-miopen-im2col-hiprtc/`.
-- The eval forwards stay at bs 32 and that is fine: `trainAdamSched` reads the width off the
-- forward artifact (`evalBs`), so eval runs at 32 while training runs at 64.
#eval IO.FS.writeFile "verified_mlir/vit_adam64_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vit_adam64_train_step" "64.0" 1 10 (vbB := 64))
#eval IO.FS.writeFile "verified_mlir/vit_adamdp64_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vit_adamdp64_train_step" "64.0" 2 10 (vbB := 64))

-- ── The FOUR-REPLICA render ────────────────────────────────────────────────────────────────────
-- Same graph as `vit_adamdp_train_step` at the same per-device batch (32); only `replicas` moves,
-- so `replica_groups` becomes `[[0,1,2,3]]` and every collective's divisor becomes 4.0. Global
-- batch 128.
--
-- **The name encodes BATCH×REPLICAS, deliberately breaking the `adamdp64` convention.** Elsewhere
-- the number in a variant name is the per-device batch and the replica count is absent —
-- `r34AdamVariant 64 2` and `r34AdamVariant 64 4` both return `"momdp64"`. That is fine for R34
-- only because nothing renders the 2-replica bs64 peer; here it is not, because
-- `vit_adamdp_train_step.mlir` is a COMMITTED 2-replica artifact at bs32, so reusing `adamdp` would
-- give one path two writers computing different graphs, and the failure mode is a silent clobber
-- rather than an error. `32x4` cannot collide with anything.
--
-- Gated by `vit-dp-check` at `VIT_DP_REPLICAS=4`: on a batch duplicated FOUR ways,
-- `all_reduce(add)/4` is again the identity, so this must reproduce the single-device bs32 step
-- output-for-output. Control: the 200 divisors 4.0 → 1.0.
--
-- The `MIOPEN_DEBUG_CONV_GEMM=0` warnings on the bs64 pair above are **ROCm-only** — MIOpen is
-- AMD's library and there is no analogue on the CUDA path this render was gated on.
#eval IO.FS.writeFile "verified_mlir/vit_adamdp32x4_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vit_adamdp32x4_train_step" "32.0" 4 10 (vbB := 32))

-- ── bs128, single-device and 4-replica ────────────────────────────────────────────────────────
-- Rendered to answer "do these 16 GB cards hold bs128, i.e. global 512 on four?" — they do, with
-- room to spare.
--
-- The single-device `adam128` is NOT optional scaffolding: `vit-dp-check` gates a DP render against
-- the single-device render AT THE SAME PER-DEVICE BATCH, so without this the 4-replica one could
-- not be gated at all. Same pairing as `adam64`/`adamdp64`.
--
-- `bStr` MUST track the per-device batch (the render means over its own device's batch, and the
-- `all_reduce(add)/N` then averages across devices ⇒ global mean). Left at "32.0" here every
-- gradient would be 4× and nothing but a numeric gate would say so.
--
-- **Global 512 is a THROUGHPUT config, not a training one.** Imagenette is 9,469 images, so
-- global 512 is **18 steps/epoch** — 1,480 updates over 80 epochs against the 23,600 the bs32
-- run took. Accuracy falls with step count, faster at the bottom. Use it to measure scaling; do not read an
-- accuracy off it and compare.
#eval IO.FS.writeFile "verified_mlir/vit_adam128_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vit_adam128_train_step" "128.0" 1 10 (vbB := 128))
#eval IO.FS.writeFile "verified_mlir/vit_adamdp128x4_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vit_adamdp128x4_train_step" "128.0" 4 10 (vbB := 128))

-- ── ViT-Tiny on FULL 1000-class ImageNet, slug `vitin` — the scale tier ───────────────────────
-- The ViT peer of `resnet34in_*`. No renderer change: `nClasses`, `bs` and `replicas` are
-- all ordinary parameters, so this is three `#eval`s.
--
-- **THE SLUG IS LOAD-BEARING AND IT IS THE ONE TRAP THAT MATTERS HERE.** Forward artifacts
-- carry no variant in their path (`<slug>_fwd.mlir`), so rendering a 1000-class ViT forward under
-- the `vit` slug would silently OVERWRITE `verified_mlir/vit_fwd.mlir` — the 10-class Imagenette
-- forward that the Imagenette runs, the prefix audit and every `fwd-tie vit` invocation depend on.
-- R34 has the same hazard and it is why `slug` exists there. Distinct paths, distinct entries.
--
-- Batch: **128 per device × 4 replicas = global 512**, which is `jax/MainVitImagenet.lean`'s
-- `vitTinyImagenetConfig.batchSize` — matching the reference's global batch is what keeps the two
-- runs a comparable pair rather than two experiments (R34's `momdp64` is
-- chosen the same way). The single-device `adam128` peer exists so `vit-dp-check` has a
-- same-per-device-batch reference to gate against; it is not scaffolding.
--
-- Label smoothing at K = 1000: `alphaOverK` derives the cotangent constant from `nClasses`, so
-- the emitted `-α/K` must be **-0.000100**, not the K=10 literal `-0.010000`. A hardcoded K=10
-- constant sits on the GRADIENT path, where 1000-class CE at init must be ≈ ln(1000) = 6.9.
-- `TestVitInSmoke` re-checks the emitted constant.
--
-- Not matched to the reference, deliberately: `vitTinyImagenetConfig` also carries
-- mixup + cutmix (soft labels — this render's cotangent is smoothed-CE over a ONE-HOT and cannot
-- express them), stochastic depth, EMA and grad clipping. The pipeline-level augs (RandAugment,
-- random erasing, repeated aug) DO come across for free via the shim.
-- `wdStr := "0.05"` ON BOTH. `vitAdamConsts`' 1e-4 default is `vitTinyConfig`'s IMAGENETTE
-- value. **No config anywhere says "ImageNet ViT at wd 1e-4"**:
-- `vitTinyImagenetConfig.weightDecay := 0.05`, the DeiT value, so the default would train at
-- 1/500th of the reference's decay. It is the `RenderCifar8Sgd02` / EfficientNet-16× shape — a
-- silently wrong hyperparameter that compiles, runs and descends.
--
-- These two remain SHORT of the reference recipe deliberately (no `wx`, no clip, no EMA, no
-- stochastic depth, one-hot targets) and that is what the docstring above says. The decay is the
-- reference's number with the mask and the clip legitimately absent, which is an honest ablation
-- point.
-- The variant that MATCHES the reference is `vitin_adamdp128x4wxclip` below.
#eval IO.FS.writeFile "verified_mlir/vitin_adam128_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitin_adam128_train_step" "128.0" 1 1000
    (wdStr := "0.05") (vbB := 128))
#eval IO.FS.writeFile "verified_mlir/vitin_adamdp128x4_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitin_adamdp128x4_train_step" "128.0" 4 1000
    (wdStr := "0.05") (vbB := 128))
#eval IO.FS.writeFile "verified_mlir/vitin_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .tanh "vitin_fwd" 1000 (vbB := 256))

-- ── `wdExcludeNormBias` — timm/DeiT `no_weight_decay` ────────────────────────────────────────
-- `vitTinyImagenetConfig.wdExcludeNormBias := true`, so the ImageNet pair needs this render, not
-- the plain `adam128` one; `vitTinyConfig` does NOT set it, which is why the Imagenette artifacts
-- keep their bytes and this is a variant rather than a flipped default.
--
-- 126 of the 200 params take `%wdz` (a zero constant) instead of `%wd`: every 1-D param plus the
-- positional embedding. **Same arity, same types, same regions** — the only thing that moves is
-- 126 operand strings, so the driver, the checkpoint layout and every harness are untouched.
--
-- `vit_adamwx` is the Imagenette-shaped peer, and it is NOT scaffolding: `vit-wdx-tie` drives it
-- against `vit_adam` at bs32/K=10, where the two renders differ in EXACTLY the thing being gated
-- and the compile is seconds rather than a minute.
#eval IO.FS.writeFile "verified_mlir/vit_adamwx_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vit_adamwx_train_step" "32.0" 1 10 0.1
    (ema := false) (wdExclude := true) (vbB := 32))
-- wd = **0.05**, not the file's 1e-4 default: `vitTinyImagenetConfig.weightDecay := 0.05` (the
-- DeiT value) where `vitTinyConfig` uses 1e-4. Both halves of the reference's decay recipe — the
-- MAGNITUDE and the MASK — have to be right for this render to be the pair's. See
-- `vitAdamConsts`.
#eval IO.FS.writeFile "verified_mlir/vitin_adam128wx_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitin_adam128wx_train_step" "128.0" 1 1000 0.1
    (ema := false) (wdExclude := true) (wdStr := "0.05") (vbB := 128))

-- ── GLOBAL-NORM GRADIENT CLIPPING ────────────────────────────────────────────────────────────
-- `vitTinyImagenetConfig.gradClipNorm := 1.0` — the DeiT default, and the reference's own comment
-- calls it *"the unlock for the 5e-4 LR"*. `vitTinyConfig` sets NOTHING, so (like `wx` and `ema`)
-- the Imagenette artifacts keep their bytes and this is a variant, not a flipped default.
--
-- The Imagenette `clip` render is therefore a **GATE VEHICLE, NOT A MATCHED PAIR**: no Imagenette
-- reference run uses clipping, so its accuracy is not comparable to anything. It exists because
-- `clip-tie` drives it against `vit_adam` at bs32/K=10, where the two renders differ in EXACTLY the
-- thing being gated and the compile is seconds rather than a minute. Same role `vit_adamwx` plays.
--
-- The committed threshold is the reference's 1.0, and that is the CLIPPING regime: the reference
-- measured the pre-clip global grad norm at init at 14.28 (timm init) / 44.09 (Xavier), i.e. 10x+
-- over the threshold (`jax/MainVitImagenet.lean`), so a real run spends its early steps there.
--
-- THE BELOW-THRESHOLD RENDER IS **NOT COMMITTED**, AND THAT IS DELIBERATE — it is generated by
-- `scripts/probes/perturb_clip.py hi`, the `perturb_wd_mask.py` / `misplace_drop_sites.py` pattern.
-- Two reasons:
--   1. an artifact baking a threshold NO CONFIG SETS is a silent-hyperparameter artifact — the
--      `RenderCifar8Sgd02` / EfficientNet-16× / ViT-500× shape, and there is no
--      reference to say whether it is right;
--   2. **A BOOL-DERIVED VARIANT NAME CANNOT DISTINGUISH TWO RENDERS THAT DIFFER ONLY IN A BAKED
--      CONSTANT.** Rendering a second threshold under `cnxAdamVariant`'s `clip : Bool` produces
--      `convnext_adamcliphi_train_step.mlir` declaring `@convnext_adamclip_train_step` — an entry
--      disagreeing with its own path. ViT's explicit `funcName` hides it; ConvNeXt derives its
--      name and does not.
#eval IO.FS.writeFile "verified_mlir/vit_adamclip_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vit_adamclip_train_step" "32.0" 1 10 0.1
    (ema := false) (wdExclude := false) (wdStr := "0.0001") (clip := true) (clipStr := "1.0")
    (vbB := 32))
-- The ImageNet render — BOTH halves of the reference's recipe, `wx` ++ `clip`, because
-- `vitTinyImagenetConfig` sets `wdExcludeNormBias := true` AND `gradClipNorm := 1.0`. wd = 0.05
-- for the same 500× reason `vitin_adam128wx` carries it.
#eval IO.FS.writeFile "verified_mlir/vitin_adam128wxclip_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitin_adam128wxclip_train_step" "128.0" 1 1000 0.1
    (ema := false) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (vbB := 128))
-- **THE DATA-PARALLEL PEER, AND IT IS THE ONE AN IMAGENET RUN ACTUALLY LOADS.** 128 per device ×
-- 4 = the reference's global 512, with the reference's decay, `wx` and clip. A feature is not done
-- when its single-device artifact renders; LIST what each artifact bakes.
--
-- THE CLIP IS AFTER THE COLLECTIVE, and that is the whole DP question for this feature: the
-- reference clips the already-combined gradient, so clipping per replica would clip 200 PARTIAL
-- gradients — a different function that trains and descends. `vitAdamTrainStepText` hoists both
-- the collective and the clip above the optimizer loop at `clip := true` and passes `preAvg`, so
-- this render emits **200 all_reduces, not 400**, all of them before the norm fold.
#eval IO.FS.writeFile "verified_mlir/vitin_adamdp128x4wxclip_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitin_adamdp128x4wxclip_train_step" "128.0" 4 1000
    0.1 (ema := false) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (vbB := 128))

-- ── THE EMA VARIANT, selected by `LEAN_MLIR_VARIANT=ema` ──────────────────────────────────────
-- ViT is one of the three nets whose reference uses EMA (`vitTinyImagenetConfig.emaDecay :=
-- 0.99996`; ConvNeXt and EfficientNet's `emarms` are the others), and it is the CHEAPEST of the
-- three: LayerNorm means there are no BN running buffers, so there is no `ema_bn` peer to carry —
-- the parameter shadow alone. `hasBn` is false for this net, so the driver's whole `ema_bn` arm is
-- skipped rather than special-cased.
--
-- Same graph plus one `adamMNextF` per parameter on the UPDATED weight — `d·ema + (1−d)·θ'`, which
-- is `Proofs.adamMNext` at `(β₁ := d, m := ema, g := θ')`. **No new op, no new `den`, no new
-- faithfulness theorem, no new VJP.**
--
-- THE BLOB GAINS A FOURTH REGION: `[θ|m|v|ema]`, 807 in / 805 out, and the scalar tail goes
-- 3 → 5 (`%emad`, `%oemad`). That is why it renders to its OWN slug — a 4-region graph fed a
-- 3-region blob is not a subtle numeric wrong answer, it is every parameter misaligned, and
-- `vit_adam_train_step.mlir` (which the 80-epoch Imagenette runs, `vit-adam-tie` and `vit-dp-check` all
-- depend on) must stay exactly what it is. `trainAdamSched`'s checkpoint SIZE GUARD is the other
-- half of that: checkpoints carry no header, so a 3-region file read as 4 resumes silent garbage.
--
-- `%emad`/`%oemad` are ARGS rather than constants because the reference's decay is time-varying,
-- `d = min(decay, (1+t)/(10+t))` — TF's warmup-corrected `ExponentialMovingAverage`. That
-- correction is REQUIRED at our scale, not optional: the reference's own measurement of dropping
-- it shows a shadow still carrying a visible share of the random init at 3.1 τ and scoring no
-- top-1 at all while the live weights trained (`planning/archive/ema.md`), and an 80-epoch
-- Imagenette run is 23,600 steps = 2.4 τ at decay 0.9999 — squarely inside that regime.
--
-- Read this net's smoke as a DELTA, never an absolute. ViT's 80-epoch Imagenette result
-- (`runs/2026-08-31-imagenette-n3/`) is the weakest of the five by a wide margin — the expected outcome for a ViT with no pretraining
-- on 9,469 images, not a defect — so the gate is "the shadow tracks then exceeds the live
-- weights", which is a comparison within one run.
#eval IO.FS.writeFile "verified_mlir/vit_ema_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vit_ema_train_step" "32.0" 1 10 0.1 (ema := true) (vbB := 32))

-- ── The naming contract, pinned ───────────────────────────────────────────────────────────────
-- `vitAdamVariant` is the single description of ViT's variant spelling, and these `#guard`s are
-- what tie it to the literal `funcName`s above — a rename on either side fails at `lake build`
-- rather than at run time as an "entry mismatch". (The artifact paths must stay literals: the
-- writer audit greps for the literal string `IO.FS.writeFile "verified_mlir/`.)
#guard Proofs.StableHLO.vitAdamVariant 32 1 == "adam"
#guard Proofs.StableHLO.vitAdamVariant 32 2 == "adamdp"
#guard Proofs.StableHLO.vitAdamVariant 64 1 == "adam64"
#guard Proofs.StableHLO.vitAdamVariant 64 2 == "adamdp64"
#guard Proofs.StableHLO.vitAdamVariant 128 1 == "adam128"
-- The two that break the "the number is the per-device batch" convention, encoded so the exception
-- cannot be quietly re-broken: a 4-replica render reusing `adamdp` would give one artifact path two
-- writers computing different graphs, and the failure mode is a silent clobber.
#guard Proofs.StableHLO.vitAdamVariant 32 4 == "adamdp32x4"
#guard Proofs.StableHLO.vitAdamVariant 128 4 == "adamdp128x4"
-- The EMA peer. A distinct slug from the AdamW one is the point: the EMA render carries a FOURTH
-- `[θ|m|v|ema]` region, so it and the AdamW render cannot share an artifact path, a checkpoint or a
-- driver invocation. The marker LEADS — `trainAdamSched` keys its 4-region layout off
-- `variant.startsWith "ema"`, and on EfficientNet a *prefix* test on a two-axis name (`emarms`)
-- can misclassify a variant and initialise RMSProp's mean-square to 0.
#guard Proofs.StableHLO.vitAdamVariant 32 1 true == "ema"
-- The `wx` (timm no_weight_decay) spellings. TRAILING, so it composes with every other axis
-- without displacing one — and every combination below is run through the driver's three
-- predicates in `tests/TestVariantPredicates.lean`, because with N markers the collisions are
-- between PAIRS and reading a name at a time cannot find them.
#guard Proofs.StableHLO.vitAdamVariant 32 1 false true == "adamwx"
#guard Proofs.StableHLO.vitAdamVariant 128 1 false true == "adam128wx"
#guard Proofs.StableHLO.vitAdamVariant 128 4 false true == "adamdp128x4wx"
#guard Proofs.StableHLO.vitAdamVariant 32 1 true true == "emawx"
-- the `clip` spellings, and the COMPOSED one is the point: the reference sets `wx` AND `clip`,
-- so `adamwxclip` is what ships and `adamclip` alone is the gate vehicle.
#guard Proofs.StableHLO.vitAdamVariant 32 1 false false true == "adamclip"
#guard Proofs.StableHLO.vitAdamVariant 32 1 false true true == "adamwxclip"
#guard Proofs.StableHLO.vitAdamVariant 128 1 false true true == "adam128wxclip"
#guard Proofs.StableHLO.vitAdamVariant 128 4 false true true == "adamdp128x4wxclip"
#guard Proofs.StableHLO.vitAdamVariant 32 1 true false true == "emaclip"

-- ── THE IMAGENET EMA PEER ─────────────────────────────────────────────────────────────────────
-- `vitTinyImagenetConfig.emaDecay := 0.99996` (the DeiT default), so this is the render an ImageNet
-- ViT pair actually needs — `vit_ema` is Imagenette-scale and, as `MainViTVerifiedAdam` records, a GATE
-- VEHICLE rather than a matched pair (`vitTinyConfig` sets no EMA at all). Batch 128 × 4 replicas
-- = global 512, matching the reference, exactly as the `vitin_adam128` pair does.
#eval IO.FS.writeFile "verified_mlir/vitin_ema128_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitin_ema128_train_step" "128.0" 1 1000 0.1
    (ema := true) (vbB := 128))
#eval IO.FS.writeFile "verified_mlir/vitin_emadp128x4_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitin_emadp128x4_train_step" "128.0" 4 1000 0.1
    (ema := true) (vbB := 128))

-- ════════════════════════════════════════════════════════════════════════════════════════
-- § THE EXACT-GELU RENDERS
-- ════════════════════════════════════════════════════════════════════════════════════════
--
-- Every ImageNet render above, again at `GeluForm.erf`: the GELU is the exact `x · Φ(x)` DeiT
-- trains under (PyTorch's `nn.GELU`; `TrainConfig.geluExact` on the JAX side), emitted through
-- `chlo.erfc` in `jax.nn.gelu(approximate=False)`'s op order. Each writer is its tanh partner's
-- call with `.erf` and the marked name, and nothing else: `scripts/regen_verified_mlir.sh check`
-- compares the two calls and the two artifacts' GELU sites, and fails on an ImageNet render
-- without a partner. The tanh renders stay; they are what the landed runs trained on.
--
-- **The name.** `geluMarker`: `erf` after the ε marker and before `bf16`
-- (`emadp128x4wxclipdropeps0000001erfbf16`). The form changes no arity, type or region, so the
-- driver's layout predicates read these names as they read the tanh ones (the `#guard`s below);
-- `VerifiedVariant.erfOn` reads the marker to pick the forward. A forward with no train-step
-- variant in its name carries the marker in the same slot: `vitin_erf_fwd`, `vitin_droperf_fwd`.
--
-- Imagenette's renders (`vit_*`) have no exact twin: that chapter's reference trains the tanh
-- form.

#eval IO.FS.writeFile "verified_mlir/vitin_adamwxclipdroperf_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitin_adamwxclipdroperf_train_step" "32.0" 1 1000 0.1
    (ema := false) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true))

#eval IO.FS.writeFile "verified_mlir/vitin_adamwxclipdroperfbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitin_adamwxclipdroperfbf16_train_step" "32.0" 1 1000 0.1
    (ema := false) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true) (bf16 := true))

#eval IO.FS.writeFile "verified_mlir/vitin_adamdp128x4wxclipdroperf_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitin_adamdp128x4wxclipdroperf_train_step" "128.0" 4 1000
    0.1 (ema := false) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true) (vbB := 128))

#eval IO.FS.writeFile "verified_mlir/vitin_adamdp128x4wxclipdroperfbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitin_adamdp128x4wxclipdroperfbf16_train_step" "128.0" 4
    1000 0.1 (ema := false) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true) (vbB := 128) (bf16 := true))

#eval IO.FS.writeFile "verified_mlir/vitin_emadp128x4wxclipdroperfbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitin_emadp128x4wxclipdroperfbf16_train_step" "128.0" 4
    1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true) (vbB := 128) (bf16 := true))

#eval IO.FS.writeFile "verified_mlir/vitin_emadp128x4wxclipdropeps0000001erfbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitin_emadp128x4wxclipdropeps0000001erfbf16_train_step"
    "128.0" 4 1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := true)
    (clipStr := "1.0") (sd := true) (vbB := 128) (bf16 := true) (eps := "1.0e-6"))

#eval IO.FS.writeFile "verified_mlir/vitin_emadp128x4wxclipdropeps0000001erfbf16_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .erf "vitin_emadp128x4wxclipdropeps0000001erfbf16_fwd" 1000 (vbB := 256)
    (eps := "1.0e-6"))

-- **DeiT-Ti's own batch, and no clip (2026-10-11; `planning/imagenet_parity.md` §10.4, ch 9's marker).**
-- Four replicas of 256 = DeiT's global 1024 (exact under LayerNorm, no accumulation needed at this
-- size), and no gradient clipping: DeiT's `--clip-grad` defaults to None, and the clip-off probe at
-- this batch and rate (`runs/2026-10-11-vit-clipoff-probe/`) held through warmup to the 1e-3 peak.
-- Everything else is the render above: EMA, wx, drop-path, LN ε 1e-6, the exact GELU, bf16. The
-- structural signature of the clip — 200 `stablehlo.minimum` — is absent here, and the conf's
-- precheck asserts 0. Its own eval forward at B=256, as the eps0000001 render has.
#eval IO.FS.writeFile "verified_mlir/vitin_emadp256x4wxdropeps0000001erfbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitin_emadp256x4wxdropeps0000001erfbf16_train_step"
    "256.0" 4 1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := false)
    (sd := true) (vbB := 256) (bf16 := true) (eps := "1.0e-6"))
#guard "vitin_emadp256x4wxdropeps0000001erfbf16_train_step" ==
  "vitin_" ++ Proofs.StableHLO.vitAdamVariant 256 4 true true false true ++
    Proofs.StableHLO.bnEpsMarker "1.0e-6" ++ "erf" ++ "bf16" ++ "_train_step"
#guard "emadp256x4wxdropeps0000001erfbf16".startsWith "ema"
#guard !"emadp256x4wxdropeps0000001erfbf16".contains "do"
#guard !"emadp256x4wxdropeps0000001erfbf16".contains "acc"
#guard ("emadp256x4wxdropeps0000001erfbf16".splitOn "drop").length == 2

#eval IO.FS.writeFile "verified_mlir/vitin_emadp256x4wxdropeps0000001erfbf16_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .erf "vitin_emadp256x4wxdropeps0000001erfbf16_fwd" 1000 (vbB := 256)
    (eps := "1.0e-6"))

-- Its tanh twin, as every exact-GELU render has one (`regen_verified_mlir.sh`'s GELU-form twin audit
-- holds the pair equal outside the GELU sites); not run.
#eval IO.FS.writeFile "verified_mlir/vitin_emadp256x4wxdropeps0000001bf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitin_emadp256x4wxdropeps0000001bf16_train_step"
    "256.0" 4 1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := false)
    (sd := true) (vbB := 256) (bf16 := true) (eps := "1.0e-6"))
#eval IO.FS.writeFile "verified_mlir/vitin_emadp256x4wxdropeps0000001bf16_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .tanh "vitin_emadp256x4wxdropeps0000001bf16_fwd" 1000 (vbB := 256)
    (eps := "1.0e-6"))

-- **The same render with the attention softmax MAX-SHIFTED (2026-10-14), marker `smx`.** The
-- render above went NaN at epoch 3 of its first run: its 36 attention softmaxes are `exp(s)/Σexp(s)`
-- and one score reached 90.0, past f32's `exp` limit of 88.72 (replayed per shard in
-- `runs/2026-10-14-vit-deit-verified-nan-diag/`; the other three shards peaked at 64–73 on the
-- same head). `smShift` emits `softmaxRowShift` / `softmaxRowBackShiftB`: the row max is subtracted
-- before every `exp`, forward and backward, so no exponent exceeds 0. Same function
-- (`rowSoftmaxShiftFlat_eq`, `den_softmaxRowBackShiftB_eq`), so it is the render above with 72
-- `reduce … maximum`s added and nothing else; the classifier head's softmax is unchanged. `smx`
-- sits after the ε marker and before `erf`. Its eval forward carries the shift too, and the tanh
-- twin follows for the GELU-form audit.
#eval IO.FS.writeFile "verified_mlir/vitin_emadp256x4wxdropeps0000001smxerfbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitin_emadp256x4wxdropeps0000001smxerfbf16_train_step"
    "256.0" 4 1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := false)
    (sd := true) (vbB := 256) (bf16 := true) (eps := "1.0e-6") (smShift := true))
#guard "vitin_emadp256x4wxdropeps0000001smxerfbf16_train_step" ==
  "vitin_" ++ Proofs.StableHLO.vitAdamVariant 256 4 true true false true ++
    Proofs.StableHLO.bnEpsMarker "1.0e-6" ++ "smx" ++ "erf" ++ "bf16" ++ "_train_step"
#guard "emadp256x4wxdropeps0000001smxerfbf16".startsWith "ema"
#guard !"emadp256x4wxdropeps0000001smxerfbf16".contains "do"
#guard !"emadp256x4wxdropeps0000001smxerfbf16".contains "acc"
#guard !"emadp256x4wxdropeps0000001smxerfbf16".contains "rms"
#guard ("emadp256x4wxdropeps0000001smxerfbf16".splitOn "drop").length == 2
#eval IO.FS.writeFile "verified_mlir/vitin_emadp256x4wxdropeps0000001smxerfbf16_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .erf "vitin_emadp256x4wxdropeps0000001smxerfbf16_fwd" 1000 (vbB := 256)
    (eps := "1.0e-6") (smShift := true))
#eval IO.FS.writeFile "verified_mlir/vitin_emadp256x4wxdropeps0000001smxbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitin_emadp256x4wxdropeps0000001smxbf16_train_step"
    "256.0" 4 1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := false)
    (sd := true) (vbB := 256) (bf16 := true) (eps := "1.0e-6") (smShift := true))
#eval IO.FS.writeFile "verified_mlir/vitin_emadp256x4wxdropeps0000001smxbf16_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .tanh "vitin_emadp256x4wxdropeps0000001smxbf16_fwd" 1000 (vbB := 256)
    (eps := "1.0e-6") (smShift := true))

#eval IO.FS.writeFile "verified_mlir/vitin_adamdp256x2wxclipdroperf_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitin_adamdp256x2wxclipdroperf_train_step" "256.0" 2 1000
    0.1 (ema := false) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true) (vbB := 256))

#eval IO.FS.writeFile "verified_mlir/vitin_adamdp128x2wxclipdroperf_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitin_adamdp128x2wxclipdroperf_train_step" "128.0" 2 1000
    0.1 (ema := false) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true) (vbB := 128))

#eval IO.FS.writeFile "verified_mlir/vitin_droperf_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .erf "vitin_droperf_fwd" 1000 (sd := true))

#eval IO.FS.writeFile "verified_mlir/vitsin_adamdp128x4wxclipdroperf_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitsin_adamdp128x4wxclipdroperf_train_step" "128.0" 4 1000
    0.1 (ema := false) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true) (vbB := 128) (V := Proofs.StableHLO.vitSDims))

#eval IO.FS.writeFile "verified_mlir/vitsin_adamdp128x4wxclipdroperfbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitsin_adamdp128x4wxclipdroperfbf16_train_step" "128.0" 4
    1000 0.1 (ema := false) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true) (vbB := 128) (V := Proofs.StableHLO.vitSDims) (bf16 := true))

#eval IO.FS.writeFile "verified_mlir/vitsin_emadp128x4wxclipdroperfbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitsin_emadp128x4wxclipdroperfbf16_train_step" "128.0" 4
    1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true) (vbB := 128) (V := Proofs.StableHLO.vitSDims) (bf16 := true))

#eval IO.FS.writeFile "verified_mlir/vitsin_emadp128x4wxclipdropeps0000001erfbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitsin_emadp128x4wxclipdropeps0000001erfbf16_train_step"
    "128.0" 4 1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := true)
    (clipStr := "1.0") (sd := true) (vbB := 128) (V := Proofs.StableHLO.vitSDims) (bf16 := true)
    (eps := "1.0e-6"))

#eval IO.FS.writeFile "verified_mlir/vitsin_emadp128x4wxclipdropeps0000001erfbf16_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .erf "vitsin_emadp128x4wxclipdropeps0000001erfbf16_fwd" 1000
    (V := Proofs.StableHLO.vitSDims) (eps := "1.0e-6"))

#eval IO.FS.writeFile "verified_mlir/vitsin_droperf_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .erf "vitsin_droperf_fwd" 1000 (sd := true) (V := Proofs.StableHLO.vitSDims))

#eval IO.FS.writeFile "verified_mlir/vitsin_erf_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .erf "vitsin_erf_fwd" 1000 (V := Proofs.StableHLO.vitSDims))

#eval IO.FS.writeFile "verified_mlir/vitbin_adamdp128x4wxclipdroperf_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitbin_adamdp128x4wxclipdroperf_train_step" "128.0" 4
    1000 0.1 (ema := false) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true) (vbB := 128) (V := Proofs.StableHLO.vitBDims))

#eval IO.FS.writeFile "verified_mlir/vitbin_adamdp128x4wxclipdroperfbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitbin_adamdp128x4wxclipdroperfbf16_train_step" "128.0" 4
    1000 0.1 (ema := false) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true) (vbB := 128) (V := Proofs.StableHLO.vitBDims) (bf16 := true))

#eval IO.FS.writeFile "verified_mlir/vitbin_emadp128x4wxclipdroperfbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitbin_emadp128x4wxclipdroperfbf16_train_step" "128.0" 4
    1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true) (vbB := 128) (V := Proofs.StableHLO.vitBDims) (bf16 := true))

#eval IO.FS.writeFile "verified_mlir/vitbin_emadp128x4wxclipdropeps0000001erfbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitbin_emadp128x4wxclipdropeps0000001erfbf16_train_step"
    "128.0" 4 1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := true)
    (clipStr := "1.0") (sd := true) (vbB := 128) (V := Proofs.StableHLO.vitBDims) (bf16 := true)
    (eps := "1.0e-6"))

#eval IO.FS.writeFile "verified_mlir/vitbin_emadp128x4wxclipdropeps0000001erfbf16_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .erf "vitbin_emadp128x4wxclipdropeps0000001erfbf16_fwd" 1000
    (V := Proofs.StableHLO.vitBDims) (eps := "1.0e-6"))

-- ════════════════════════════════════════════════════════════════════════════════════════
-- § ViT-S and ViT-B as DeiT runs them (2026-10-11; ch 9's S/B marker, `planning/recipe_prep.md` §3)
-- ════════════════════════════════════════════════════════════════════════════════════════
--
-- Tiny's DeiT-recipe render (`vitin_emadp256x4wxdropeps0000001erfbf16`, above) at the two widths:
-- DeiT's global batch 1024, no gradient clipping (`--clip-grad` None; D2), EMA, wx, drop-path,
-- LN ε 1e-6, the exact GELU, bf16. DeiT uses one recipe for Ti/S/B, so the three renders differ
-- in `V` and in how 1024 is laid on four cards:
--
--   * **S: four replicas of 256, one shot** — the same shape as Tiny's. Probed 2026-10-11 as a
--     bare device executable at 4 replicas (`scripts/probes/bf16_peak_memory.py` /
--     `bf16_device_step.py`, `runs/2026-10-11-vits-default-emabf16-4gpu/device_probe.log`): it
--     peaks inside the DEFAULT arena and executes there, so no accumulation and no
--     `LEAN_MLIR_MEM_FRACTION`, which the S driver's docstring says not to set.
--   * **B: two ACCUMULATED micro-batches of 4 × 128** — DeiT-B's 8 × 128 does not fit the four
--     cards one-shot (its 4 × 128 EMA render already peaks over the default arena,
--     `runs/2026-08-27-vitb-global512/`; this render's own peaks are in
--     `runs/2026-10-11-vitb-default-emabf16-4gpu/device_probe.log`). `acc := 2` is the first
--     accumulating ViT render:
--     `OptRecipe.adamwAccum 2` through `vitAdamTrainStepText`'s `acc`, a fifth `[θ|m|v|G|E]` region
--     and the `%aup` / `%akeep` scalars, exact under LayerNorm (no batch statistic sees the
--     micro-batch). The driver reads the 2 off the name (`emaaccdp2x128x4…`, `VerifiedVariant.accK`)
--     and applies on every second micro-batch; `vit-ema-drop-render vitbin <variant>` reconciles the
--     artifact's 1033 operands (2 + 5 × 200 + 7 + 24) with that reading.
--
-- Each has its own eval forward (drop-free f32 at DeiT's ε — S at B = 256 as Tiny's, B at this
-- net's B = 32 geometry) and its tanh twin for the GELU-form twin audit; the twins are not run.
-- Their references: `vits-accum-jax-4gpu` and `vitb-accum-jax-4gpu` (`vit{S,B}ImagenetConfigAccum`,
-- 512 × 2 both — the JAX trainer at S's one-shot 4 × 256 dies RESOURCE_EXHAUSTED even at the raised
-- arena, `runs/2026-10-11-vits-jax-smoke/`, where this render fits the default: the two compilers lay
-- the backward out differently, and the accumulation is exact under LayerNorm either way). The
-- `#guard`s pin the artifact path against
-- `vitAdamVariant` and against the driver's predicates (`ema` leads, `acc` is a substring, no `do`,
-- one `drop`).

-- ── ViT-S at 4 × 256, no clip ──
#eval IO.FS.writeFile "verified_mlir/vitsin_emadp256x4wxdropeps0000001erfbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitsin_emadp256x4wxdropeps0000001erfbf16_train_step"
    "256.0" 4 1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := false)
    (sd := true) (vbB := 256) (V := Proofs.StableHLO.vitSDims) (bf16 := true) (eps := "1.0e-6"))
#guard "vitsin_emadp256x4wxdropeps0000001erfbf16_train_step" ==
  "vitsin_" ++ Proofs.StableHLO.vitAdamVariant 256 4 true true false true ++
    Proofs.StableHLO.bnEpsMarker "1.0e-6" ++ "erf" ++ "bf16" ++ "_train_step"
#guard "emadp256x4wxdropeps0000001erfbf16".startsWith "ema"
#guard !"emadp256x4wxdropeps0000001erfbf16".contains "do"
#guard !"emadp256x4wxdropeps0000001erfbf16".contains "acc"
#guard ("emadp256x4wxdropeps0000001erfbf16".splitOn "drop").length == 2
#eval IO.FS.writeFile "verified_mlir/vitsin_emadp256x4wxdropeps0000001erfbf16_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .erf "vitsin_emadp256x4wxdropeps0000001erfbf16_fwd" 1000 (vbB := 256)
    (V := Proofs.StableHLO.vitSDims) (eps := "1.0e-6"))
-- its tanh twin
#eval IO.FS.writeFile "verified_mlir/vitsin_emadp256x4wxdropeps0000001bf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitsin_emadp256x4wxdropeps0000001bf16_train_step"
    "256.0" 4 1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := false)
    (sd := true) (vbB := 256) (V := Proofs.StableHLO.vitSDims) (bf16 := true) (eps := "1.0e-6"))
#eval IO.FS.writeFile "verified_mlir/vitsin_emadp256x4wxdropeps0000001bf16_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .tanh "vitsin_emadp256x4wxdropeps0000001bf16_fwd" 1000 (vbB := 256)
    (V := Proofs.StableHLO.vitSDims) (eps := "1.0e-6"))

-- ── ViT-B at 2 × (4 × 128), accumulated, no clip ──
#eval IO.FS.writeFile "verified_mlir/vitbin_emaaccdp2x128x4wxdropeps0000001erfbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitbin_emaaccdp2x128x4wxdropeps0000001erfbf16_train_step"
    "128.0" 4 1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := false)
    (sd := true) (vbB := 128) (V := Proofs.StableHLO.vitBDims) (bf16 := true) (eps := "1.0e-6")
    (acc := 2))
#guard "vitbin_emaaccdp2x128x4wxdropeps0000001erfbf16_train_step" ==
  "vitbin_" ++ Proofs.StableHLO.vitAdamVariant 128 4 true true false true (acc := 2) ++
    Proofs.StableHLO.bnEpsMarker "1.0e-6" ++ "erf" ++ "bf16" ++ "_train_step"
-- the driver's reading of the name, spelled as its predicates spell it (this module does not
-- import the driver): `ema` leads, `acc` is a substring, `k` is the digits after `accdp` up to
-- the first `x` (`VerifiedVariant.accK`), 24 masks, no `do`. `tests/TestVariantPredicates.lean`
-- runs the real predicates over this spelling (5 regions, 7 scalars, shadow at index 4).
#guard "emaaccdp2x128x4wxdropeps0000001erfbf16".startsWith "ema"
#guard "emaaccdp2x128x4wxdropeps0000001erfbf16".contains "acc"
#guard ((("emaaccdp2x128x4wxdropeps0000001erfbf16".splitOn "acc").getD 1 "").drop 2
          |>.takeWhile (· != 'x')) == "2"
#guard !"emaaccdp2x128x4wxdropeps0000001erfbf16".contains "do"
#guard ("emaaccdp2x128x4wxdropeps0000001erfbf16".splitOn "drop").length == 2
#eval IO.FS.writeFile "verified_mlir/vitbin_emaaccdp2x128x4wxdropeps0000001erfbf16_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .erf "vitbin_emaaccdp2x128x4wxdropeps0000001erfbf16_fwd" 1000
    (V := Proofs.StableHLO.vitBDims) (eps := "1.0e-6"))
-- its tanh twin
#eval IO.FS.writeFile "verified_mlir/vitbin_emaaccdp2x128x4wxdropeps0000001bf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitbin_emaaccdp2x128x4wxdropeps0000001bf16_train_step"
    "128.0" 4 1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := false)
    (sd := true) (vbB := 128) (V := Proofs.StableHLO.vitBDims) (bf16 := true) (eps := "1.0e-6")
    (acc := 2))
#eval IO.FS.writeFile "verified_mlir/vitbin_emaaccdp2x128x4wxdropeps0000001bf16_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .tanh "vitbin_emaaccdp2x128x4wxdropeps0000001bf16_fwd" 1000
    (V := Proofs.StableHLO.vitBDims) (eps := "1.0e-6"))

-- **The ViT-S and ViT-B renders above with the attention softmax MAX-SHIFTED (2026-10-14),
-- marker `smx`** — the fix the Tiny render took after its NaN at epoch 3 (see the `smx` block
-- after `vitin_emadp256x4wxdropeps0000001erfbf16`). Both carry the same unshifted `exp(s)/Σexp(s)`
-- in every head, with more heads per block than Tiny (6 and 12 vs 3), so each is the render above with one row-max `reduce … maximum` per forward and
-- backward-recompute softmax added and nothing else. Same function (`rowSoftmaxShiftFlat_eq`,
-- `den_softmaxRowBackShiftB_eq`). The eval forwards carry the shift; the tanh twins follow.

-- ── ViT-S at 4 × 256, no clip, `smx` ──
#eval IO.FS.writeFile "verified_mlir/vitsin_emadp256x4wxdropeps0000001smxerfbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitsin_emadp256x4wxdropeps0000001smxerfbf16_train_step"
    "256.0" 4 1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := false)
    (sd := true) (vbB := 256) (V := Proofs.StableHLO.vitSDims) (bf16 := true) (eps := "1.0e-6")
    (smShift := true))
#guard "vitsin_emadp256x4wxdropeps0000001smxerfbf16_train_step" ==
  "vitsin_" ++ Proofs.StableHLO.vitAdamVariant 256 4 true true false true ++
    Proofs.StableHLO.bnEpsMarker "1.0e-6" ++ "smx" ++ "erf" ++ "bf16" ++ "_train_step"
#eval IO.FS.writeFile "verified_mlir/vitsin_emadp256x4wxdropeps0000001smxerfbf16_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .erf "vitsin_emadp256x4wxdropeps0000001smxerfbf16_fwd" 1000 (vbB := 256)
    (V := Proofs.StableHLO.vitSDims) (eps := "1.0e-6") (smShift := true))
-- its tanh twin
#eval IO.FS.writeFile "verified_mlir/vitsin_emadp256x4wxdropeps0000001smxbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitsin_emadp256x4wxdropeps0000001smxbf16_train_step"
    "256.0" 4 1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := false)
    (sd := true) (vbB := 256) (V := Proofs.StableHLO.vitSDims) (bf16 := true) (eps := "1.0e-6")
    (smShift := true))
#eval IO.FS.writeFile "verified_mlir/vitsin_emadp256x4wxdropeps0000001smxbf16_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .tanh "vitsin_emadp256x4wxdropeps0000001smxbf16_fwd" 1000 (vbB := 256)
    (V := Proofs.StableHLO.vitSDims) (eps := "1.0e-6") (smShift := true))

-- ── ViT-S and ViT-B on two large cards ──
-- The same steps as the 4-replica renders beside them, laid out for two cards: S as 2 × 512 (one
-- step of 1024), B as 2 accumulated micro-batches of 2 × 256 (exact under LayerNorm either way).
#eval IO.FS.writeFile "verified_mlir/vitsin_emadp512wxdropeps0000001smxerfbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitsin_emadp512wxdropeps0000001smxerfbf16_train_step"
    "512.0" 2 1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := false)
    (sd := true) (vbB := 512) (V := Proofs.StableHLO.vitSDims) (bf16 := true) (eps := "1.0e-6")
    (smShift := true))
#guard "vitsin_emadp512wxdropeps0000001smxerfbf16_train_step" ==
  "vitsin_" ++ Proofs.StableHLO.vitAdamVariant 512 2 true true false true ++
    Proofs.StableHLO.bnEpsMarker "1.0e-6" ++ "smx" ++ "erf" ++ "bf16" ++ "_train_step"
#eval IO.FS.writeFile "verified_mlir/vitsin_emadp512wxdropeps0000001smxerfbf16_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .erf "vitsin_emadp512wxdropeps0000001smxerfbf16_fwd" 1000 (vbB := 256)
    (V := Proofs.StableHLO.vitSDims) (eps := "1.0e-6") (smShift := true))
#eval IO.FS.writeFile "verified_mlir/vitbin_emaaccdp2x256wxdropeps0000001smxerfbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitbin_emaaccdp2x256wxdropeps0000001smxerfbf16_train_step"
    "256.0" 2 1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := false)
    (sd := true) (vbB := 256) (V := Proofs.StableHLO.vitBDims) (bf16 := true) (eps := "1.0e-6")
    (acc := 2) (smShift := true))
#guard "vitbin_emaaccdp2x256wxdropeps0000001smxerfbf16_train_step" ==
  "vitbin_" ++ Proofs.StableHLO.vitAdamVariant 256 2 true true false true (acc := 2) ++
    Proofs.StableHLO.bnEpsMarker "1.0e-6" ++ "smx" ++ "erf" ++ "bf16" ++ "_train_step"
#eval IO.FS.writeFile "verified_mlir/vitbin_emaaccdp2x256wxdropeps0000001smxerfbf16_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .erf "vitbin_emaaccdp2x256wxdropeps0000001smxerfbf16_fwd" 1000
    (V := Proofs.StableHLO.vitBDims) (eps := "1.0e-6") (smShift := true))

-- their tanh twins
#eval IO.FS.writeFile "verified_mlir/vitsin_emadp512wxdropeps0000001smxbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitsin_emadp512wxdropeps0000001smxbf16_train_step"
    "512.0" 2 1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := false)
    (sd := true) (vbB := 512) (V := Proofs.StableHLO.vitSDims) (bf16 := true) (eps := "1.0e-6")
    (smShift := true))
#eval IO.FS.writeFile "verified_mlir/vitsin_emadp512wxdropeps0000001smxbf16_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .tanh "vitsin_emadp512wxdropeps0000001smxbf16_fwd" 1000 (vbB := 256)
    (V := Proofs.StableHLO.vitSDims) (eps := "1.0e-6") (smShift := true))
#eval IO.FS.writeFile "verified_mlir/vitbin_emaaccdp2x256wxdropeps0000001smxbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitbin_emaaccdp2x256wxdropeps0000001smxbf16_train_step"
    "256.0" 2 1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := false)
    (sd := true) (vbB := 256) (V := Proofs.StableHLO.vitBDims) (bf16 := true) (eps := "1.0e-6")
    (acc := 2) (smShift := true))
#eval IO.FS.writeFile "verified_mlir/vitbin_emaaccdp2x256wxdropeps0000001smxbf16_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .tanh "vitbin_emaaccdp2x256wxdropeps0000001smxbf16_fwd" 1000
    (V := Proofs.StableHLO.vitBDims) (eps := "1.0e-6") (smShift := true))

-- ── ViT-B at 2 × (4 × 128), accumulated, no clip, `smx` ──
#eval IO.FS.writeFile "verified_mlir/vitbin_emaaccdp2x128x4wxdropeps0000001smxerfbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitbin_emaaccdp2x128x4wxdropeps0000001smxerfbf16_train_step"
    "128.0" 4 1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := false)
    (sd := true) (vbB := 128) (V := Proofs.StableHLO.vitBDims) (bf16 := true) (eps := "1.0e-6")
    (acc := 2) (smShift := true))
#guard "vitbin_emaaccdp2x128x4wxdropeps0000001smxerfbf16_train_step" ==
  "vitbin_" ++ Proofs.StableHLO.vitAdamVariant 128 4 true true false true (acc := 2) ++
    Proofs.StableHLO.bnEpsMarker "1.0e-6" ++ "smx" ++ "erf" ++ "bf16" ++ "_train_step"
#guard ((("emaaccdp2x128x4wxdropeps0000001smxerfbf16".splitOn "acc").getD 1 "").drop 2
          |>.takeWhile (· != 'x')) == "2"
#guard ("emaaccdp2x128x4wxdropeps0000001smxerfbf16".splitOn "drop").length == 2
#eval IO.FS.writeFile "verified_mlir/vitbin_emaaccdp2x128x4wxdropeps0000001smxerfbf16_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .erf "vitbin_emaaccdp2x128x4wxdropeps0000001smxerfbf16_fwd" 1000
    (V := Proofs.StableHLO.vitBDims) (eps := "1.0e-6") (smShift := true))
-- its tanh twin
#eval IO.FS.writeFile "verified_mlir/vitbin_emaaccdp2x128x4wxdropeps0000001smxbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitbin_emaaccdp2x128x4wxdropeps0000001smxbf16_train_step"
    "128.0" 4 1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := false)
    (sd := true) (vbB := 128) (V := Proofs.StableHLO.vitBDims) (bf16 := true) (eps := "1.0e-6")
    (acc := 2) (smShift := true))
#eval IO.FS.writeFile "verified_mlir/vitbin_emaaccdp2x128x4wxdropeps0000001smxbf16_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .tanh "vitbin_emaaccdp2x128x4wxdropeps0000001smxbf16_fwd" 1000
    (V := Proofs.StableHLO.vitBDims) (eps := "1.0e-6") (smShift := true))

-- ── ViT-B at 2 × (4 × 128), accumulated, no clip, `smx`, the query/key path in f32 (`qkf32`) ──
-- The render above with the Wq / Wk projections, each head's `Q·Kᵀ` and their backward (the two
-- score-gradient products, Wq's and Wk's input-VJP and weight gradient) emitted as f32 dots:
-- 42 of a block's 90 bf16 dots, 504 of the step's 1,080 (`vBlockFwdB`'s `qkF32` note carries the
-- measurement). The eval forward is f32 already, so the `_fwd` files are the `smx` ones under
-- this name.
#eval IO.FS.writeFile "verified_mlir/vitbin_emaaccdp2x128x4wxdropeps0000001smxqkf32erfbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitbin_emaaccdp2x128x4wxdropeps0000001smxqkf32erfbf16_train_step"
    "128.0" 4 1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := false)
    (sd := true) (vbB := 128) (V := Proofs.StableHLO.vitBDims) (bf16 := true) (eps := "1.0e-6")
    (acc := 2) (smShift := true) (qkF32 := true))
#guard "vitbin_emaaccdp2x128x4wxdropeps0000001smxqkf32erfbf16_train_step" ==
  "vitbin_" ++ Proofs.StableHLO.vitAdamVariant 128 4 true true false true (acc := 2) ++
    Proofs.StableHLO.bnEpsMarker "1.0e-6" ++ "smx" ++ "qkf32" ++ "erf" ++ "bf16" ++ "_train_step"
#guard ((("emaaccdp2x128x4wxdropeps0000001smxqkf32erfbf16".splitOn "acc").getD 1 "").drop 2
          |>.takeWhile (· != 'x')) == "2"
#guard ("emaaccdp2x128x4wxdropeps0000001smxqkf32erfbf16".splitOn "drop").length == 2
#guard ("emaaccdp2x128x4wxdropeps0000001smxqkf32erfbf16".splitOn "erf").length == 2
#eval IO.FS.writeFile "verified_mlir/vitbin_emaaccdp2x128x4wxdropeps0000001smxqkf32erfbf16_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .erf "vitbin_emaaccdp2x128x4wxdropeps0000001smxqkf32erfbf16_fwd" 1000
    (V := Proofs.StableHLO.vitBDims) (eps := "1.0e-6") (smShift := true))
-- its tanh twin
#eval IO.FS.writeFile "verified_mlir/vitbin_emaaccdp2x128x4wxdropeps0000001smxqkf32bf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .tanh "vitbin_emaaccdp2x128x4wxdropeps0000001smxqkf32bf16_train_step"
    "128.0" 4 1000 0.1 (ema := true) (wdExclude := true) (wdStr := "0.05") (clip := false)
    (sd := true) (vbB := 128) (V := Proofs.StableHLO.vitBDims) (bf16 := true) (eps := "1.0e-6")
    (acc := 2) (smShift := true) (qkF32 := true))
#eval IO.FS.writeFile "verified_mlir/vitbin_emaaccdp2x128x4wxdropeps0000001smxqkf32bf16_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .tanh "vitbin_emaaccdp2x128x4wxdropeps0000001smxqkf32bf16_fwd" 1000
    (V := Proofs.StableHLO.vitBDims) (eps := "1.0e-6") (smShift := true))

#eval IO.FS.writeFile "verified_mlir/vitbin_adam128wxclipdroperf_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitbin_adam128wxclipdroperf_train_step" "128.0" 1
    1000 0.1 (ema := false) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true) (vbB := 128) (V := Proofs.StableHLO.vitBDims))

#eval IO.FS.writeFile "verified_mlir/vitbin_adam128wxclipdroperfbf16_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitbin_adam128wxclipdroperfbf16_train_step" "128.0" 1
    1000 0.1 (ema := false) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (sd := true) (vbB := 128) (V := Proofs.StableHLO.vitBDims) (bf16 := true))

#eval IO.FS.writeFile "verified_mlir/vitbin_erf_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .erf "vitbin_erf_fwd" 1000 (V := Proofs.StableHLO.vitBDims))

#eval IO.FS.writeFile "verified_mlir/vitin_adam128erf_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitin_adam128erf_train_step" "128.0" 1 1000
    (wdStr := "0.05") (vbB := 128))

#eval IO.FS.writeFile "verified_mlir/vitin_adamdp128x4erf_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitin_adamdp128x4erf_train_step" "128.0" 4 1000
    (wdStr := "0.05") (vbB := 128))

#eval IO.FS.writeFile "verified_mlir/vitin_erf_fwd.mlir"
  (Proofs.StableHLO.vitFwdRenderB .erf "vitin_erf_fwd" 1000 (vbB := 256))

#eval IO.FS.writeFile "verified_mlir/vitin_adam128wxerf_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitin_adam128wxerf_train_step" "128.0" 1 1000 0.1
    (ema := false) (wdExclude := true) (wdStr := "0.05") (vbB := 128))

#eval IO.FS.writeFile "verified_mlir/vitin_adam128wxcliperf_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitin_adam128wxcliperf_train_step" "128.0" 1 1000 0.1
    (ema := false) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (vbB := 128))

#eval IO.FS.writeFile "verified_mlir/vitin_adamdp128x4wxcliperf_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitin_adamdp128x4wxcliperf_train_step" "128.0" 4 1000
    0.1 (ema := false) (wdExclude := true) (wdStr := "0.05") (clip := true) (clipStr := "1.0")
    (vbB := 128))

#eval IO.FS.writeFile "verified_mlir/vitin_ema128erf_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitin_ema128erf_train_step" "128.0" 1 1000 0.1
    (ema := true) (vbB := 128))

#eval IO.FS.writeFile "verified_mlir/vitin_emadp128x4erf_train_step.mlir"
  (Proofs.StableHLO.vitAdamTrainStepBText .erf "vitin_emadp128x4erf_train_step" "128.0" 4 1000 0.1
    (ema := true) (vbB := 128))

-- The pair variant's three spellings — path, entry, `LEAN_MLIR_VARIANT` — against the name
-- functions, and the driver's predicates on the longer name: still EMA, still 24 drop masks, no
-- `do` / `acc`, the ε marker still read as 1e-6's, and the form read as exact.
#guard Proofs.StableHLO.geluMarker .tanh == "" && Proofs.StableHLO.geluMarker .erf == "erf"
#guard "vitin_emadp128x4wxclipdropeps0000001erfbf16_train_step" ==
  "vitin_" ++ Proofs.StableHLO.vitAdamVariant 128 4 true true true true ++
    Proofs.StableHLO.bnEpsMarker "1.0e-6" ++ Proofs.StableHLO.geluMarker .erf ++ "bf16" ++ "_train_step"
#guard "vitin_adamdp128x4wxclipdroperfbf16_train_step" ==
  "vitin_" ++ Proofs.StableHLO.vitAdamVariant 128 4 false true true true ++
    Proofs.StableHLO.geluMarker .erf ++ "bf16" ++ "_train_step"
#guard "emadp128x4wxclipdropeps0000001erfbf16".startsWith "ema"
#guard !"emadp128x4wxclipdropeps0000001erfbf16".contains "do"
#guard !"emadp128x4wxclipdropeps0000001erfbf16".contains "acc"
#guard ("emadp128x4wxclipdropeps0000001erfbf16".splitOn "drop").length == 2
#guard ("emadp128x4wxclipdropeps0000001erfbf16".splitOn "eps0000001").length == 2
#guard ("emadp128x4wxclipdropeps0000001erfbf16".splitOn "erf").length == 2
-- No tanh name reads as exact: `erf` occurs in no other marker and in no concatenation of them.
#guard !(Proofs.StableHLO.vitAdamVariant 128 4 true true true true ++
    Proofs.StableHLO.bnEpsMarker "1.0e-6" ++ "bf16").contains "erf"
