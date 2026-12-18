import LeanMlir.Verified.Train

/-! # The variant-string predicates, run rather than reasoned about

`LEAN_MLIR_VARIANT` encodes **four independent axes**, and `trainAdamSched` recovers each with
a string test on the name:

| axis | predicate | what it decides |
|---|---|---|
| EMA | `variant.startsWith "ema"` | an EXTRA `[…\|ema]` blob region and two more scalars |
| RMSProp | `"rms"` substring | the mean-square slot initialises to **1.0**, not 0 |
| stochastic depth | `"drop"` substring | N extra `tensor<Bxf32>` scale inputs |
| classifier dropout | `"do"` substring | ONE extra `tensor<Bx1280xf32>` mask input |

Every one of those is a SILENT wrong answer if it misfires: a 3-region blob fed to a 4-region graph
misaligns every parameter, a zero-initialised mean-square is a different optimizer, and a spurious
drop-scale block is an arity error at best.

**EMA and accumulation are INDEPENDENT, so the region count is 3, 4 or 5.** The region guard below
is a three-way partition, checked for being *populated* as well as true, which is the part a count
alone does not give you.

**The naming collides in ways that are not visible by reading names one at a time:**

1. The RMSProp+EMA variant is **`emarms`**, which does not start with "rms". A prefix test on a
   two-axis name fails quietly; the mean-square would initialise to 0.
2. **`rms` ++ `dp` spells `rmsdp`, which CONTAINS "sd"**. So an `"sd"` drop marker fires on
   `rmsdp64` and `emarmsdp64` — every RMSProp data-parallel variant, including the committed and
   gated `efficientnetin_rmsdp64`. The collision is between two OTHER markers meeting, not between
   the new marker and an old one, which is precisely what reading a name at a time cannot show
   you. Hence the marker `"drop"`.

3. Classifier dropout's obvious marker is `"dropout"`, which **contains `"drop"`**, so every
   dropout render would read as a stochastic-depth one and the driver would pack nine mask slots
   the graph does not have. Hence the marker `"do"`; the counterfactual is pinned below
   (`sdOn "adamdropout" == true`).

So the rule, and it is what this file enforces: **with N markers the collisions are between PAIRS
of them, so a new marker has to be checked against every CONCATENATION, not every marker.**

And a second rule: **grow the table from the `*AdamVariant` FUNCTIONS, not from memory.** A
spelling no renderer emits (`emarmsdrop64`, where the real one is `emarms64drop`) names an
artifact that is unloadable. A hand-written table of derived names drifts.

    lake env lean tests/TestVariantPredicates.lean
-/

/-! **THIS FILE OPENS `VerifiedVariant` RATHER THAN PINNING COPIES.**

A table over `private def` transcriptions of what `trainAdamSched` computes would gate *a*
definition of each axis and not *the* definition: an edit to the driver's own
`variant.startsWith "ema"` could not turn this file red, and the two could drift the way
`emarmsdrop64` drifts from `emarms64drop` — the drift this file's own closing rule warns about, one
level up from names to logic.

The five predicates and `accK` live in `LeanMlir/Verified/Train.lean`'s `VerifiedVariant`
namespace; `trainAdamSched` and `VerifiedNet.scoreCheckpoint` both consume them, and so does this
table. *A gate on "the feature is enabled" is not a gate on "the feature is correct"* — and a gate
on a transcription is not a gate on the thing transcribed.
-/
open VerifiedVariant

/-- Every variant string any renderer can produce today, with what each axis MUST read.
    Grown from the `*AdamVariant` functions, not from the artifacts — an artifact that does not
    exist yet is exactly the one whose name will collide. -/
private def table : List (String × Bool × Bool × Bool) :=
  [ -- AdamW
    ("adam", false, false, false), ("adamdp", false, false, false)
  , ("adam64", false, false, false), ("adam128", false, false, false)
  , ("adamdp64", false, false, false), ("adamdp32x4", false, false, false)
  , ("adamdp128x4", false, false, false)
    -- heavy-ball / Nesterov / plain SGD
  , ("mom", false, false, false), ("mom256", false, false, false)
  , ("momdp64", false, false, false), ("sgd", false, false, false)
    -- RMSProp. `rmsdp*` is the pair that spells `"sd"`.
  , ("rms", false, true, false), ("rms64", false, true, false)
  , ("rmsdp64", false, true, false)
    -- EMA
  , ("ema", true, false, false), ("emadp", true, false, false)
  , ("ema128", true, false, false), ("emadp128x4", true, false, false)
    -- EMA × RMSProp — the reference's actual EfficientNet recipe
  , ("emarms", true, true, false), ("emarms64", true, true, false)
  , ("emarmsdp64", true, true, false)
    -- stochastic depth, and all three axes at once
  , ("adamdrop", false, false, true)
    -- `adamdpdrop` — the DP drop render. It is the `dp` and `drop` markers MEETING, the shape of
    -- `rms` ++ `dp` ⊇ "sd". `dp` ++ `drop` spells `dpdrop`, which contains neither "sd" nor "rms"
    -- nor an "ema" prefix — but that is the reasoning the `rmsdp` collision falsifies, so it is
    -- run.
  , ("adamdpdrop", false, false, true)
  , ("rmsdpdrop64", false, true, true)
  , ("emarmsdrop64", true, true, true)
    -- `wx` = timm no_weight_decay (`vitWdDecays`). It needs NO driver predicate of its own —
    -- excluding a param binds a different CONSTANT to `%wd` and changes no arity, no type and no
    -- region — so it appears here for the OPPOSITE reason to the other three: to prove the new
    -- marker does not disturb any of them. That is the check reading names one at a time cannot do,
    -- since a collision lives in a CONCATENATION.
  , ("adamwx", false, false, false), ("adam128wx", false, false, false)
  , ("adamdp128x4wx", false, false, false), ("emawx", true, false, false)
    -- and `wx` composed with each of the three axes, since that is where a collision would be
  , ("emarmswx", true, true, false), ("adamdropwx", false, false, true)
  , ("emarmsdrop64wx", true, true, true)
    -- `clip` = global-norm gradient clipping. Like `wx` it needs NO driver predicate — the clip
    -- changes no arity, no type and no region — so it is here to prove it disturbs none of the
    -- three, in every CONCATENATION it can appear in. It TRAILS `wx` because the ViT/ConvNeXt
    -- reference sets both, so `wxclip` is the shipping spelling.
  , ("adamclip", false, false, false), ("adamwxclip", false, false, false)
  , ("adam128wxclip", false, false, false), ("adamdp128x4wxclip", false, false, false)
  , ("adamdpwxclip", false, false, false), ("emaclip", true, false, false)
    -- and composed with each of the three axes
  , ("emarmsclip", true, true, false), ("adamdropclip", false, false, true)
  , ("emarmsdrop64wxclip", true, true, true)
    -- ConvNeXt's SD spellings, and they are here because the ORDER differs from
    -- EfficientNet's. `cnxAdamVariant` appends `drop` LAST — after `wx` and `clip` — where
    -- `enetAdamVariant` appends it after the batch suffix, so the same three markers concatenate
    -- into different strings on the two nets. Reading either net's order and assuming the other
    -- matches is exactly the one-name-at-a-time reasoning the `sd`/`rmsdp` collision falsified.
    -- `adamdpwxclipdrop` is the shipping ImageNet spelling — `convNeXtTinyImagenetConfig` sets
    -- decay 0.05 + `wdExcludeNormBias` + `gradClipNorm` + `dropPath`, so it is all four at once.
  , ("adamwxclipdrop", false, false, true), ("adamdpwxclipdrop", false, false, true)
  , ("adamdpdrop", false, false, true), ("emawxclipdrop", true, false, true)
    -- ConvNeXt-T's EMA peers of its shipping recipe: `ema` LEADS the whole optimizer name, and
    -- `bf16` trails `drop` — both spellings the driver loads.
  , ("emadpwxclipdropbf16", true, false, true), ("emawxclipdropbf16", true, false, true)
    -- ViT's SD spellings. ViT's variant carries a BATCH suffix the other two do not
    -- (`adam64`, `adam128`), so `drop` concatenates against a DIGIT here — a third ordering of the
    -- same three markers, and the reason this table is run rather than reasoned about.
  , ("adam128wxclipdrop", false, false, true), ("adamdp128x4drop", false, false, true)
  , ("adam64drop", false, false, true)
    -- **AND THE FULL CONCATENATION.** `adamdp128x4wxclipdrop` is what ViT-Tiny, ViT-S and ViT-B
    -- all actually SHIP; the two rows above are each one marker short of it, so it is a row of its
    -- own and runs through all five.
  , ("adamdp128x4wxclipdrop", false, false, true)
    -- CLASSIFIER DROPOUT's spellings. `emarms64drop*` is EfficientNet's REAL ordering — the batch
    -- suffix precedes the regulariser markers — and no renderer emits `emarmsdrop64`. Both are
    -- kept: the real one because it ships, the other because a collision table should cover
    -- strings whether or not anything emits them.
  , ("adamdo", false, false, false), ("emarms64dropdo", true, true, true)
  , ("emarms64drop", true, true, true), ("rmsdo64", false, true, false)
    -- MobileNetV4's JAX-reference recipe: EMA × accumulation × `wx` × classifier dropout × a decay
    -- mark × bf16 — FIVE regions and a mask. `wx` ++ `do` ++ `wd005` spells `wxdowd005`: `do` is
    -- followed by `wd`, and `wd005` must not reach `accK`.
  , ("emaaccdp8x128wxdowd005bf16", true, false, false)
  , ("emaacc8x128wxdowd005bf16", true, false, false)
    -- ViT-B's DeiT-recipe render (2026-10-11): EMA × accumulation × `wx` × stochastic depth × bf16,
    -- with ViT's own `<B>x<replicas>` after `acc<k>x` — `2x128x4` has TWO `x`s and the first ends
    -- `k`. (The committed spelling adds `eps0000001erf` before `bf16`; the ε marker is not a
    -- predicate and stays out of this table.)
  , ("emaaccdp2x128x4wxdropbf16", true, false, true)
    -- ConvNeXt's official-batch renders (2026-10-12, planning/recipe_prep.md §4): EMA × accumulation
    -- × `wx` × stochastic depth × bf16 at both GELU forms, 4 × 64 × 16 = 4096. ConvNeXt has NO batch
    -- suffix, so `16x` meets `wx` directly — `accK` ends at the FIRST `x` and `wx`'s cannot reach it.
  , ("emaaccdp16xwxdroperfbf16", true, false, true)
  , ("emaaccdp16xwxdropbf16", true, false, true)
    -- The same step with ONE gradient exchange per cycle (2026-11-15): `cyc` closes the
    -- accumulation group, after `16x`, and spells no other marker — the blob layout, the scalars
    -- and the masks are the per-micro-batch render's.
  , ("emaaccdp16xcycwxdroperfbf16", true, false, true)
  , ("emaaccdp16xcycwxdropbf16", true, false, true)
    -- ConvNeXt-T on the Orin Nano (2026-10-27): plain AdamW at 8 × 4 = 32, one device — nothing
    -- after `4x`, so k ends at the string's only `x`.
  , ("acc4x", false, false, false)
    -- MobileNetV2's reference recipe: RMSProp × `wx` × dropout × α = 0 × bf16.
    -- `do` is followed by `ls0`, and `rms` ++ `dp` must still not read as stochastic depth.
  , ("rmsdp64wxdols0bf16", false, true, false)
    -- …and at TF-slim's BN ε: `ls0` ++ `eps0001` must not read as a batch or a smoothing mass.
  , ("rmsdp64wxdols0eps0001bf16", false, true, false)
    -- EfficientNet-B0's TF recipe: `do` ++ `wx` ++ `eps0001` — `dowx` must still
    -- read as dropout exactly once, and `drop` stays the one stochastic-depth marker.
  , ("emarmsdp64dropdowxeps0001bf16", true, true, true)
    -- …and at TF's own optimizer and decay set (2026-10-12, recipe_prep.md §7): `rmstf` ++ `dp`,
    -- then `do` ++ `wn` ++ `eps0001` — `down` must read as classifier dropout + the keep-bias set,
    -- and `tfdp` / `wneps` as nothing.
  , ("emarmstfdp64dropdowneps0001bf16", true, true, true)
    -- MobileNetV2 as TF-slim's README runs it (2026-10-12, planning/recipe_prep.md §6): the EMA
    -- prefix on `rmstf` (`OptRecipe.rmspropTf`, TF1's rate placement — `tf` ++ `dp` spells `tfdp`,
    -- which is no marker), then `wx` ++ `dw` ++ `do` — `dwdo` must read as dropout exactly once
    -- and as nothing else (`dw` ++ `do` spells `wd`, which no predicate reads), no `drop`, no `sd`.
  , ("emarmstfdp64wxdwdoeps0001bf16", true, true, false)
    -- **EMA × ACCUMULATION — the FIVE-region spellings** (RSB-A2/A1). A partition guard that has
    -- only ever seen a two-way split goes green on a graph it has never seen, and this is the axis
    -- where "green" means "every parameter aligned".
    -- The `ema` marker LEADS, because `emaOn` is a PREFIX test and `accOn` is a substring one.
    -- So `lamb` ++ `acc` stays in the middle and `ema` goes in front of the whole optimizer name.
  , ("emalambaccdp8x64wxclipbce", true, false, false)
  , ("emalambacc8x64wxclipbce", true, false, false)
  , ("emalambaccdp8x64wxclipbcewd001", true, false, false)
  , ("emaaccdp4x64", true, false, false), ("emaacc4x64", true, false, false)
    -- **…AND WITH STOCHASTIC DEPTH — RSB-A2/A1 COMPLETE.** Six markers on one name, and `drop`
    -- lands in the MIDDLE (`[clip][drop][bce]`), so it has neighbours on both sides where `ema` has
    -- only one. The two adjacencies it adds are `clip`++`drop` and `drop`++`bce`; neither spells
    -- `"do"` (`dr`, not `do`), which is the collision class of the header.
  , ("emalambaccdp8x64wxclipdropbce", true, false, true)
  , ("emalambacc8x64wxclipdropbce", true, false, true)
  , ("emalambaccdp8x64wxclipdropbcewd001", true, false, true)
  , ("emalambacc8x64wxclipdropbcewd001", true, false, true)
    -- …at the REFERENCE's own factorisation of 2048: `k = 4` x 128 per device. `k` is one
    -- digit and the batch is three, the reverse of `acc8x64`'s shape, so the `takeWhile (!= 'x')`
    -- parse is exercised from the other side.
  , ("emalambaccdp4x128wxclipdropbcebf16", true, false, true)
  , ("emalambacc4x128wxclipdropbcebf16", true, false, true)
  , ("emalambaccdp4x128wxclipdropbcewd001bf16", true, false, true)
  , ("emalambacc4x128wxclipdropbcewd001bf16", true, false, true)
    -- and their fp32 peers, which fit once the allocator is told to use the card
  , ("emalambaccdp4x128wxclipdropbce", true, false, true)
  , ("emalambacc4x128wxclipdropbce", true, false, true)
  , ("emalambaccdp4x128wxclipdropbcewd001", true, false, true)
    -- RSB-A2/A1 as RSB's Table 2 has them: the same four markers without the `ema` prefix
  , ("lambaccdp4x128wxclipdropbcebf16", false, false, true)
  , ("lambaccdp4x128wxclipdropbce", false, false, true)
  , ("lambaccdp4x128wxclipdropbcewd001bf16", false, false, true)
  , ("lambaccdp4x128wxclipdropbcewd001", false, false, true)
    -- MobileNetV4's paper tier: `drop` ++ `do` ++ `wd01`. `dropdo` must read as stochastic depth
    -- AND as dropout, each once, and `wd01` must not reach `accK`.
  , ("accdp8x128wxdropdowd01bf16", false, false, true)
  , ("acc8x128wxdropdowd01bf16", false, false, true)
  , ("emalambacc4x128wxclipdropbcewd001", true, false, true)
    -- GRADIENT ACCUMULATION's spellings (`r34AdamVariant .adamwAccum`). Both carry `k` and a
    -- batch, so the marker concatenates against DIGITS and an `x` — a shape none of the other four
    -- markers has, and `accdp` puts `dp` INSIDE the prefix rather than after it.
  , ("acc4x64", false, false, false), ("accdp8x64", false, false, false)
  , ("acc2x128", false, false, false)
    -- RSB-A3's COMPOSED optimizer (`r34AdamVariant .lambAccum`) — LAMB × accumulation × BCE, i.e.
    -- the marker `acc` with ANOTHER OPTIMIZER NAME IN FRONT OF IT, so a prefix test for `acc`
    -- misses it: `lamb` ++ `acc` is the concatenation "the marker leads" rules out by assumption.
    -- It also trails `bce`, so `acc` here is bracketed on BOTH sides.
  , ("lambacc8x64bce", false, false, false), ("lambaccdp8x64bce", false, false, false)
  , ("lambacc4x64bce", false, false, false), ("lambaccdp4x64", false, false, false)
    -- The same composed optimizer WITH the global-norm clip, which is the optimizer timm's `Lamb`
    -- actually is (`max_grad_norm = 1.0` by default). This is a FIFTH placement for `clip`: on
    -- ConvNeXt it trails everything, on ViT it meets a digit, and here it is BRACKETED — `wx`
    -- before it and `bce` after — inside a name that also carries `acc` and its `k`. The
    -- load-bearing question is not whether `clip` reads as an axis (it is not one) but whether
    -- inserting it between `wx` and `bce` disturbs the `k` PARSE, which is a substring search
    -- followed by a `takeWhile`.
  , ("lambacc8x64wxclipbce", false, false, false)
  , ("lambaccdp8x64wxclipbce", false, false, false)
    -- The `wdStr` axis: RSB-A1's decay 0.01 against A3's 0.02. `%wd` is a BAKED
    -- constant, so the VALUE has to reach the name or two graphs share one path — `wdVariantMark`.
    -- A SIXTH placement, and the first marker that carries DIGITS OF ITS OWN after the batch's:
    -- `…64wxclipbcewd001` puts a second run of digits at the very end, and the `k` parse works by
    -- finding "acc"/"accdp" and taking the digits up to the "x". "The trailing digits cannot reach
    -- the leading ones" is reasoning, so it is RUN.
  , ("lambaccdp8x64wxclipbcewd001", false, false, false)
  , ("lambacc8x64wxclipbcewd001", false, false, false)
    -- **bf16.** Every bf16 render in the tree goes through these five predicates. A SEVENTH marker
    -- placement, and the one that lands after everything else including the decay's digits — so
    -- `…bcewd001bf16` puts a THIRD token after the batch's digits, and `bf16` carries digits too.
    -- The specific risks, all run rather than reasoned about: `bf16` must not spell "do" (it
    -- does not, and neither does `drop` ++ `bf16` — "do" needs d-then-o and `drop` is d-r-o-p),
    -- must not start "ema", must not contain "rms", and must not disturb the `k` parse, which
    -- finds "acc"/"accdp" and reads the digits up to the "x".
  , ("lambaccdp8x64wxclipbcebf16", false, false, false)
  , ("lambaccdp4x128wxclipbcebf16", false, false, false)
  , ("lambacc8x64wxclipbcebf16", false, false, false)
  , ("lambaccdp8x64wxclipbcewd001bf16", false, false, false)
  , ("lambacc8x64wxclipbcewd001bf16", false, false, false)
    -- and a NON-accumulating bf16 render, so the partition below is tested in both directions:
    -- this is R50's shipped `momdp64bf16`, which must read as 3 regions.
  , ("momdp64bf16", false, false, false)
    -- **ViT's bf16 spellings, and they are a DIFFERENT adjacency from R50's.** Above, `bf16`
    -- lands after `bce`/`wd001`; here it lands directly after `drop`, so this is the concatenation
    -- the block comment reasons about ("`drop` ++ `bf16` does not spell `do`") actually run. Both
    -- ship: `vitin`/`vitsin` carry the DP one, and ViT-B's global-512 pair carries the 1-replica
    -- peer.
  , ("adamdp128x4wxclipdropbf16", false, false, true)
  , ("adam128wxclipdropbf16", false, false, true)
    -- **The exact GELU**, `geluMarker`'s `erf`: every ImageNet ConvNeXt and ViT spelling again
    -- with the marker closing the name, before `bf16`. It needs no layout predicate (the form
    -- changes no arity, type or region), so these rows show it disturbs none of the five; the
    -- driver reads it only to pick the forward (`erfOn`, `fwdStem`, below). Its adjacencies are
    -- new ones: after a digit (`128erf`), after `dp`, `wx`, `clip` and `drop` (`droperf`), and
    -- before `bf16`.
  , ("adamerf", false, false, false), ("adamdperf", false, false, false)
  , ("emaerf", true, false, false), ("emadperf", true, false, false)
  , ("adamwxerf", false, false, false), ("adamwxcliperf", false, false, false)
  , ("adamdpwxcliperf", false, false, false)
  , ("adamwxclipdroperf", false, false, true), ("adamdpwxclipdroperf", false, false, true)
  , ("adamwxclipdroperfbf16", false, false, true), ("adamdpwxclipdroperfbf16", false, false, true)
  , ("emawxclipdroperfbf16", true, false, true), ("emadpwxclipdroperfbf16", true, false, true)
  , ("adam128erf", false, false, false), ("adamdp128x4erf", false, false, false)
  , ("ema128erf", true, false, false), ("emadp128x4erf", true, false, false)
  , ("adam128wxerf", false, false, false), ("adam128wxcliperf", false, false, false)
  , ("adamdp128x4wxcliperf", false, false, false)
  , ("adamdp128x4wxclipdroperf", false, false, true)
  , ("adamdp128x2wxclipdroperf", false, false, true)
  , ("adamdp256x2wxclipdroperf", false, false, true)
  , ("adam128wxclipdroperf", false, false, true), ("adam128wxclipdroperfbf16", false, false, true)
  , ("adamdp128x4wxclipdroperfbf16", false, false, true)
  , ("emadp128x4wxclipdroperfbf16", true, false, true)
    -- LAMB (`r34AdamVariant .lamb`). It needs NO driver predicate — three regions, the same
    -- `[θ|m|v]` signature as `adam`, because the trust ratio is computed inside the graph from θ
    -- and the direction and needs no extra state. So it is here for `wx`/`clip`'s reason: to prove
    -- the new marker disturbs NONE of the five. `lamb` ends in `b` and `lambdp` puts `dp` after it.
  , ("lamb64", false, false, false), ("lambdp64", false, false, false) ]

#guard table.all (fun (v, e, r, s) => emaOn v == e && rmsOn v == r && sdOn v == s)

-- THE `do` MARKER AGAINST EVERY CONCATENATION IN THE TABLE, which is the check this file
-- exists for. `"do"` is two characters, so the question is not "does any marker contain it" but
-- "can any PAIR of markers, or a marker meeting a digit, spell it" — the `rms` ++ `dp` ⊇ "sd"
-- shape. Answer, RUN rather than reasoned: no existing marker ends in `d` and none begins with
-- `o`, and no marker contains `do` internally (`drop` is d-r-o-p). So `cdOn` fires on exactly the
-- variants that set it.
#guard table.all (fun (v, _, _, _) => cdOn v == (v.contains "do"))
#guard cdOn "adamdo" == true
#guard cdOn "emarms64dropdo" == true
-- …and on NONE of the others. This is the load-bearing half — every remaining row is a committed,
-- gated artifact whose driver path must not grow a mask input — and it is stated as a PARTITION
-- rather than as a count or a disjunction of excuses: gate the partition, not the count. A
-- patched-up `|| v == … || s` chain misses a dropout spelling (`rmsdo64`) nobody updated it for;
-- a partition cannot rot that way: adding a spelling to the table without adding it here fails
-- immediately.
private def dropoutSpellings : List String := ["adamdo", "emarms64dropdo", "rmsdo64",
  "emaaccdp8x128wxdowd005bf16", "emaacc8x128wxdowd005bf16",
  "rmsdp64wxdols0bf16", "rmsdp64wxdols0eps0001bf16", "emarmsdp64dropdowxeps0001bf16",
  "emarmstfdp64dropdowneps0001bf16",
  "emarmstfdp64wxdwdoeps0001bf16",
  "accdp8x128wxdropdowd01bf16", "acc8x128wxdropdowd01bf16"]
#guard table.all (fun (v, _, _, _) => cdOn v == dropoutSpellings.contains v)
#guard dropoutSpellings.all (fun v => table.any (fun (t, _, _, _) => t == v))
#guard cdOn "emarms64drop" == false      -- `drop` alone must NOT read as dropout
#guard cdOn "adamdpdrop" == false        -- nor `dp` ++ `drop`
#guard cdOn "adamdp128x4wxclipdrop" == false
#guard cdOn "rmsdp64" == false
-- And the reverse direction — the one that forced the spelling. A `"dropout"` marker would make
-- every dropout render read as a stochastic-depth one; this is that counterfactual, pinned.
#guard sdOn "adamdropout" == true        -- what `"dropout"` WOULD have done: a false SD positive
#guard sdOn "adamdo" == false            -- what `"do"` actually does
-- and `do` must not disturb the other three axes in the combined spelling
#guard emaOn "emarms64dropdo" == true
#guard rmsOn "emarms64dropdo" == true
#guard sdOn  "emarms64dropdo" == true

-- The `"sd"` collision, pinned directly: an `"sd"` marker fires on `rmsdp64`, `"drop"` does not.
#guard ("rmsdp64".contains "sd") == true
#guard sdOn "rmsdp64" == false
-- `rmstf` ++ `dp` and `wx` ++ `dw` ++ `do`, the two new concatenations of 2026-10-12: `rmsOn`
-- is a SUBSTRING test, so the TF-placement slug keeps the mean-square-at-1.0 path; `tfdp` and
-- `dwdo` spell no `sd`, no `drop`, no `acc`; and `accK` is not disturbed by the `64` after `dp`.
#guard rmsOn "emarmstfdp64wxdwdoeps0001bf16" == true
#guard (!"rmstfdp64".contains "sd") && (!"wxdwdo".contains "drop") && (!"emarmstfdp64wxdwdoeps0001bf16".contains "acc")
#guard accK "emarmstfdp64wxdwdoeps0001bf16" == 1

-- And why the drop marker must TRAIL: a leading one breaks the EMA test, which is the `emarms`
-- shape. `dropema` is not a name anything produces today — that is the point of checking it here.
#guard emaOn "dropema" == false
#guard emaOn "emadrop" == true

-- The `wx` marker against every CONCATENATION, not against the other markers one at a time.
-- The header's collision is `rms` ++ `dp` spelling `rmsdp` ⊇ "sd"; the analogous
-- question for `wx` is whether any pair of markers can spell it. None can — no marker ends in `w`
-- and none begins with `x` — and these are the checks that say so rather than the reasoning.
#guard (!"adamdp128x4wx".contains "rms")
#guard (!"adamdp128x4wx".contains "drop")
#guard sdOn "adamdp128x4wx" == false
#guard rmsOn "adamdp128x4wx" == false
-- and `wx` must not create an "ema" prefix where there was none
#guard emaOn "adamwx" == false

-- The `clip` marker against every CONCATENATION. Same question as `wx`: can any PAIR of existing
-- markers spell it? No marker ends in `c`, `cl` or `cli`, and none begins with `lip`, `ip` or `p` —
-- but "no marker begins with p" is exactly the kind of reasoning `rms` ++ `dp` ⊇ "sd" falsified, so
-- these run it instead. Note `clip` contains no substring of "ema"/"rms"/"drop" either way round.
#guard ("emarmsdrop64wxclip".contains "rms")     -- still finds the REAL rms
#guard ("emarmsdrop64wxclip".contains "drop")    -- still finds the REAL drop
#guard emaOn "emarmsdrop64wxclip" == true                    -- still finds the REAL ema
#guard rmsOn "adamdp128x4wxclip" == false                    -- and invents none of them
#guard sdOn  "adamdp128x4wxclip" == false
#guard emaOn "adamdp128x4wxclip" == false
-- and the one that would bite if `clip` ever LED rather than trailed, the `dropema` shape:
-- the DP drop spelling: `dp` ++ `drop` must not resurrect the `sd` collision, and must not
-- invent an rms/ema axis that is not there.
#guard sdOn  "adamdpdrop" == true
#guard rmsOn "adamdpdrop" == false
#guard emaOn "adamdpdrop" == false
#guard (!"adamdpdrop".contains "sd")      -- an `"sd"` marker does not fire either
#guard emaOn "clipema" == false
#guard emaOn "emaclip" == true

-- THE `acc` MARKER AGAINST EVERY CONCATENATION IN THE TABLE. Stated as a PARTITION, the form the
-- `do` block above uses.
private def accumSpellings : List String :=
  ["acc4x64", "accdp8x64", "acc2x128",
   -- the composed spellings; they MUST be in this partition or the driver reads 3 regions for a
   -- 4-region graph — which is exactly what a prefix test does.
   "lambacc8x64bce", "lambaccdp8x64bce", "lambacc4x64bce", "lambaccdp4x64",
   -- the clipped peers — same 4-region graph, one more trailing marker
   "lambacc8x64wxclipbce", "lambaccdp8x64wxclipbce",
   -- the A1-decay peers — same 4-region graph, one more trailing marker
   "lambaccdp8x64wxclipbcewd001", "lambacc8x64wxclipbcewd001",
   -- the bf16 peers of both tiers (RSB-A2 and RSB-A1 at 224). Same 4-region graph;
   -- `bf16` is the outermost marker and must not reach the `k` parse. `momdp64bf16` is
   -- deliberately NOT here — it is the other direction of the partition, a bf16 render with no
   -- accumulation, and listing it would make this check pass for the wrong reason.
   "lambaccdp8x64wxclipbcebf16", "lambacc8x64wxclipbcebf16", "lambaccdp4x128wxclipbcebf16",
   "lambaccdp8x64wxclipbcewd001bf16", "lambacc8x64wxclipbcewd001bf16",
   -- the FIVE-region peers: accumulation composed with the EMA shadow, which is
   -- RSB-A2/A1's real recipe.
   "emalambaccdp8x64wxclipbce", "emalambacc8x64wxclipbce",
   "emalambaccdp8x64wxclipbcewd001", "emaaccdp4x64", "emaacc4x64",
   -- and the same four with stochastic depth — RSB-A2/A1 complete
   "emalambaccdp8x64wxclipdropbce", "emalambacc8x64wxclipdropbce",
   "emalambaccdp8x64wxclipdropbcewd001", "emalambacc8x64wxclipdropbcewd001",
   -- the ghost-BN-aligned pair, k = 4 x 128 per device
   "emalambaccdp4x128wxclipdropbcebf16", "emalambacc4x128wxclipdropbcebf16",
   "emalambaccdp4x128wxclipdropbcewd001bf16", "emalambacc4x128wxclipdropbcewd001bf16",
   "emalambaccdp4x128wxclipdropbce", "emalambacc4x128wxclipdropbce",
   "emalambaccdp4x128wxclipdropbcewd001", "emalambacc4x128wxclipdropbcewd001",
   -- MobileNetV4's reference recipe, 8 × (4 × 128)
   "emaaccdp8x128wxdowd005bf16", "emaacc8x128wxdowd005bf16",
   -- RSB-A2/A1 without the EMA shadow, and MobileNetV4's paper tier
   "lambaccdp4x128wxclipdropbcebf16", "lambaccdp4x128wxclipdropbce",
   "lambaccdp4x128wxclipdropbcewd001bf16", "lambaccdp4x128wxclipdropbcewd001",
   -- ViT-B's DeiT-recipe render, 2 × (4 × 128) — in the table since 2026-10-11, in this list since
   -- 2026-10-12 (the partition guard below read red on the unpushed branch until then)
   "emaaccdp2x128x4wxdropbf16",
   -- ConvNeXt's official batch, 16 × (4 × 64), at both GELU forms
   "emaaccdp16xwxdroperfbf16", "emaaccdp16xwxdropbf16", "emaaccdp16xcycwxdroperfbf16",
   "emaaccdp16xcycwxdropbf16",
   -- ConvNeXt-T on the Orin Nano, 8 × 4
   "acc4x",
   "accdp8x128wxdropdowd01bf16", "acc8x128wxdropdowd01bf16"]
#guard table.all (fun (v, _, _, _) => accOn v == accumSpellings.contains v)
-- MobileNetV4's recipe: k = 8 read back past `dp`, and nothing else read into it
#guard accK "emaaccdp8x128wxdowd005bf16" == 8
#guard accK "emaacc8x128wxdowd005bf16" == 8
#guard accK "accdp8x128wxdropdowd01bf16" == 8
#guard accK "lambaccdp4x128wxclipdropbcewd001bf16" == 4
-- ConvNeXt's k = 16 with `wx` RIGHT AFTER `16x`: the first `x` ends k, and the second (`wx`) is
-- never reached — two digits, no batch between them and the marker.
#guard accK "emaaccdp2x128x4wxdropbf16" == 2
#guard accK "emaaccdp16xwxdroperfbf16" == 16
#guard accK "emaaccdp16xwxdropbf16" == 16
-- `cyc` after `16x`: k is still 16, the layout is the per-micro-batch render's, and the marker is
-- read by `cycOn` alone — on an accumulating name only.
#guard accK "emaaccdp16xcycwxdroperfbf16" == 16
#guard nRegions "emaaccdp16xcycwxdroperfbf16" == nRegions "emaaccdp16xwxdroperfbf16"
#guard nScalars "emaaccdp16xcycwxdroperfbf16" == nScalars "emaaccdp16xwxdroperfbf16"
#guard cycOn "emaaccdp16xcycwxdroperfbf16"
#guard table.all (fun (v, _, _, _) => cycOn v == (v.startsWith "emaaccdp16xcyc"))
#guard accK "acc4x" == 4 && nRegions "acc4x" == 4
#guard lambOn "emaaccdp8x128wxdowd005bf16" == false
#guard bceOn "emaaccdp8x128wxdowd005bf16" == false
#guard accumSpellings.all (fun v => table.any (fun (t, _, _, _) => t == v))
-- and accumulation must disturb NONE of the other three axes it does not compose with. `acc4x64`
-- contains no "rms" and no "drop"; `accdp8x64` puts `dp` inside the prefix, which is a placement no
-- other marker uses, so it is run rather than reasoned about.
-- **`emaOn`, `sdOn` and `cdOn` are NOT in this conjunction**, because each pairing is legal:
-- EMA × accumulation is a five-region render (RSB-A2/A1); RSB-A2/A1 render accumulation WITH
-- stochastic depth (`emalambaccdp8x64wxclipdropbce`); MobileNetV4's reference recipe renders
-- accumulation WITH classifier dropout (`emaaccdp8x128wxdowd005bf16`) — the driver draws the mask
-- per micro-step and packs it after the accumulator's scalars. A guard saying they never co-occur
-- would record the absence of a render, not a fact about the naming. The ordering rule below
-- covers the `emaOn` half.
#guard table.all (fun (v, _, _, _) => !accOn v || !rmsOn v)
-- and the ordering rule: whenever BOTH fire, the `ema`
-- marker must LEAD. `emaOn` is a prefix test and `accOn` a substring one, so `lambaccema…` would
-- read as accumulation-only and pack four regions into a five-region graph.
#guard table.all (fun (v, _, _, _) => !(accOn v && emaOn v) || v.startsWith "ema")
#guard emaOn "lambaccdp8x64wxclipbceema" == false   -- the trailing spelling: silently 4 regions
-- the reverse direction, which is the load-bearing half: every committed 3-region variant must
-- NOT read as accumulation, or the driver packs a fourth region into a graph that has three.
#guard accOn "adamdp64" == false
#guard accOn "emarmsdp64" == false
#guard accOn "momdp64" == false
#guard accOn "adamdpwxclipdrop" == false
-- `ema` × `acc` reads as BOTH. `accOn "emaacc4x64" == false` would not be a safe answer: a refusal
-- of the form `if emaOn && accOn then throw` could then never fire, and the combination would run
-- as EMA with accumulation SILENTLY DROPPED — a 4-region graph fed 4 regions, no arity error, and
-- no gradient accumulation.
#guard accOn "emaacc4x64" == true
#guard emaOn "emaacc4x64" == true
-- THE PREFIX TEST's DIRECT COUNTERFACTUAL: what a prefix test returns for the composed name,
-- pinned so it cannot come back silently.
#guard ("lambaccdp8x64bce".startsWith "acc") == false   -- a prefix test: MISSES it
#guard accOn "lambaccdp8x64bce" == true                 -- `accOn`: catches it
#guard accOn "lambacc8x64bce" == true
-- and the composed names must disturb none of the other four axes — `acc` is bracketed by `lamb`
-- before and `bce` after, a placement no other marker has had.
#guard emaOn "lambaccdp8x64bce" == false
#guard rmsOn "lambaccdp8x64bce" == false
#guard sdOn  "lambaccdp8x64bce" == false
#guard cdOn  "lambaccdp8x64bce" == false    -- `dp` is not `do`; the two differ in one character
-- `k` ROUND-TRIPS, both spellings, including the two-digit case where `accdp` must be stripped
-- as 5 characters and `acc` as 3. Getting this off by one gives k = 8 read as 0 or as 88.
#guard accK "acc4x64" == 4
#guard accK "accdp8x64" == 8
#guard accK "acc2x128" == 2
#guard accK "acc16x32" == 16
#guard accK "accdp16x64" == 16
#guard accK "adamdp64" == 1        -- non-accumulation variants read k = 1, i.e. no accumulation
-- `k` OUT OF THE COMPOSED NAMES, which is where a fixed-offset parse breaks: `v.drop 3`
-- assumes the string starts with `acc`, so on `lambaccdp8x64bce` it drops "lam" and reads "bacc…".
#guard accK "lambaccdp8x64bce" == 8
#guard accK "lambacc4x64bce" == 4
#guard accK "lambaccdp4x64" == 4
-- and the trailing `bce` must not leak into `k` any more than the batch does
#guard accK "lambacc8x64bce" == 8
#guard accK "lambacc8x64bce" != 64
-- **AND `k` SURVIVES THE TWO EXTRA TRAILING MARKERS.** `wx` ++ `clip` sits between the batch
-- and `bce`, so `k`'s digits are followed by `x64wxclipbce` rather than `x64bce`. The parse
-- takes digits between `acc`/`accdp` and the `x`, so neither marker can reach them — but "the
-- suffix cannot reach the prefix" is reasoning, so it is run.
#guard accK "lambaccdp8x64wxclipbce" == 8
#guard accK "lambacc8x64wxclipbce" == 8
#guard accK "lambacc8x64wxclipbce" != 64
#guard accOn "lambaccdp8x64wxclipbce" == true
-- and the 4-region arithmetic, which is what a checkpoint's size is read against: adding `clip`
-- must not turn RSB-A3's 4-region graph into a 3-region read.
#guard nRegions "lambaccdp8x64wxclipbce" == 4
#guard nScalars "lambaccdp8x64wxclipbce" == 5
-- **AND THE SAME NAME WITH THE `ema` PREFIX IS FIVE REGIONS AND SEVEN SCALARS** — RSB-A2's
-- real composition. `ema` must not disturb `k`, the optimizer, or any of the other four axes:
-- it is prepended to a string that already carries five markers, which is the outermost placement
-- this table has.
#guard nRegions "emalambaccdp8x64wxclipbce" == 5
#guard nScalars "emalambaccdp8x64wxclipbce" == 7
#guard emaOn "emalambaccdp8x64wxclipbce" == true
#guard accOn "emalambaccdp8x64wxclipbce" == true
#guard accK  "emalambaccdp8x64wxclipbce" == 8
#guard rmsOn "emalambaccdp8x64wxclipbce" == false
#guard sdOn  "emalambaccdp8x64wxclipbce" == false
#guard cdOn  "emalambaccdp8x64wxclipbce" == false
-- and with the decay marker too, which is A1's spelling — `wd001` after `bce`, `ema` before all
-- of it, so `k` is bracketed by markers on BOTH sides for the first time in this table.
#guard nRegions "emalambaccdp8x64wxclipbcewd001" == 5
#guard accK "emalambaccdp8x64wxclipbcewd001" == 8
-- THE REGION INDICES, which are what a checkpoint is SLICED at rather than merely sized by.
-- `G` before `E` is the ordering that keeps every previously-written blob readable: at `acc`
-- alone the accumulator is region 3, at `ema` alone the shadow is region 3, and only the
-- composition moves the shadow to 4. A reversed order re-homes every committed `ema*` file.
#guard emaRegion "emalambaccdp8x64wxclipbce" == some 4
#guard emaRegion "ema128" == some 3
#guard emaRegion "emarmsdp64" == some 3
#guard emaRegion "lambaccdp8x64wxclipbce" == none
#guard emaRegion "adamdp128x4wxclipdrop" == none
#guard emaScalarOff "emalambaccdp8x64wxclipbce" == 5
#guard emaScalarOff "ema128" == 3
-- **RSB-A2 COMPLETE: five regions, seven scalars, AND sixteen drop masks.** `drop` adds graph
-- INPUTS, never regions or scalars, so it must move neither count — that independence is the check.
#guard nRegions "emalambaccdp8x64wxclipdropbce" == 5
#guard nScalars "emalambaccdp8x64wxclipdropbce" == 7
#guard emaRegion "emalambaccdp8x64wxclipdropbce" == some 4
#guard sdOn   "emalambaccdp8x64wxclipdropbce" == true
#guard emaOn  "emalambaccdp8x64wxclipdropbce" == true
#guard accOn  "emalambaccdp8x64wxclipdropbce" == true
#guard accK   "emalambaccdp8x64wxclipdropbce" == 8
#guard cdOn   "emalambaccdp8x64wxclipdropbce" == false   -- `dr`, not `do`
#guard rmsOn  "emalambaccdp8x64wxclipdropbce" == false
-- and `drop` must not disturb `k` — it sits between the batch and `bce`, so the digits `8`
-- are followed by `x64wxclipdropbce` rather than `x64wxclipbce`.
#guard accK "emalambaccdp8x64wxclipdropbcewd001" == 8
#guard accK "emalambaccdp8x64wxclipdropbcewd001" != 64
#guard nRegions "emalambaccdp8x64wxclipdropbcewd001" == 5
-- **ViT-B's `emaaccdp2x128x4…` (2026-10-11): `k` ends at the FIRST `x`, not ViT's replica `x`.**
-- `2x128x4` is `acc` 2 × per-replica 128 × 4 replicas; a parse that took the digits up to the
-- LAST `x` would read k = 2x128 → 0 and the driver would refuse at load (`accK < 1`), which is the
-- loud direction, but the pin is here so the spelling cannot drift toward a quiet one.
#guard accK "emaaccdp2x128x4wxdropbf16" == 2
#guard accK "emaaccdp2x128x4wxdropeps0000001erfbf16" == 2
#guard nRegions "emaaccdp2x128x4wxdropbf16" == 5
#guard nScalars "emaaccdp2x128x4wxdropbf16" == 7
#guard emaRegion "emaaccdp2x128x4wxdropbf16" == some 4
#guard emaScalarOff "emaaccdp2x128x4wxdropbf16" == 5
#guard sdOn "emaaccdp2x128x4wxdropbf16" == true
#guard cdOn "emaaccdp2x128x4wxdropbf16" == false
-- THE COUNTERFACTUAL FOR `drop`'s ADJACENCIES, run rather than reasoned about — the collisions
-- in this naming live in a PAIR of markers meeting, never in the marker alone.
#guard cdOn "wxclipdrop" == false
#guard cdOn "dropbce" == false
#guard sdOn "wxclipdropbce" == true
-- `k = 4` with a THREE-DIGIT batch — the reverse shape of `acc8x64`, and the case where a parse
-- reading "the digits" rather than "the digits before the x" returns 4128 or 128 instead of 4.
#guard accK "emalambaccdp4x128wxclipdropbcebf16" == 4
#guard accK "emalambacc4x128wxclipdropbcebf16" == 4
#guard accK "emalambaccdp4x128wxclipdropbcebf16" != 128
#guard accK "emalambaccdp4x128wxclipdropbcebf16" != 4128
#guard nRegions "emalambaccdp4x128wxclipdropbcebf16" == 5
#guard emaRegion "emalambaccdp4x128wxclipdropbcebf16" == some 4
-- the shadow is the LAST region in every spelling, which is what lets `scoreCheckpoint` bound
-- the slice at `nRegions` without a second index.
#guard table.all (fun (v, _, _, _) =>
  match emaRegion v with | some i => i + 1 == nRegions v | none => true)
-- and `clip` in this bracketed placement must invent none of the four axes it is not
-- `k` SURVIVES THE DECAY MARKER TOO, and this is the one with digits in it. `wd001` appends a
-- second numeric run AFTER the batch, so if the parse ever became "the last digits" or "all the
-- digits" rather than "the digits between acc and x", these are what say so.
#guard accK "lambaccdp8x64wxclipbcewd001" == 8
#guard accK "lambacc8x64wxclipbcewd001" == 8
#guard accK "lambaccdp8x64wxclipbcewd001" != 1
#guard accK "lambaccdp8x64wxclipbcewd001" != 64
#guard accOn "lambaccdp8x64wxclipbcewd001" == true
#guard nRegions "lambaccdp8x64wxclipbcewd001" == 4
-- and `wd` must invent none of the five axes. The one worth running rather than reasoning
-- about: `wd001` ends in digits and begins with `w`, and `do` is the two-character marker that has
-- already collided once. `w`+`d` is not `d`+`o`, but that is the argument `rms`+`dp` ⊇ "sd" broke.
#guard cdOn  "lambaccdp8x64wxclipbcewd001" == false
#guard sdOn  "lambaccdp8x64wxclipbcewd001" == false
#guard rmsOn "lambaccdp8x64wxclipbcewd001" == false
#guard emaOn "lambaccdp8x64wxclipbcewd001" == false

#guard emaOn "lambaccdp8x64wxclipbce" == false
#guard rmsOn "lambaccdp8x64wxclipbce" == false
#guard sdOn  "lambaccdp8x64wxclipbce" == false
#guard cdOn  "lambaccdp8x64wxclipbce" == false
-- and the digits AFTER the `x` are the batch, never `k` — `acc2x128` is k = 2 at batch 128, not
-- k = 2128 and not k = 128. The `takeWhile` is what makes that true; this is the check that says so.
#guard accK "acc2x128" != 128
#guard accK "acc2x128" != 2128

-- LAMB against every CONCATENATION. Same question as `wx` and `clip`: can any pair of markers
-- spell it? No marker ends in `l`, `la` or `lam`, and none begins with `amb`, `mb` or `b` — but
-- "no marker begins with b" is exactly the reasoning `rms` ++ `dp` ⊇ "sd" falsified, so it is run.
#guard emaOn "lamb64" == false
#guard rmsOn "lamb64" == false
#guard sdOn  "lamb64" == false
#guard cdOn  "lamb64" == false
#guard accOn "lamb64" == false
#guard accOn "lambdp64" == false
-- and LAMB must not invent an axis in the DP spelling either, where `dp` trails the marker
#guard emaOn "lambdp64" == false
#guard cdOn  "lambdp64" == false

-- THE REGION ARITHMETIC ITSELF, and it is what `scoreCheckpoint` reads a checkpoint's size
-- against. `nRegions` is the one place `[θ|m|v]` becomes `[θ|m|v|·]`, so this pins that it agrees
-- with the two axes that cause it — the derived fact and its causes, rather than the derived fact
-- alone. The extra-region cases are exactly EMA ∪ accumulation, stated as a partition because a
-- count would not notice a spelling that lands in neither.
-- **A THREE-WAY PARTITION.** A two-way guard `nRegions v == (if e || accOn v then 4 else 3)` holds
-- of every spelling that carries at most one of the two axes and says nothing about the case that
-- carries both. The form below is a SUM over the two independent axes, so a new axis cannot hide
-- inside an `if`.
#guard table.all (fun (v, e, _, _) =>
  nRegions v == 3 + (if accOn v then 1 else 0) + (if e then 1 else 0))
-- and the scalar tail moves in lockstep: two slots per extra region, never one and never three.
#guard table.all (fun (v, _, _, _) => nScalars v == 3 + 2 * (nRegions v - 3))
-- …and all THREE buckets are actually populated, so the two guards above are not vacuously
-- true of a table that happens to contain no five-region spelling.
#guard table.any (fun (v, _, _, _) => nRegions v == 3)
#guard table.any (fun (v, _, _, _) => nRegions v == 4)
#guard table.any (fun (v, _, _, _) => nRegions v == 5)
#guard nRegions "lambaccdp8x64bce" == 4    -- the spelling a prefix test misses
#guard nRegions "adamdp128x4wxclipdrop" == 3
-- RSB-A2/A1 at 224, the outermost marker placement this table has. `k` must still
-- come back as 8 through TWO trailing markers carrying digits of their own — `wd001` then `bf16`.
#guard accK "lambaccdp8x64wxclipbcewd001bf16" == 8
#guard accK "lambacc8x64wxclipbcewd001bf16" == 8
#guard accK "lambaccdp8x64wxclipbcebf16" == 8
-- A3 at the reference's k = 4: a three-digit batch after the `x` must not reach `k`.
#guard accK "lambaccdp4x128wxclipbcebf16" == 4
#guard nRegions "lambaccdp4x128wxclipbcebf16" == 4
#guard nRegions "lambaccdp8x64wxclipbcewd001bf16" == 4
-- and the other direction: bf16 alone must not invent the fourth region.
#guard nRegions "momdp64bf16" == 3

#eval do
  IO.println "── variant predicates ──"
  for (v, e, r, s) in table do
    let regions := nRegions v
    let kNote := if accOn v then s!" k={accK v}" else ""
    IO.println s!"  {v} — ema={e} rms={r} drop={s} dropout={cdOn v} accum={accOn v}{kNote} \
→ {regions} blob regions"
  IO.println s!"✓ {table.length} variant spellings, 5 axes, no collision"

-- `evalTag`: an `eps<d…>` variant scores through the eval graph at its own ε, every other
-- spelling through `<slug>_fwd_eval` — run over the whole table as a partition.
#guard VerifiedVariant.evalTag "rmsdp64wxdols0eps0001bf16" == "_eps0001"
#guard VerifiedVariant.evalTag "emarmsdp64dropdowxeps0001bf16" == "_eps0001"
#guard table.all (fun (v, _, _, _) =>
  VerifiedVariant.evalTag v == (if v.contains "eps0001" then "_eps0001" else ""))
#guard VerifiedVariant.evalTag "emarmstfdp64wxdwdoeps0001bf16" == "_eps0001"
#guard VerifiedVariant.evalTag "emarmstfdp64dropdowneps0001bf16" == "_eps0001"
#guard (table.filter (fun (v, _, _, _) => v.contains "eps")).length == 4

-- THE `erf` MARKER, the exact GELU, against every concatenation in the table, as a partition:
-- it reads as exact on the spellings that carry it and on no other. `erf` is three characters no
-- other marker holds in order; `cliperf`, `droperf`, `dperf` and `8erf` are the meetings, and the
-- table runs them through the five layout predicates above.
private def erfSpellings : List String :=
  ["adamerf", "adamdperf", "emaerf", "emadperf", "adamwxerf", "adamwxcliperf", "adamdpwxcliperf",
   "adamwxclipdroperf", "adamdpwxclipdroperf", "adamwxclipdroperfbf16",
   "adamdpwxclipdroperfbf16", "emawxclipdroperfbf16", "emadpwxclipdroperfbf16",
   "adam128erf", "adamdp128x4erf", "ema128erf", "emadp128x4erf", "adam128wxerf",
   "adam128wxcliperf", "adamdp128x4wxcliperf", "adamdp128x4wxclipdroperf",
   "adamdp128x2wxclipdroperf", "adamdp256x2wxclipdroperf", "adam128wxclipdroperf",
   "adam128wxclipdroperfbf16", "adamdp128x4wxclipdroperfbf16", "emadp128x4wxclipdroperfbf16",
   "emaaccdp16xwxdroperfbf16", "emaaccdp16xcycwxdroperfbf16"]
#guard table.all (fun (v, _, _, _) => erfOn v == erfSpellings.contains v)
#guard erfSpellings.all (fun v => table.any (fun (t, _, _, _) => t == v))
-- The form adds no region, scalar or mask: an exact spelling packs as its tanh partner does.
#guard erfSpellings.all (fun v =>
  let t := v.replace "erf" ""
  nRegions v == nRegions t && nScalars v == nScalars t && emaRegion v == emaRegion t &&
  sdOn v == sdOn t && cdOn v == cdOn t && accOn v == accOn t && rmsOn v == rmsOn t)
-- ViT's pair variant: the marker follows the ε digits and `evalTag`-style digit reads stop at it.
#guard erfOn "emadp128x4wxclipdropeps0000001erfbf16" == true
#guard erfOn "emadp128x4wxclipdropeps0000001bf16" == false
#guard emaOn "emadp128x4wxclipdropeps0000001erfbf16" == true
#guard sdOn  "emadp128x4wxclipdropeps0000001erfbf16" == true
#guard cdOn  "emadp128x4wxclipdropeps0000001erfbf16" == false
#guard accOn "emadp128x4wxclipdropeps0000001erfbf16" == false
#guard nRegions "emadp128x4wxclipdropeps0000001erfbf16" == 4
#guard VerifiedVariant.evalTag "emadp128x4wxclipdropeps0000001erfbf16" == "_eps0000001"
-- The max-shifted attention softmax (2026-10-14): `smx` between the ε digits and `erf`. It is a
-- render choice like the GELU form — no region, scalar or mask — so every predicate reads the
-- `smx` spelling as it reads the one without it, and `evalTag`'s digit read stops at `s`.
#guard ["emadp256x4wxdropeps0000001smxerfbf16", "emadp256x4wxdropeps0000001smxbf16",
    "emaaccdp2x128x4wxdropeps0000001smxerfbf16", "emaaccdp2x128x4wxdropeps0000001smxbf16"].all (fun v =>
  let t := v.replace "smx" ""
  nRegions v == nRegions t && nScalars v == nScalars t && emaRegion v == emaRegion t &&
  sdOn v == sdOn t && cdOn v == cdOn t && accOn v == accOn t && rmsOn v == rmsOn t &&
  lambOn v == lambOn t && bceOn v == bceOn t && erfOn v == erfOn t && accK v == accK t &&
  VerifiedVariant.evalTag v == VerifiedVariant.evalTag t)
#guard erfOn "emadp256x4wxdropeps0000001smxerfbf16" == true
#guard erfOn "emadp256x4wxdropeps0000001smxbf16" == false
#guard VerifiedVariant.evalTag "emadp256x4wxdropeps0000001smxerfbf16" == "_eps0000001"
-- The f32 query/key path (2026-12-18): `qkf32` between `smx` and `erf`. A render choice like `smx`
-- — the same operands, regions, scalars and masks — so every predicate reads the `qkf32` spelling
-- as it reads the `smx` one beside it.
#guard ["emaaccdp2x128x4wxdropeps0000001smxqkf32erfbf16",
    "emaaccdp2x128x4wxdropeps0000001smxqkf32bf16"].all (fun v =>
  let t := v.replace "qkf32" ""
  nRegions v == nRegions t && nScalars v == nScalars t && emaRegion v == emaRegion t &&
  sdOn v == sdOn t && cdOn v == cdOn t && accOn v == accOn t && rmsOn v == rmsOn t &&
  lambOn v == lambOn t && bceOn v == bceOn t && erfOn v == erfOn t && accK v == accK t &&
  VerifiedVariant.evalTag v == VerifiedVariant.evalTag t)
#guard erfOn "emaaccdp2x128x4wxdropeps0000001smxqkf32erfbf16" == true
#guard erfOn "emaaccdp2x128x4wxdropeps0000001smxqkf32bf16" == false
-- `fwdStem`: the forward a variant with none of its own scores through.
#guard fwdStem "convnextin" "emadpwxclipdroperfbf16" == "convnextin_erf_fwd"
#guard fwdStem "convnextin" "emadpwxclipdropbf16" == "convnextin_fwd"
#guard fwdStem "vitin" "adam128erf" == "vitin_erf_fwd"
#guard fwdStem "resnet50in" "momdp64bf16" == "resnet50in_fwd"

-- THE GELU-FORM WORLD CHECK, run on the committed artifacts. For every ImageNet ViT / ConvNeXt
-- train step, at both forms, the forward the driver resolves (the variant's own, else `fwdStem`)
-- exists and `checkGeluWorld` accepts the pair. The three mixed readings it must refuse follow,
-- each pinned to its refusal by `#guard_msgs`.
#eval show IO Unit from do
  let dir := "verified_mlir"
  let mut pairs := 0
  let mut erfs := 0
  for slug in ["vitin", "vitsin", "vitbin", "convnextin", "convnextsin", "convnextbin"] do
    for e in ← System.FilePath.readDir dir do
      let f := e.fileName
      if f.startsWith (slug ++ "_") && f.endsWith "_train_step.mlir" then
        let variant := ((f.drop (slug.length + 1)).dropEnd "_train_step.mlir".length).toString
        let own := s!"{dir}/{slug}_{variant}_fwd.mlir"
        let fwd := if ← System.FilePath.pathExists own then own
                   else s!"{dir}/{fwdStem slug variant}.mlir"
        unless ← System.FilePath.pathExists fwd do
          throw <| IO.userError s!"{slug} {variant}: no forward at {fwd}"
        checkGeluWorld variant s!"{dir}/{f}" fwd
        pairs := pairs + 1
        if erfOn variant then erfs := erfs + 1
  -- 62 at each form since the two-card renders were dropped (2026-12-18: ConvNeXt-S/B `emaaccdp16x128…`,
  -- ViT-S `emadp512…smx…`, ViT-B `emaaccdp2x256…smx…`, four pairs); 66 with them and ViT-B's f32
  -- query/key render (`…smxqkf32…`, the same day); 65 before it, since ConvNeXt-S/B's once-per-cycle `cyc` renders
  -- (2026-11), after the 59 of ViT-S's and ViT-B's max-shifted-softmax pairs
  -- (`vit{s,b}in_…eps0000001smx{erf,}bf16`, 2026-10-14), after Ti's 57 (the same day), after ConvNeXt's official-batch pairs' 56 (2026-10-12), the ViT-S / ViT-B
  -- DeiT-recipe pairs' 53 (2026-10-11) and Ti's 51; a new ImageNet ViT / ConvNeXt render lands with
  -- its twin, so the two counts stay equal.
  unless pairs == 124 && erfs == 62 do
    throw <| IO.userError s!"{pairs} train steps paired ({erfs} erf, {pairs - erfs} tanh), expected 124 (62 at each form)"
  IO.println s!"✓ checkGeluWorld: {pairs} train steps ({erfs} erf, {pairs - erfs} tanh) score through a forward at their own form"

-- The three mixed pairs, each refused, and refused by the artifact that is wrong. (A Bool
-- `try … catch _ => true` counted ANY throw as the refusal; these pin which reading disagreed.)
-- An exact train step scored through the tanh forward:
/-- error: GELU-FORM MISMATCH — refusing to train or score a different net.
variant    emadpwxclipdroperfbf16 : `erf` marker, the exact GELU
forward    verified_mlir/convnextin_fwd.mlir : no exact GELU
An `…erf…` variant scores through `<slug>_<variant>_fwd.mlir` or `<slug>_erf_fwd.mlir`; any other through `<slug>_<variant>_fwd.mlir` or `<slug>_fwd.mlir`. -/
#guard_msgs in
#eval checkGeluWorld "emadpwxclipdroperfbf16"
  "verified_mlir/convnextin_emadpwxclipdroperfbf16_train_step.mlir" "verified_mlir/convnextin_fwd.mlir"
-- a tanh train step through the exact forward:
/-- error: GELU-FORM MISMATCH — refusing to train or score a different net.
variant    emadpwxclipdropbf16 : no `erf` marker, not the exact GELU
forward    verified_mlir/convnextin_erf_fwd.mlir : the exact GELU (chlo.erfc)
An `…erf…` variant scores through `<slug>_<variant>_fwd.mlir` or `<slug>_erf_fwd.mlir`; any other through `<slug>_<variant>_fwd.mlir` or `<slug>_fwd.mlir`. -/
#guard_msgs in
#eval checkGeluWorld "emadpwxclipdropbf16"
  "verified_mlir/convnextin_emadpwxclipdropbf16_train_step.mlir" "verified_mlir/convnextin_erf_fwd.mlir"
-- and an `erf` name on a tanh train step, refused at the TRAIN STEP before the (exact) forward:
/-- error: GELU-FORM MISMATCH — refusing to train or score a different net.
variant    emadpwxclipdroperfbf16 : `erf` marker, the exact GELU
train step verified_mlir/convnextin_emadpwxclipdropbf16_train_step.mlir : no exact GELU
An `…erf…` variant scores through `<slug>_<variant>_fwd.mlir` or `<slug>_erf_fwd.mlir`; any other through `<slug>_<variant>_fwd.mlir` or `<slug>_fwd.mlir`. -/
#guard_msgs in
#eval checkGeluWorld "emadpwxclipdroperfbf16"
  "verified_mlir/convnextin_emadpwxclipdropbf16_train_step.mlir" "verified_mlir/convnextin_erf_fwd.mlir"
