#!/usr/bin/env bash
# Regenerate verified_mlir/ — the canonical entry point.
#
# Until now nothing rebuilt verified_mlir/; two lakefile.lean comments described it in prose, and
# you had to know which `lake env lean tests/Test*.lean` to run. That is how the committed
# resnet34_train_step.mlir got silently clobbered by a second writer
# (planning/archive/xla_pjrt_handoff.md §2a).
#
# Two classes of writer, and the difference matters:
#
#   Proofs/Codegen/*.lean   `#eval` at ELABORATION time — `lake build <module>` writes the file.
#                           These are `pretty(provenGraph)`: the committed bytes ARE the
#                           certified render.
#   tests/Test*.lean        `#eval main` — `lake env lean <file>` writes the file (and runs
#                           iree-compile: .venv/bin or $PATH, and the run fails without it).
#                           These are hand-written string emitters: faithful per-op, NOT certified.
#
# Usage:
#   scripts/regen_verified_mlir.sh              # regenerate everything, then audit
#   scripts/regen_verified_mlir.sh proofs       # only the certified renders
#   scripts/regen_verified_mlir.sh tests        # only the hand-written renders
#   scripts/regen_verified_mlir.sh check        # write nothing; just run the writer audit
#
# ⚠ `check` runs TWO prefix audits, and the second is the one that matters: `check_fwd_prefix`
# pairs each forward with the SGD train step (which shares its renderer and therefore always
# matches), while `check_adam_prefix` pairs it with the ADAM train step — the artifact every quoted
# verified number is actually trained by. Only the second can see §3d(b).
#
# After regenerating, `git diff verified_mlir/` should be EMPTY. A non-empty diff means either
# you changed a renderer (intended) or two writers disagree (not intended) — see `check`.
set -euo pipefail
cd "$(dirname "$0")/.."

WHAT="${1:-all}"

# ── the writer audit: every artifact should have exactly one writer ──
# An artifact with two writers is a silent last-writer-wins race: `lake build` and
# `lake env lean tests/...` produce different bytes and neither warns.
check_writers() {
  echo "── verified_mlir/ writer audit ──"
  local tmp rc
  tmp="$(mktemp)"
  grep -rn 'IO.FS.writeFile "verified_mlir/' --include='*.lean' . \
    | awk -F'verified_mlir/' '{
        split($2, a, "\"");
        split($1, b, ":");
        print a[1] "\t" b[1] ":" b[2]
      }' | sed 's|^\./||; s|\t\./|\t|' | sort -u > "$tmp"

  local total dupes
  total="$(cut -f1 "$tmp" | sort -u | wc -l)"
  dupes="$(cut -f1 "$tmp" | uniq -d || true)"
  rc=0
  if [ -z "$dupes" ]; then
    echo "  OK — $total artifacts, one writer each"
  else
    echo "  ⚠ $(echo "$dupes" | wc -l) of $total artifacts have MORE THAN ONE writer:"
    while IFS= read -r art; do
      [ -z "$art" ] && continue
      echo "    $art"
      awk -F'\t' -v a="$art" '$1 == a { print "      " $2 }' "$tmp"
    done <<< "$dupes"
    rc=1
  fi
  rm -f "$tmp"
  return $rc
}

# ── ⭐⭐ the MANIFEST: verified_mlir/ must contain EXACTLY the certified corpus ──
# The official list is not a file anyone maintains — it is *derived*: an artifact belongs in
# `verified_mlir/` iff some `Proofs/Codegen/*.lean` writes it with a LITERAL
# `IO.FS.writeFile "verified_mlir/<name>"`. Anything else on disk is a build product or a
# leftover, and anything named by a writer but absent has not been regenerated.
#
# ⚠⚠ WHY THIS EXISTS (2026-08-03). The directory held **206** files and only 132 had a literal
# writer. The other 74 — `mlp_<d1>x<d2>_*`, `cnn_<d>_*`, `cifar8_bn_<d>_*` — were BUILD PRODUCTS of
# the width/batch sweeps, rendered from argv and trained on immediately, so every one was
# regenerated on the next invocation and **nothing ever loaded the committed copy**. They were
# checked in because their writers spelled the path with an interpolated slug
# (`s!"verified_mlir/{slug}_..."`) and landed in the corpus by default.
#
# ⚠ AND THE WRITER AUDIT ABOVE COULD NOT SEE THEM, BY CONSTRUCTION: it greps for a literal path, so
# an interpolated writer is invisible to it — including a *second* writer for an artifact that
# already has one, which is the exact race that audit exists to catch. Two renderers already carry
# comments saying "do not interpolate these paths" for this reason; the comments were right and
# nothing enforced them. This check does, from the other side: it audits the DIRECTORY rather than
# the writers, so it cannot be evaded by how a path is spelled.
#
# The sweeps now write to `.lake/build/` (`VerifiedNet.mlirDir`). If one ever points back here, this
# goes red on the next audit instead of silently repopulating the corpus.
check_manifest() {
  echo "── verified_mlir/ manifest (on disk == has a literal Proofs writer) ──"
  local tmp_disk tmp_writer rc
  tmp_disk="$(mktemp)"; tmp_writer="$(mktemp)"
  ls verified_mlir/*.mlir 2>/dev/null | sed 's|verified_mlir/||' | sort > "$tmp_disk"
  # ⚠ The `\.mlir"` suffix is REQUIRED and it is not decoration. Prose that quotes this pattern
  # counts as a writer otherwise: this gate's own docstring in `Verified/Train.lean` contains
  # `IO.FS.writeFile "verified_mlir/…"`, and the FIRST run of this check duly reported `…` as
  # "named by a writer but absent from disk". Two renderers carry the same shape of comment.
  # A good failure, though — the gate tripped on its own documentation, which is evidence it reads
  # the tree rather than a hand-maintained list.
  grep -rho 'IO.FS.writeFile "verified_mlir/[^"]*\.mlir"' --include='*.lean' . \
    | sed 's|.*verified_mlir/||; s|"$||' | sort -u > "$tmp_writer"
  rc=0
  local extra missing
  extra="$(comm -23 "$tmp_disk" "$tmp_writer")"
  missing="$(comm -13 "$tmp_disk" "$tmp_writer")"
  if [ -n "$extra" ]; then
    echo "  ⚠ $(echo "$extra" | wc -l) file(s) on disk with NO literal Proofs writer:"
    echo "$extra" | sed 's|^|      |'
    echo "    → either give it a literal writer in Proofs/Codegen, or write it to .lake/build"
    echo "      (VerifiedNet.mlirDir) if it is a build product."
    rc=1
  fi
  if [ -n "$missing" ]; then
    echo "  ⚠ $(echo "$missing" | wc -l) artifact(s) named by a writer but ABSENT from disk:"
    echo "$missing" | sed 's|^|      |'
    echo "    → run scripts/regen_verified_mlir.sh proofs"
    rc=1
  fi
  [ $rc -eq 0 ] && echo "  OK — $(wc -l < "$tmp_disk") artifacts, each with exactly one literal Proofs/Codegen writer"
  rm -f "$tmp_disk" "$tmp_writer"
  return $rc
}

# ── ⭐ the path/entry audit: an artifact's FILENAME must equal the function it declares ──
# The driver derives BOTH from one string: the path from `verified_mlir/{slug}_{variant}_train_step
# .mlir` (Verified/Train.lean:771) and the entry from `m.{slug}_{variant}_train_step` (:868). So the
# two spellings must coincide or the artifact is unreachable at EVERY value of LEAN_MLIR_VARIANT —
# one spelling finds the file and asks for an entry it does not contain, the other names the right
# entry at a path that does not exist.
#
# ⚠⚠ FOUND 2026-08-03 BY A `#guard`, NOT BY THIS: `efficientnetin_emarmsdrop64_train_step.mlir` declared
# `@efficientnetin_emarms64drop_train_step` (the batch suffix precedes the regulariser markers in
# `enetAdamVariant`, and the path was written by hand the other way round). It had been committed,
# prefix-audited and carried in the recipe matrix as a shipped ImageNet artifact, and it could not
# be loaded. It survived because every gate on it READS THE FILE; none of them opens it through the
# driver, and structural gates are blind to the name they were handed.
#
# This is handoff §0.8 finding 2 ("a bool-derived variant name cannot distinguish two renders …
# an entry disagreeing with its own path") recurring on the axis that finding did not check — there
# the ENTRY had drifted, here the FILENAME had. The general form: when one string derives two
# artifacts, audit that they agree; do not audit either one alone.
check_entry_names() {
  echo "── artifact path == declared entry ──"
  python3 - <<'PY'
import re, sys
from pathlib import Path
bad = []
n = 0
# Deliberate carve-outs, each a render that is NOT loaded by the variant path and says so:
#   cifar8_adam256      — a batch-256 render of the cifar8 adam graph, loaded by the DP split
#                         identity harness by explicit path, never by variant.
# ⚠ Anything added here must be a render nothing resolves by `{slug}_{variant}`. If in doubt it is
# not a carve-out — the whole point of this check is that the failure it catches is silent.
# ⭐ `mobilenetv2_reduced_train_step` left this set on 2026-09-06: 4c leg 2 retired
#   `MobileNetV2Render.lean` and the demo artifact it wrote.
EXEMPT = {"cifar8_adam256_train_step"}
for f in sorted(Path("verified_mlir").glob("*.mlir")):
    base = f.stem
    if base in EXEMPT:
        continue
    m = re.search(r"func\.func @([A-Za-z0-9_]+)", f.read_text())
    n += 1
    if not m:
        bad.append((base, "<no func.func>"))
    elif m.group(1) != base:
        bad.append((base, m.group(1)))
for base, entry in bad:
    print(f"  MISMATCH — {base}.mlir declares @{entry}")
    print(f"             the driver cannot load this at any LEAN_MLIR_VARIANT")
if bad:
    sys.exit(1)
print(f"  OK — all {n} audited artifacts declare the entry their filename names")
PY
}

# ── ⛔ THE PAIRING THE CHECK ABOVE NEVER FORMED: forward vs the ADAM train step ──
# `check_fwd_prefix` pairs `<net>_fwd` with `<net>_train_step` — the SGD one. For the five original
# nets both came out of the SAME per-example renderer, so that pairing matches by construction and
# reports OK. It never pairs a forward with the **Adam** train step, which is the artifact every
# quoted verified number is actually trained by. So the audit went green for a year while
# `mobilenetv2_fwd` (per-example BN) sat next to `mobilenetv2_adam_train_step` (batch BN) —
# different functions, same net name (planning/archive/mnv4_verified.md §3d(b)).
#
# ⚠ The check is not FALSE. It is just not about the artifact anyone trains on. That is the lesson
# worth keeping: when a guard goes green, check WHAT PAIRING IT FORMED.
#
# Measured 2026-08-10: 4 of the 7 pairs already held, so this was real new coverage and not just a
# list of known failures. R50 was then CLOSED the same day by rendering `resnet50_fwd` from
# `r50FwdChainB` — the traversal the train step differentiates — taking it to 5 paired, 2 split.
# The 2 that remain are recorded below and are non-fatal; a divergence NOT on that list fails.
check_adam_prefix() {
  echo "── forward ⊂ ADAM train-step prefix check (§3d(b)) ──"
  python3 - <<'PY_INNER'
import sys

PAIRS = [("resnet34_fwd.mlir",     "resnet34_adam_train_step.mlir"),
         # The batch-statistics cifar8 BN net: one chain, three optimizers, so the same forward
         # is a prefix of the AdamW step too (check_fwd_prefix pairs it with the SGD one).
         ("cifar8wb_bbn_fwd.mlir", "cifar8wb_bbn_adam_train_step.mlir"),
         ("resnet50_fwd.mlir",     "resnet50_adam_train_step.mlir"),
         ("mobilenetv2_fwd.mlir",  "mobilenetv2_adam_train_step.mlir"),
         ("efficientnet_fwd.mlir", "efficientnet_adam_train_step.mlir"),
         ("convnext_fwd.mlir",     "convnext_adam_train_step.mlir"),
         ("vit_fwd.mlir",          "vit_adam_train_step.mlir"),
         ("mnv4_fwd.mlir",         "mnv4_adam_train_step.mlir"),
         # ── ⭐ THE IMAGENET TIER, added 2026-09-06 ──────────────────────────────────────────
         # This list held only the Imagenette names for a year, and that gap was NOT hypothetical:
         # `resnet34in_fwd` (4c leg 1) and `mobilenetv2in_fwd` (leg 2) were each split exactly as
         # their Imagenette twins were, and BOTH were moved by hand because no audit could see
         # them. These are the artifacts the ImageNet accuracies come from, so this is where the
         # check is most load-bearing.
         #
         # ⛔ The BATCH-BN forwards pair with a SINGLE-DEVICE step, never a data-parallel one. Until
         # 2026-09-21 they took the DP variant ("the artifact the quoted number is trained by"),
         # which was right while DP BatchNorm was per-replica: the DP forward was the same text.
         # Since `planning/global_bn_verified.md` §3.3–3.4 every BN net's DP render is SYNC-BN — its
         # BN sites are `bnBatchMeanB → all_reduce → bnBatchVarAtB → … → bnSyncF`, not `bnBatchF` —
         # so no DP train step has this forward as a text prefix, and MNv2's and B0's pairs sat red
         # here from cad811ac until the R50/MNv4 swap found them. The DP forward is tied to this one
         # by `*FwdGraphSync_full_shard` (each replica computes its shard of it at the global batch)
         # and by `imagenet-syncbn-check`'s FORMULATION column, not by text. ConvNeXt's DP pairs
         # below stay DP: LayerNorm, no collective in the forward.
         ("resnet34in_fwd.mlir",            "resnet34in_mom256_train_step.mlir"),
         ("resnet50in_fwd.mlir",            "resnet50in_mom256_train_step.mlir"),
         ("resnet50in160_fwd.mlir",         "resnet50in160_lambacc8x64bce_train_step.mlir"),
         ("mobilenetv2in_fwd.mlir",         "mobilenetv2in_rms64_train_step.mlir"),
         ("efficientnetin_fwd.mlir",        "efficientnetin_emarms64_train_step.mlir"),
         # ⚠ `efficientnetin_drop_fwd` has NO data-parallel peer to prefer — `emarms64drop` is the
         # only match — which is why the completeness check below caught it when this list was
         # first written from the DP artifacts alone.
         ("efficientnetin_drop_fwd.mlir",   "efficientnetin_emarms64drop_train_step.mlir"),
         ("efficientnetin_dropdo_fwd.mlir", "efficientnetin_emarms64dropdo_train_step.mlir"),
         ("convnextin_fwd.mlir",            "convnextin_adamdp_train_step.mlir"),
         ("convnextin_drop_fwd.mlir",       "convnextin_adamdpwxclipdrop_train_step.mlir"),
         ("convnextsin_drop_fwd.mlir",      "convnextsin_adamdpwxclipdrop_train_step.mlir"),
         ("convnextbin_drop_fwd.mlir",      "convnextbin_adamdpwxclipdrop_train_step.mlir"),
         ("vitin_drop_fwd.mlir",            "vitin_adamwxclipdrop_train_step.mlir"),
         ("mnv4in_fwd.mlir",                "mnv4in_adam64_train_step.mlir")]

# ── the ImageNet forwards that are deliberately NOT paired, and why ──
# ⭐ These are NOT splits. Each is a forward rendered at a (batch, drop) configuration for which no
#   train step exists, so there is nothing to be a prefix OF — measured 2026-09-06, and every one
#   of the six diverges at a `broadcast_in_dim %dp0` drop site or at the batch dimension of the
#   first op, never at a BatchNorm or a convolution. Where a net ships both a drop-free and a
#   drop-bearing forward, the drop-bearing one IS paired above.
# ⚠ The point of naming them is that the omission stops being silent: `check_completeness` below
#   fails if an ImageNet forward is in neither this dict nor PAIRS, so a new one cannot be added
#   without a decision.
NO_PARTNER = {
  "mnv4in256_fwd.mlir":    "the paper tier's drop-free training-mode forward at B=64 (2026-10-12); both "
                           "mnv4in256 train steps carry drop + do at B=128",
  "convnextsin_fwd.mlir":  "drop-free at B=64; every convnextsin train step carries drop "
                           "(convnextsin_drop_fwd is the paired one)",
  "convnextbin_fwd.mlir":  "drop-free at B=64; every convnextbin train step carries drop "
                           "(convnextbin_drop_fwd is the paired one)",
  "vitin_fwd.mlir":        "drop-free at B=256; the only B=256 vitin step "
                           "(adamdp256x2wxclipdrop) carries drop",
  "vitsin_fwd.mlir":       "B=32 and drop-free; every vitsin train step is drop at B=128",
  "vitsin_drop_fwd.mlir":  "B=32; every vitsin train step is B=128",
  "vitbin_fwd.mlir":       "drop-free at B=32; every vitbin train step is drop at B=128",
  "vitin_emadp128x4wxclipdropeps0000001bf16_fwd.mlir":
                           "the LN-ε-1e-6 eval forward: drop-free f32 at B=256, vitin_fwd.mlir's "
                           "geometry at DeiT's ε; its only step is bf16 drop at B=128",
  "vitin_emadp256x4wxdropeps0000001bf16_fwd.mlir":
                           "DeiT's-batch eval forward (2026-10-11): drop-free f32 at B=256 at DeiT's ε; "
                           "its only step is the no-clip bf16 drop at 4 x 256",
  "vitin_emadp256x4wxdropeps0000001erfbf16_fwd.mlir":
                           "the same at the exact GELU; its only step is the no-clip bf16 drop at 4 x 256",
  "vitin_emadp256x4wxdropeps0000001smxbf16_fwd.mlir":
                           "the DeiT's-batch eval forward with the attention softmax max-shifted "
                           "(2026-10-14): drop-free f32 at B=256; its only step is the smx bf16 drop at 4 x 256",
  "vitin_emadp256x4wxdropeps0000001smxerfbf16_fwd.mlir":
                           "the same at the exact GELU; its only step is the smx bf16 drop at 4 x 256",
  "vitsin_emadp256x4wxdropeps0000001bf16_fwd.mlir":
                           "ViT-S's DeiT's-batch eval forward (2026-10-11): drop-free f32 at B=256 at DeiT's "
                           "ε; its only step is the no-clip bf16 drop at 4 x 256",
  "vitsin_emadp256x4wxdropeps0000001erfbf16_fwd.mlir":
                           "the same at the exact GELU; its only step is the no-clip bf16 drop at 4 x 256",
  "vitbin_emaaccdp2x128x4wxdropeps0000001bf16_fwd.mlir":
                           "ViT-B's DeiT's-batch eval forward (2026-10-11): drop-free f32 at B=32, "
                           "vitbin_fwd.mlir's geometry at DeiT's ε; its only step is the no-clip bf16 "
                           "drop accumulated 2 x at 4 x 128",
  "vitbin_emaaccdp2x128x4wxdropeps0000001erfbf16_fwd.mlir":
                           "the same at the exact GELU; its only step is the no-clip bf16 drop "
                           "accumulated 2 x at 4 x 128",
  "vitsin_emadp256x4wxdropeps0000001smxbf16_fwd.mlir":
                           "ViT-S's DeiT's-batch eval forward with the attention softmax max-shifted "
                           "(2026-10-14): drop-free f32 at B=256; its only step is the smx bf16 drop at 4 x 256",
  "vitsin_emadp256x4wxdropeps0000001smxerfbf16_fwd.mlir":
                           "the same at the exact GELU; its only step is the smx bf16 drop at 4 x 256",
  "vitbin_emaaccdp2x128x4wxdropeps0000001smxbf16_fwd.mlir":
                           "ViT-B's DeiT's-batch eval forward with the attention softmax max-shifted "
                           "(2026-10-14): drop-free f32 at B=32; its only step is the smx bf16 drop "
                           "accumulated 2 x at 4 x 128",
  "vitbin_emaaccdp2x128x4wxdropeps0000001smxerfbf16_fwd.mlir":
                           "the same at the exact GELU; its only step is the smx bf16 drop "
                           "accumulated 2 x at 4 x 128",
  "vitbin_emaaccdp2x128x4wxdropeps0000001smxqkf32bf16_fwd.mlir":
                           "ViT-B's DeiT's-batch eval forward for the f32 query/key render (2026-12-18): "
                           "the smx forward under this name, drop-free f32 at B=32; its only step is the "
                           "smx qkf32 bf16 drop accumulated 2 x at 4 x 128",
  "vitbin_emaaccdp2x128x4wxdropeps0000001smxqkf32erfbf16_fwd.mlir":
                           "the same at the exact GELU; its only step is the smx qkf32 bf16 drop "
                           "accumulated 2 x at 4 x 128",
  "vitsin_emadp512wxdropeps0000001smxbf16_fwd.mlir":
                           "ViT-S's two-card eval forward with the attention softmax max-shifted: drop-free "
                           "f32 at B=256; its only step is the smx bf16 drop at 2 x 512",
  "vitsin_emadp512wxdropeps0000001smxerfbf16_fwd.mlir":
                           "the same at the exact GELU; its only step is the smx bf16 drop at 2 x 512",
  "vitbin_emaaccdp2x256wxdropeps0000001smxbf16_fwd.mlir":
                           "ViT-B's two-card eval forward with the attention softmax max-shifted: drop-free "
                           "f32 at B=32; its only step is the smx bf16 drop accumulated 2 x at 2 x 256",
  "vitbin_emaaccdp2x256wxdropeps0000001smxerfbf16_fwd.mlir":
                           "the same at the exact GELU; its only step is the smx bf16 drop "
                           "accumulated 2 x at 2 x 256",
  "vitsin_emadp128x4wxclipdropeps0000001bf16_fwd.mlir":
                           "the LN-ε-1e-6 eval forward: drop-free f32 at B=32, vitsin_fwd.mlir's "
                           "geometry at DeiT's ε; its only step is bf16 drop at B=128",
  "vitbin_emadp128x4wxclipdropeps0000001bf16_fwd.mlir":
                           "the LN-ε-1e-6 eval forward: drop-free f32 at B=32, vitbin_fwd.mlir's "
                           "geometry at DeiT's ε; its only step is bf16 drop at B=128",
}


# ── the exact-GELU twins ──
# Every ImageNet ViT / ConvNeXt artifact exists at both forms of the GELU, the exact one under the
# name with `erf` closing the variant, before `bf16` (`geluMarker`). A twin pairs, or has no
# partner, exactly as its tanh render does, so its row is derived here rather than written twice.
import re as _re
GELU_SLUGS = ("vitin", "vitsin", "vitbin", "convnextin", "convnextsin", "convnextbin")
def erf_twin(f):
    slug, rest = f.split("_", 1)
    v, kind = _re.fullmatch(r"(?:(.*)_)?(fwd|train_step)\.mlir", rest).groups()
    v = v or ""
    v = v[:-4] + "erfbf16" if v.endswith("bf16") else v + "erf"
    return f"{slug}_{v}_{kind}.mlir"
PAIRS += [(erf_twin(f), erf_twin(t)) for f, t in PAIRS if f.startswith(GELU_SLUGS)]
NO_PARTNER.update({erf_twin(f): why + " (this is its exact-GELU twin)"
                   for f, why in list(NO_PARTNER.items()) if f.startswith(GELU_SLUGS)})

# ── the ratchet. May SHRINK, never grow: a new entry means a forward and the graph that trains it
#    drifted apart with this audit green, which is the exact failure §3d(b) is about.
#    ⚠ NONE of these make a quoted number wrong — traced (§3d(c)) and re-confirmed 2026-08-10 for
#    all three: the driver compiles `<net>_fwd` unconditionally but scores through
#    `<net>_fwd_eval` (`Verified/Train.lean:1617`, `useRunning = hasBn && !batchStatEval`), and the
#    run logs say so outright. The per-example artifact is compiled and never invoked. But that is
#    a runtime `if`, not an invariant — and `LEAN_MLIR_EVAL_BATCHSTATS=1` routes eval straight
#    through the divergent artifact, which is then a different ARCHITECTURE, not just different
#    statistics.
# ⭐⭐ **THE RATCHET IS EMPTY** as of 2026-09-06. `resnet34_fwd.mlir` left it with 4c leg 1 and
#   `mobilenetv2_fwd.mlir` with leg 2 (`planning/archive/renderer_convergence.md`): both nets retired their
#   per-example renderer and now render every forward from the batched traversal their train steps
#   differentiate. Every one of the seven pairs below holds. Keep the dict — an entry appearing
#   again is the §3d(b) failure recurring, and it must be argued for, not added.
KNOWN_SPLIT = {}

def body(lines, what):
    for i, l in enumerate(lines):
        if l.strip().startswith("%v0 = "):
            return lines[i:]
    raise ValueError(f"{what}: no `%v0 = ` line — not a pretty(AST) render?")

rc, ok, known, resolved = 0, 0, 0, []
for fwd, ts in PAIRS:
    try:
        fl = open(f"verified_mlir/{fwd}").read().split("\n")
        tl = open(f"verified_mlir/{ts}").read().split("\n")
    except FileNotFoundError:
        print(f"  SKIP {fwd} / {ts}: not rendered"); continue
    fb = body(fl, fwd)
    fb = fb[: next(i for i, l in enumerate(fb) if l.strip().startswith("return"))]
    tb = body(tl, ts)[: len(fb)]
    if fb == tb:
        ok += 1
        if fwd in KNOWN_SPLIT:
            resolved.append(fwd)
            print(f"  ✓ RESOLVED — {fwd} is now a {len(fb)}-line prefix of {ts}")
            print(f"      drop it from KNOWN_SPLIT in this script; the list may shrink, never grow")
        else:
            print(f"  OK — {fwd} is a byte-identical {len(fb)}-line prefix of {ts}")
    elif fwd in KNOWN_SPLIT:
        known += 1
        bad = next((i for i, (a, b) in enumerate(zip(fb, tb)) if a != b), len(fb))
        print(f"  ⚠ KNOWN SPLIT — {fwd} diverges from {ts} at body line {bad}")
        print(f"      {KNOWN_SPLIT[fwd]}")
    else:
        bad = next((i for i, (a, b) in enumerate(zip(fb, tb)) if a != b), len(fb))
        print(f"  ✗ {fwd} DIVERGES from {ts} at body line {bad}  — NOT a known split")
        print(f"      fwd: {fb[bad][:110] if bad < len(fb) else '<eof>'}")
        print(f"      ts : {tb[bad][:110] if bad < len(tb) else '<eof>'}")
        print(f"      the net that scores is not the net that trains. Fix it, or — only if the")
        print(f"      split is deliberate — add it to KNOWN_SPLIT with the reason.")
        rc = 1
print(f"  {ok} paired, {known} known-split, {len(PAIRS) - ok - known} unaccounted")

# ── completeness: every ImageNet forward is classified ──
# The gap this closes is the one that hid `resnet34in_fwd` and `mobilenetv2in_fwd`: a forward that
# appears in NEITHER list is invisible to both prefix audits, and nothing else in the repo pairs a
# forward with the graph that trains it.
import os, re
seen = {f for f, _ in PAIRS} | set(NO_PARTNER)
onDisk = {f for f in os.listdir("verified_mlir")
          if re.match(r"^[a-z0-9]*in[0-9]*_(?:[a-z0-9]+_)?fwd\.mlir$", f)}
missing = sorted(onDisk - seen)
stale = sorted(f for f in seen if f.endswith("fwd.mlir")
               and re.match(r"^[a-z0-9]*in[0-9]*_", f) and f not in onDisk)
if missing:
    print(f"  ✗ {len(missing)} ImageNet forward(s) in NEITHER PAIRS nor NO_PARTNER:")
    for f in missing:
        print(f"      {f}")
    print(f"      add each to PAIRS with the train step it is a prefix of, or to NO_PARTNER with")
    print(f"      the reason no such train step exists. An unclassified forward is not audited.")
    rc = 1
if stale:
    print(f"  ⚠ {len(stale)} classified ImageNet forward(s) no longer on disk: {', '.join(stale)}")
if not missing:
    noPartner = len(set(NO_PARTNER) & onDisk)
    print(f"  OK — all {len(onDisk)} ImageNet forwards classified "
          f"({len(onDisk) - noPartner} paired, {noPartner} no-partner: "
          f"no train step exists at their batch/drop configuration)")
sys.exit(rc)
PY_INNER
}

# ── the train/eval tie: the eval forward must BE the forward the trainer differentiates ──
# A train step is (forward ++ backward), so a correctly-paired forward artifact is a byte-prefix
# of its train-step artifact. This is what caught the ResNet-34 BN skew: the committed
# resnet34_fwd.mlir normalised over the batch (reduce [0,2,3], n = B·H·W) while the certified
# resnet34_train_step.mlir normalises per example (reduce [2,3], n = H·W) — the SGD trainer was
# evaluating a different function than it trained. Only listed for nets whose forward AND train
# step both come from Proofs/Codegen; a hand-written forward has no reason to match textually.
check_fwd_prefix() {
  echo "── forward ⊂ train-step prefix check ──"
  python3 - <<'PY'
import sys
# Every net whose forward AND train step come from Proofs/Codegen. All five were hand-written
# until 2026-07-28; mobilenetv2_fwd was the second artifact this check would have caught —
# it rendered BATCH BN against a PER-EXAMPLE train step (measured: logits rel 1.86).
# ConvNeXt has no _fwd_eval and must not grow one: LayerNorm ⇒ train == eval.
# ⭐ ResNet-34's partner is `resnet34_sgd_train_step` since 2026-09-06 (4c leg 1): the SGD-inline
# per-example `resnet34_train_step.mlir` is retired with its renderer, and the batched SGD step is
# what chapter 5's optimizer ladder runs. Both this pairing and `check_adam_prefix`'s now hold,
# which is exactly what "one chain per net" buys — the same forward is a prefix of BOTH.
PAIRS = [("resnet34_fwd.mlir",     "resnet34_sgd_train_step.mlir"),
         # The cifar8 BN net at BATCH statistics (2026-10-19, planning/cifar-batch-bn-rerender.md):
         # `cifar8wb_bbn_fwd` is `cifar8BbnFwdChainB` and a return, the chain every
         # `cifar8wb_bbn_*_train_step` differentiates — the first cifar8 artifact with a running-stat
         # eval forward, so the first whose training forward has something to drift from. The
         # per-image cifar8 forwards are per-example renders of a different world and stay unpaired.
         ("cifar8wb_bbn_fwd.mlir", "cifar8wb_bbn_sgd_train_step.mlir"),
         ("convnext_fwd.mlir",     "convnext_train_step.mlir"),
         ("efficientnet_fwd.mlir", "efficientnet_train_step.mlir"),
         # ⛔ MobileNetV2 has NO entry here since 2026-09-06 (4c leg 2). Its partner was the
         # per-example `mobilenetv2_train_step.mlir`, retired with its renderer, and unlike
         # ResNet-34 this net ships no batched SGD step to re-pair with — it renders
         # AdamW/RMSProp only. The coverage is not lost: `check_adam_prefix` forms exactly the
         # pairing this one would, against `mobilenetv2_adam_train_step.mlir`.
         # Stochastic depth (planning/archive/stochastic_depth.md). The SD variant gets its OWN pair
         # rather than reusing efficientnet_fwd, which is the whole point of §3's design: the drop
         # sites are emitted in the forward too (at an all-ones scale, exactly the identity), so
         # the SD train step keeps a prefix partner instead of the audit quietly not covering it.
         ("efficientnet_drop_fwd.mlir", "efficientnet_adamdrop_train_step.mlir"),
         ("efficientnetin_drop_fwd.mlir",       "efficientnetin_emarms64drop_train_step.mlir"),
         # Classifier dropout (recipe_gaps.md gap C, 2026-08-03). Same design as the SD pair and for
         # the same reason: the dropout site is emitted in the forward too, at the driver's all-ones
         # mask (exactly the identity — 1*x = x in IEEE), so the dropout variants keep a prefix
         # partner. `efficientnetin_dropdo_fwd` carries BOTH mask families, which is what pairs it with the
         # full-reference-recipe train step.
         ("efficientnet_do_fwd.mlir", "efficientnet_adamdo_train_step.mlir"),
         ("efficientnetin_dropdo_fwd.mlir",   "efficientnetin_emarms64dropdo_train_step.mlir"),
         # ConvNeXt's SD pair, on the BATCHED chain (ConvNeXtRenderB) — where a per-example mask is
         # expressible at all. ⭐ Since 4c leg 3 (2026-09-07) that chain writes EVERY ConvNeXt
         # artifact but `convnext_train_step` (the SGD-inline step, still per-example because the
         # batched traversal has no fused-SGD arm). So the `convnext_fwd`/`convnext_train_step` pair
         # above is now CROSS-chain, and it holds because the two chains' forwards are byte-identical;
         # they differ on 78 conv-VJP lines (commuting transpose/reverse), all in the BACKWARD.
         ("convnext_drop_fwd.mlir", "convnext_adamdrop_train_step.mlir"),
         ("convnextin_drop_fwd.mlir",    "convnextin_adamwxclipdrop_train_step.mlir"),
         # ConvNeXt-S (planning/archive/vit_convnext_sb_scaleup.md). ⚠ A NEW SIZE NEEDS ITS OWN ROW: this
         # list is by artifact NAME, so a net added by widening/deepening a parameterised renderer
         # gets no coverage from its Tiny peer's row. The S pair is what would catch a depth
         # parameter reaching the traversal but not the signature — the emitted forward and the
         # emitted train step would then disagree on where the body starts.
         ("convnextsin_drop_fwd.mlir",   "convnextsin_adamwxclipdrop_train_step.mlir"),
         ("convnextbin_drop_fwd.mlir",   "convnextbin_adamwxclipdrop_train_step.mlir"),
         # ViT's SD pair, on the batched chain (ViTRenderB). ⭐ Since 4c leg 4 (2026-09-07) that is
         # the ONLY ViT chain that writes an artifact bar the SGD-inline vit_train_step: the
         # nineteen drop-free renders moved here after measuring all nineteen byte-identical off
         # this traversal, so these rows and the drop-free ones are one renderer, two flags.
         ("vit_drop_fwd.mlir",   "vit_adamdrop_train_step.mlir"),
         ("vitin_drop_fwd.mlir", "vitin_adamwxclipdrop_train_step.mlir")]
         # ⚠⚠ **`vitsin_drop_fwd` HAS NO ROW AND CANNOT GET ONE**, found 2026-08-14 while adding
         # ConvNeXt-S's. It is rendered at `vbB = 32` while ViT-S's only train step is at 128, so
         # the two disagree on line 0 of the body (`tensor<32x150528>` vs `tensor<128x150528>`) —
         # a BATCH difference, not a semantic one. The prefix gate is byte-exact by construction,
         # so it cannot span a batch, and ViT-S has no bs-32 train step to pair with because it
         # renders only the 4×128 DP variant. ConvNeXt-S is unaffected: `cBS` is 32 on both sides.
         # ▶ The fix is a bs-32 ViT-S train step (or a bs-128 SD forward), not an entry here.

# ── the exact-GELU twins ──
# Every ImageNet ViT / ConvNeXt artifact exists at both forms of the GELU, the exact one under the
# name with `erf` closing the variant, before `bf16` (`geluMarker`). A twin pairs, or has no
# partner, exactly as its tanh render does, so its row is derived here rather than written twice.
import re as _re
GELU_SLUGS = ("vitin", "vitsin", "vitbin", "convnextin", "convnextsin", "convnextbin")
def erf_twin(f):
    slug, rest = f.split("_", 1)
    v, kind = _re.fullmatch(r"(?:(.*)_)?(fwd|train_step)\.mlir", rest).groups()
    v = v or ""
    v = v[:-4] + "erfbf16" if v.endswith("bf16") else v + "erf"
    return f"{slug}_{v}_{kind}.mlir"
PAIRS += [(erf_twin(f), erf_twin(t)) for f, t in PAIRS if f.startswith(GELU_SLUGS)]

def body(lines, what):
    """The pretty(AST) body: everything from the first `%v0 = ` definition on.

    Skipping a fixed line count instead (as this did) only worked for ResNet-34: ConvNeXt's train
    step emits two header constants the forward does not need, so the two bodies start at different
    offsets. Anchoring on `%v0` is what makes the check net-independent — every `pretty` render
    starts its AST body there."""
    for i, l in enumerate(lines):
        if l.strip().startswith("%v0 = "):
            return lines[i:]
    raise ValueError(f"{what}: no `%v0 = ` line — not a pretty(AST) render?")

rc = 0
for fwd, ts in PAIRS:
    try:
        fl = open(f"verified_mlir/{fwd}").read().split("\n")
        tl = open(f"verified_mlir/{ts}").read().split("\n")
    except FileNotFoundError as e:
        print(f"  SKIP {fwd}: {e}"); continue
    fb = body(fl, fwd)
    fb = fb[: next(i for i, l in enumerate(fb) if l.strip().startswith("return"))]
    tb = body(tl, ts)[: len(fb)]
    if fb == tb:
        print(f"  OK — {fwd} is a byte-identical {len(fb)}-line prefix of {ts}")
    else:
        bad = next((i for i, (a, b) in enumerate(zip(fb, tb)) if a != b), len(fb))
        print(f"  ✗ {fwd} DIVERGES from {ts} at body line {bad}")
        print(f"      fwd: {fb[bad][:110] if bad < len(fb) else '<eof>'}")
        print(f"      ts : {tb[bad][:110] if bad < len(tb) else '<eof>'}")
        rc = 1
sys.exit(rc)
PY
}

# ── the silent-emit-failure audit ──
# `emitTok` ends in a catch-all that emits `// MALFORMED token stream`, and the batched
# tags fall back to `// ... render TODO`. Both are COMMENTS: a missing emit case does not
# fail the Lean build, does not fail iree-compile (the op is simply absent), and shows up
# only as a wrong numeric result much later. Adding an SHlo op without its `emitTok` case
# is the documented way to hit this, so it is checked here rather than remembered.
check_no_malformed() {
  echo "── silent-emit audit (MALFORMED / render TODO) ──"
  local hits
  hits="$(grep -rln 'MALFORMED\|render TODO' verified_mlir/ 2>/dev/null || true)"
  if [ -n "$hits" ]; then
    echo "  ✖ emit fell through to a catch-all in:"
    echo "$hits" | sed 's/^/      /'
    return 1
  fi
  echo "  OK — no artifact contains a catch-all emit marker"
  return 0
}

# ── the empty-SSA-slot audit ──
# A renderer that gates an op (`if convBias then pretty … else pure ("", "")`) but NOT the
# name list it feeds emits the empty string as an operand or a return value: `return %a, , %b`,
# `stablehlo.multiply %v5793,  :`. Both are malformed text the LOWERER rejects, so nothing in
# Lean catches them — and an arity `#guard` does not either, because the list keeps its full
# length. Hit twice on the mnv2/enet conv-bias drop (§2m): once in the AdamW tail, once in the
# SGD return list, where it rendered 210 names against 160 types.
check_no_empty_slot() {
  echo "── empty-SSA-slot audit (a gated op whose name list was not gated) ──"
  local hits
  hits="$(grep -rlE '(, ,|,  +[:=])|= [a-z_.]+ +,' verified_mlir/ 2>/dev/null || true)"
  if [ -n "$hits" ]; then
    echo "  ✖ an emitted operand or return slot is EMPTY in:"
    echo "$hits" | sed 's/^/      /'
    return 1
  fi
  echo "  OK — no artifact has an empty operand or return slot"
  return 0
}

# ── the zero-bias prelude audit ──
# A `convBias := false` render binds every dropped conv bias to a `%zb<c>` constant emitted by
# `zeroBiasPrelude`. Wire the operand (`biasName`) and forget the prelude and the artifact uses
# an SSA name nothing defines — `iree-compile`/XLA say "use of undeclared SSA value name" and
# nothing before them says anything. Measured 2026-07-31: all FOUR EfficientNet renders were in
# exactly that state (15 widths used, 0 declared). Vacuous while the committed bytes carry biases;
# it goes live the moment a net is swapped, which is when it is needed.
check_zero_bias_decls() {
  echo "── zero-bias prelude audit (%zb used but not declared) ──"
  python3 - <<'PY'
import re, sys, glob, os
rc = 0
for p in sorted(glob.glob("verified_mlir/*.mlir")):
    src = open(p).read()
    used = set(re.findall(r"%zb\d+", src))
    if not used: continue
    decl = set(re.findall(r"(%zb\d+) = stablehlo\.constant", src))
    miss = sorted(used - decl, key=lambda s: int(s[3:]))
    if miss:
        print(f"  ✖ {os.path.basename(p)}: {len(miss)} undeclared — {' '.join(miss)}")
        rc = 1
if rc == 0: print("  OK — every %zb an artifact uses is declared by its prelude")
sys.exit(rc)
PY
}

# ── the batch / loss-divisor audit ──
# ⛔ THE DEFECT: the per-replica batch decides the SHAPES and the loss-gradient batch divisor is a
# SEPARATE spelling of the same fact. Move one without the other and a 64-row cotangent gets
# divided by 32.0 — every gradient exactly 2x too large, well-typed, no shape error (the divisor is
# a scalar broadcast), and nothing fails. It reads as a 2x learning rate. Found 2026-09-17 on
# ConvNeXt's batch-64 rescope; the fleet was otherwise clean.
# ⚠ Its own control lives in the script (`--control`) and is run here, because a gate nobody has
# seen fail is not a gate.
check_batch_divisor() {
  echo "── batch / loss-divisor audit (the batch spelled twice) ──"
  local rc=0
  python3 scripts/gates/batch_divisor_gate.py | sed 's/^/  /' || rc=1
  python3 scripts/gates/batch_divisor_gate.py --control | sed 's/^/  /' || rc=1
  return $rc
}

# ── the GELU-form twin audit ──
# An exact-GELU render must be its tanh twin with the GELU sites swapped and nothing else: the two
# `#eval`s are one call at `.tanh` and at `.erf`, and a twin whose other arguments drifted would
# train a different recipe under a name that says only the activation moved. The gate compares the
# committed bytes with each GELU site collapsed, and fails on an ImageNet ViT / ConvNeXt artifact
# with no twin. Its control runs here too.
check_gelu_twins() {
  echo "── GELU-form twin audit (exact render == tanh render outside the GELU sites) ──"
  local rc=0
  python3 scripts/gates/gelu_form_twins.py | sed 's/^/  /' || rc=1
  python3 scripts/gates/gelu_form_twins.py --control | sed 's/^/  /' || rc=1
  return $rc
}

if [ "$WHAT" = "check" ]; then
  rc=0
  check_writers || rc=1
  echo
  check_manifest || rc=1
  echo
  check_entry_names || rc=1
  echo
  check_fwd_prefix || rc=1
  echo
  check_adam_prefix || rc=1
  echo
  check_no_malformed || rc=1
  echo
  check_no_empty_slot || rc=1
  echo
  check_zero_bias_decls || rc=1
  echo
  check_batch_divisor || rc=1
  echo
  check_gelu_twins || rc=1
  exit $rc
fi

# ── the certified renders (#eval fires during `lake build`) ──
if [ "$WHAT" = "all" ] || [ "$WHAT" = "proofs" ]; then
  echo "── Proofs/Codegen (pretty(provenGraph)) ──"
  # ⚠⚠ THE LIST MUST BE EVERY MODULE WITH A LITERAL WRITER, not every module you remember.
  # `lake build X` elaborates X and its DEPENDENCIES; a sibling renderer is neither. The four
  # `*RenderB` writers below were missing, so `regen … proofs` returned green having left every
  # ImageNet ResNet-34/50, MobileNetV2/V4 artifact at the previous renderer's bytes — 65 of the
  # 113 an emitter change actually touched (found 2026-08-29). Cross-check with:
  #   grep -rl 'IO.FS.writeFile "verified_mlir/' --include='*.lean' LeanMlir/Proofs/Codegen/
  for m in \
    LeanMlir.Proofs.Codegen.ChapterArtifacts \
    LeanMlir.Proofs.Codegen.MlpArtifacts \
    LeanMlir.Proofs.Codegen.CnnArtifacts \
    LeanMlir.Proofs.Codegen.ResNet34RenderB \
    LeanMlir.Proofs.Codegen.ResNet50RenderB \
    LeanMlir.Proofs.Codegen.MobileNetV2RenderB \
    LeanMlir.Proofs.Codegen.MobileNetV4RenderB \
    LeanMlir.Proofs.Codegen.EfficientNetRender.Basic \
    LeanMlir.Proofs.Codegen.ConvNeXtRender \
    LeanMlir.Proofs.Codegen.ConvNeXtRenderB \
    LeanMlir.Proofs.Codegen.ViTRender \
    LeanMlir.Proofs.Codegen.ViTRenderB
  do
    echo "  lake build $m"
    lake build "$m"
  done
fi

# ── the hand-written renders (`#eval main` at file elaboration) ──
if [ "$WHAT" = "all" ] || [ "$WHAT" = "tests" ]; then
  echo "── tests/ (hand-written emitters) ──"
  # NOTE most of these no longer WRITE anything — they are `iree-compile` smokes over the committed
  # bytes, kept here because that is the one step `lake build` cannot do (it needs the compiler on
  # PATH) and they throw if an artifact is missing. As of 2026-07-28 the only files below that still
  # emit an artifact are the two cifar8 ones; every `_fwd`/`_train_step` writer has moved to
  # Proofs/Codegen. Running them is still the right smoke — it just no longer risks a clobber.
  # The smokes print their verdict and exit 0 either way, and `tryCompile` steps over a missing
  # compiler, so a run with no `iree-compile` used to print FAILED/skipped and finish green. The
  # gate is the printed verdict: every file must compile OK and print neither.
  export PATH="$PWD/.venv/bin:$PATH"
  if ! command -v iree-compile > /dev/null; then
    echo "  ✗ iree-compile not on PATH (.venv/bin or \$PATH): the tests/ smokes cannot run" >&2
    exit 1
  fi
  lake build TestSupport   # tests/ViTRender.lean, imported by four of the files below
  smoke_rc=0
  for f in \
    tests/TestMobilenetV2Fwd.lean \
    tests/TestMobilenetV2TrainPC.lean \
    tests/TestEfficientNetFwd.lean \
    tests/TestEfficientNetTrain.lean \
    tests/TestConvNeXtFwd.lean \
    tests/TestConvNeXtTrain.lean \
    tests/TestViTFwd.lean \
    tests/TestViTTrain.lean \
    tests/TestCifar8AdamTrain.lean
  do
    echo "  lake env lean $f"
    log=$(mktemp)
    lake env lean "$f" 2>&1 | tee "$log" || smoke_rc=1
    if grep -qE 'FAILED|skipped \(compiler unavailable\)' "$log" || ! grep -q 'compile OK' "$log"; then
      echo "  ✗ $f: an iree-compile smoke did not pass" >&2
      smoke_rc=1
    fi
    rm -f "$log"
  done
fi

echo
check_writers || true
echo
check_fwd_prefix || true
echo
check_adam_prefix || true
echo
check_no_malformed || true
echo
echo "── git diff verified_mlir/ (should be empty) ──"
git diff --stat verified_mlir/ || true
exit "${smoke_rc:-0}"
