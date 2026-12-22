module

public import LeanMlir.Proofs.Certificates.CrownBound
public import LeanMlir.Proofs.Certificates.TauCetiBridge
public import TauCeti.Analysis.NeuralNetwork.Robustness.Crown

@[expose] public section

/-!
# CROWN ↔ TauCeti bridge

`Certificates/CrownBound` states CROWN for the one-hidden-layer net with a per-neuron relaxation
PREDICATE, `ReluLB v l u a c`: any slope `a` and intercept `c` with `a z + c ≤ v · relu z` on
`[l, u]` will do, and `crown2_certified_at_eps` takes one per neuron and class. TauCeti's
`Analysis/NeuralNetwork/Robustness/{ReluEnvelope,Crown}` fixes the relaxation as a FUNCTION,
`crownRelax a l u α`, and states the bound on `Matrix`, with biases.

The lemmas here match the two, in the style of `TauCetiBridge`:

* `reluLB_crownRelax`: TauCeti's relaxation is a `ReluLB` witness, read off `mul_crownRelax_le`.
* `crownRow_eq_vecMul`: back-substitution through the first layer is `ᵥ*`.
* `mlp2_toLp_eq`: the net, on `Fin n → ℝ`, is TauCeti's `W₂ *ᵥ relu (W₁ *ᵥ x + 0) + 0`.
* `crown2_certifiedAtLinf_of_crownBound`: the L∞ certificate of the one-hidden-layer net, read
  off `certifiedOn_Icc_of_crownBound` at zero biases and the interval bounds `denseLo` /
  `denseHi` of the first layer.

Opt-in, as `TauCetiBridge` is: no other proof module imports this file.
-/

open Matrix Set TauCeti

namespace Proofs
namespace Robustness

/-- TauCeti's CROWN relaxation of one neuron is a `ReluLB` witness: slope `v · λ` and intercept
`v · μ`, for `(λ, μ) = crownRelax v l u α`. The slope `α` must lie in `[0, 1]` only for an
unstable neuron with a positive coefficient. -/
theorem reluLB_crownRelax {v l u α : ℝ} (hα : l < 0 → 0 < u → 0 < v → α ∈ Icc (0 : ℝ) 1) :
    ReluLB v l u (v * (crownRelax v l u α).1) (v * (crownRelax v l u α).2) := by
  intro z hlz hzu
  have h := mul_crownRelax_le hα (z := z) ⟨hlz, hzu⟩
  rw [max_comm]
  calc v * (crownRelax v l u α).1 * z + v * (crownRelax v l u α).2
      = v * ((crownRelax v l u α).1 * z + (crownRelax v l u α).2) := by ring
    _ ≤ v * max 0 z := h

/-- The CROWN row, back-substituted through the first layer, is Mathlib's `ᵥ*`. -/
theorem crownRow_eq_vecMul {n h : ℕ} (a : Fin h → ℝ) (W1 : Fin h → Fin n → ℝ) :
    crownRow a W1 = a ᵥ* Matrix.of W1 := by
  funext i
  simp [crownRow, vecMul, dotProduct]

/-- The one-hidden-layer net, read on `Fin n → ℝ`, is the network TauCeti's CROWN is stated for,
at zero biases. -/
theorem mlp2_toLp_eq {n h k : ℕ} (W1 : Fin h → Fin n → ℝ) (W2 : Fin k → Fin h → ℝ)
    (z : Fin n → ℝ) :
    ((denseE W2 ∘ reluE ∘ denseE W1) (WithLp.toLp 2 z) : Fin k → ℝ) =
      Matrix.of W2 *ᵥ (fun p => max 0 ((Matrix.of W1 *ᵥ z + 0) p)) + 0 := by
  funext j
  simp [denseE_apply, reluE_apply, mulVec, dotProduct, max_comm]

/-- **The CROWN L∞ certificate, read off TauCeti's `certifiedOn_Icc_of_crownBound`.** With the
first layer's interval bounds `denseLo` / `denseHi` on the box as pre-activation bounds, and a
lower slope `α j p` per class and neuron: if for every other class `j` the least value on the
box of TauCeti's CROWN lower bound of the gap is positive, the net is certified. -/
theorem crown2_certifiedAtLinf_of_crownBound {n h k : ℕ}
    (W1 : Fin h → Fin n → ℝ) (W2 : Fin k → Fin h → ℝ)
    {x : EuclideanSpace ℝ (Fin n)} {ε : ℝ} {y : Fin k} (α : Fin k → Fin h → ℝ)
    (hα : ∀ j p, denseLo W1 (fun i => x i - ε) (fun i => x i + ε) p < 0 →
      0 < denseHi W1 (fun i => x i - ε) (fun i => x i + ε) p →
      0 < ((Pi.single y 1 - Pi.single j 1) ᵥ* Matrix.of W2) p → α j p ∈ Icc (0 : ℝ) 1)
    (hcert : ∀ j, j ≠ y →
      0 < (crownBound (Matrix.of W1) 0 (Matrix.of W2) 0 (Pi.single y 1 - Pi.single j 1)
              (denseLo W1 (fun i => x i - ε) (fun i => x i + ε))
              (denseHi W1 (fun i => x i - ε) (fun i => x i + ε)) (α j)).1 ⬝ᵥ WithLp.ofLp x +
          (crownBound (Matrix.of W1) 0 (Matrix.of W2) 0 (Pi.single y 1 - Pi.single j 1)
              (denseLo W1 (fun i => x i - ε) (fun i => x i + ε))
              (denseHi W1 (fun i => x i - ε) (fun i => x i + ε)) (α j)).2 -
            ε * ∑ q, |(crownBound (Matrix.of W1) 0 (Matrix.of W2) 0
              (Pi.single y 1 - Pi.single j 1)
              (denseLo W1 (fun i => x i - ε) (fun i => x i + ε))
              (denseHi W1 (fun i => x i - ε) (fun i => x i + ε)) (α j)).1 q|) :
    CertifiedAtLinf (denseE W2 ∘ reluE ∘ denseE W1) ε x y := by
  have hS : ∀ z ∈ Icc (WithLp.ofLp x - Function.const (Fin n) ε)
      (WithLp.ofLp x + Function.const (Fin n) ε),
      Matrix.of W1 *ᵥ z + 0 ∈ Icc (denseLo W1 (fun i => x i - ε) (fun i => x i + ε))
        (denseHi W1 (fun i => x i - ε) (fun i => x i + ε)) := by
    intro z hz
    have hbox : ∀ i, (fun i => x i - ε) i ≤ (WithLp.toLp 2 z : EuclideanSpace ℝ (Fin n)) i ∧
        (WithLp.toLp 2 z : EuclideanSpace ℝ (Fin n)) i ≤ (fun i => x i + ε) i :=
      fun i => ⟨hz.1 i, hz.2 i⟩
    have e : Matrix.of W1 *ᵥ z + 0 = fun t => denseE W1 (WithLp.toLp 2 z) t := by
      funext t
      simp [denseE_apply, mulVec, dotProduct]
    rw [e]
    exact ⟨fun t => denseLo_le W1 hbox t, fun t => le_denseHi W1 hbox t⟩
  have hc := certifiedOn_Icc_of_crownBound (b₁ := 0) (b₂ := 0) (x₀ := WithLp.ofLp x) (ε := ε)
    (i := y) hα hS hcert
  rw [certifiedAtLinf_iff_certifiedOn_Icc]
  refine certifiedOn_iff.2 fun z hz j hj => ?_
  show (denseE W2 ∘ reluE ∘ denseE W1) (WithLp.toLp 2 z) j
    < (denseE W2 ∘ reluE ∘ denseE W1) (WithLp.toLp 2 z) y
  rw [mlp2_toLp_eq]
  exact hc.lt hz hj

end Robustness
end Proofs
