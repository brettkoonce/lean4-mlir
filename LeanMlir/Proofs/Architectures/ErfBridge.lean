module

public import LeanMlir.Proofs.Architectures.GeluErf
public import TauCeti.Analysis.SpecialFunctions.Erf.Inequalities

@[expose] public section

/-!
# The exact GELU ↔ TauCeti's error function

`Architectures/GeluErf` defines `erf` itself, since Mathlib has none, and proves only that it is
odd. TauCeti's `Analysis/SpecialFunctions/Erf` has the same function with its real-variable
theory: strict monotonicity, the limits `±1`, the inverse `erfInv`, and the Gaussian tail bound
`erfc x ≤ exp (−x²)`.

The lemmas here read ours off it:

* `erf_eq`, `erfc_eq`: our `erf` and `erfc` are TauCeti's.
* `gaussPhi_eq`: `Φ(x) = ½ (1 + erf (x / √2))` in TauCeti's `erf`.
* `gaussPhi_zero`, `gaussPhi_neg`, `gaussPhi_pos`, `gaussPhi_lt_one`, `gaussPhi_strictMono`,
  `tendsto_gaussPhi_atTop`, `tendsto_gaussPhi_atBot`: `Φ` is a strictly increasing map onto
  values in `(0, 1)`, with `Φ(−x) = 1 − Φ(x)` and limits `0` and `1`.
* `gaussPhi_sqrt_two_mul_erfInv`: `Φ (√2 · erfInv (2p − 1)) = p` for `p` in `(0, 1)`, the
  quantile through `erfInv`.
* `one_sub_gaussPhi_le`, `gaussPhi_le_of_nonpos`: the tail bound `1 − Φ(x) ≤ ½ exp (−x²/2)`
  for `x ≥ 0`, and its mirror.
* `abs_geluErfScalar_sub_max_le`: **the exact GELU is within `|x|/2 · exp (−x²/2)` of ReLU**,
  at every `x`.

Opt-in: no other proof module imports this file.
-/

namespace Proofs
namespace ErfBridge

open Filter Topology

/-- Our `erf` is TauCeti's. -/
theorem erf_eq : erf = TauCeti.Real.erf := by
  funext z
  rw [TauCeti.Real.erf_def]
  rfl

/-- Our `erfc` is TauCeti's. -/
theorem erfc_eq : erfc = TauCeti.Real.erfc := by
  funext z
  rw [TauCeti.Real.erfc_def, ← erf_eq]
  rfl

/-- `Φ(x) = ½ (1 + erf (x / √2))`, in TauCeti's `erf`. -/
theorem gaussPhi_eq (x : ℝ) :
    gaussPhi x = 1 / 2 * (1 + TauCeti.Real.erf (x / Real.sqrt 2)) := by
  rw [gaussPhi_eq_erf, erf_eq]

/-- `Φ(0) = ½`. -/
theorem gaussPhi_zero : gaussPhi 0 = 1 / 2 := by
  rw [gaussPhi_eq, zero_div, TauCeti.Real.erf_zero]
  norm_num

/-- `Φ(−x) = 1 − Φ(x)`. -/
theorem gaussPhi_neg (x : ℝ) : gaussPhi (-x) = 1 - gaussPhi x := by
  rw [gaussPhi_eq, gaussPhi_eq, neg_div, TauCeti.Real.erf_neg]
  ring

/-- `0 < Φ(x)`. -/
theorem gaussPhi_pos (x : ℝ) : 0 < gaussPhi x := by
  rw [gaussPhi_eq]
  linarith [TauCeti.Real.neg_one_lt_erf (x / Real.sqrt 2)]

/-- `Φ(x) < 1`. -/
theorem gaussPhi_lt_one (x : ℝ) : gaussPhi x < 1 := by
  rw [gaussPhi_eq]
  linarith [TauCeti.Real.erf_lt_one (x / Real.sqrt 2)]

/-- `Φ` is strictly increasing. -/
theorem gaussPhi_strictMono : StrictMono gaussPhi := by
  intro x y hxy
  have h2 : (0 : ℝ) < Real.sqrt 2 := by positivity
  have h := TauCeti.Real.strictMono_erf (div_lt_div_of_pos_right hxy h2)
  rw [gaussPhi_eq, gaussPhi_eq]
  linarith

/-- `Φ(x) → 1` as `x → ∞`. -/
theorem tendsto_gaussPhi_atTop : Tendsto gaussPhi atTop (𝓝 1) := by
  have h2 : (0 : ℝ) < Real.sqrt 2 := by positivity
  have h := TauCeti.Real.tendsto_erf_atTop.comp (tendsto_id.atTop_div_const h2)
  have h' := (h.const_add 1).const_mul (1 / 2 : ℝ)
  have hfun : gaussPhi = fun x => 1 / 2 * (1 + TauCeti.Real.erf (x / Real.sqrt 2)) :=
    funext gaussPhi_eq
  rw [hfun]
  convert h' using 2 <;> norm_num

/-- `Φ(x) → 0` as `x → −∞`. -/
theorem tendsto_gaussPhi_atBot : Tendsto gaussPhi atBot (𝓝 0) := by
  have h2 : (0 : ℝ) < Real.sqrt 2 := by positivity
  have h := TauCeti.Real.tendsto_erf_atBot.comp (tendsto_id.atBot_div_const h2)
  have h' := (h.const_add 1).const_mul (1 / 2 : ℝ)
  have hfun : gaussPhi = fun x => 1 / 2 * (1 + TauCeti.Real.erf (x / Real.sqrt 2)) :=
    funext gaussPhi_eq
  rw [hfun]
  convert h' using 2 <;> norm_num

/-- **The standard normal quantile through `erfInv`**: `Φ (√2 · erfInv (2p − 1)) = p` for `p` in
`(0, 1)`. -/
theorem gaussPhi_sqrt_two_mul_erfInv {p : ℝ} (hp : p ∈ Set.Ioo (0 : ℝ) 1) :
    gaussPhi (Real.sqrt 2 * Real.erfInv (2 * p - 1)) = p := by
  have h2 : Real.sqrt 2 ≠ 0 := by positivity
  have hmem : 2 * p - 1 ∈ Set.Ioo (-1 : ℝ) 1 := ⟨by linarith [hp.1], by linarith [hp.2]⟩
  rw [gaussPhi_eq, mul_div_cancel_left₀ _ h2, Real.erf_erfInv hmem]
  ring

/-- **The Gaussian tail**: `1 − Φ(x) ≤ ½ exp (−x²/2)` for `x ≥ 0`. Read off TauCeti's
`erfc_le_exp_neg_sq`. -/
theorem one_sub_gaussPhi_le {x : ℝ} (hx : 0 ≤ x) :
    1 - gaussPhi x ≤ 1 / 2 * Real.exp (-x ^ 2 / 2) := by
  have h2 : (0 : ℝ) < Real.sqrt 2 := by positivity
  have h := TauCeti.Real.erfc_le_exp_neg_sq (div_nonneg hx h2.le)
  rw [TauCeti.Real.erfc_def, div_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2), ← neg_div] at h
  rw [gaussPhi_eq]
  linarith

/-- The mirror of the tail bound: `Φ(x) ≤ ½ exp (−x²/2)` for `x ≤ 0`. -/
theorem gaussPhi_le_of_nonpos {x : ℝ} (hx : x ≤ 0) :
    gaussPhi x ≤ 1 / 2 * Real.exp (-x ^ 2 / 2) := by
  have h := one_sub_gaussPhi_le (x := -x) (by linarith)
  rwa [gaussPhi_neg, sub_sub_cancel, neg_sq] at h

/-- **The exact GELU is within `|x|/2 · exp (−x²/2)` of ReLU**, at every `x`: the two agree to
a Gaussian tail. -/
theorem abs_geluErfScalar_sub_max_le (x : ℝ) :
    |geluErfScalar x - max x 0| ≤ |x| / 2 * Real.exp (-x ^ 2 / 2) := by
  rcases le_total 0 x with hx | hx
  · have h := mul_le_mul_of_nonneg_left (one_sub_gaussPhi_le hx) hx
    have h1 : 0 ≤ 1 - gaussPhi x := by linarith [gaussPhi_lt_one x]
    rw [max_eq_left hx, abs_of_nonneg hx, geluErfScalar,
      show x * gaussPhi x - x = -(x * (1 - gaussPhi x)) by ring, abs_neg,
      abs_of_nonneg (mul_nonneg hx h1)]
    linarith
  · have h := mul_le_mul_of_nonneg_left (gaussPhi_le_of_nonpos hx) (neg_nonneg.mpr hx)
    rw [max_eq_right hx, sub_zero, abs_of_nonpos hx, geluErfScalar, abs_mul, abs_of_nonpos hx,
      abs_of_pos (gaussPhi_pos x)]
    linarith

end ErfBridge
end Proofs
