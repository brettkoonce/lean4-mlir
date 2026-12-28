module

public import LeanMlir.Proofs.Training.Optim.AdamStep
public import TauCeti.Analysis.Optimization.Adam

@[expose] public section

/-!
# Adam ↔ TauCeti bridge

`Training/Optim/AdamStep` states one AdamW step: `adamMNext` and `adamVNext` take the incoming
moments to the outgoing ones, and `adamWParam` takes the bias-correction denominators `bc₁`,
`bc₂` as arguments, because the emitter threads them in as scalars. Nothing there speaks of a
trajectory. TauCeti's `Analysis/Optimization/Adam` states the trajectory: `adamFirstMoment` and
`adamSecondMoment` are the moments after `t` gradients `g 1, …, g t`, started at zero, with their
closed forms and the step bound.

The lemmas here match the two, in the style of `Certificates/TauCetiBridge`:

* `adamMNext_adamFirstMoment`, `adamVNext_adamSecondMoment`: one of our steps is one step of
  TauCeti's recursion.
* `eq_adamFirstMoment`, `eq_adamSecondMoment`: so any sequence of moments that starts at zero and
  is advanced by `adamMNext` / `adamVNext` is TauCeti's.
* `moment_eq_sum`, `secondMoment_eq_sum`: the closed forms
  `m t i = ∑_{j < t} (1 − β₁) β₁ʲ g (t − j) i`, read off `adamFirstMoment_eq_sum` and
  `adamSecondMoment_eq_sum`.
* `adamStepBound`, `adamStepBound_nonneg`: the constant `C` of TauCeti's `adam_step_le`.
* `abs_adaptive_le`, `abs_adamWParam_sub_le`: with `bc₁ = 1 − β₁ᵗ` and `bc₂ = 1 − β₂ᵗ`, the
  adaptive term `m̂ / (√v̂ + ε)` of `adamWParam` is at most `C` in absolute value, so one AdamW
  step moves a coordinate at most `|lr| · C` away from its weight-decayed value. Read off
  `adam_step_le`.

`AdamStep` proves no descent, and neither does this: the step bound says how far a step can go,
not that the loss falls.

Opt-in: no other proof module imports this file.
-/

namespace Proofs
namespace AdamBridge

variable {n : Nat}

/-! ### One step is one step of the recursion -/

/-- `adamMNext` advances TauCeti's first moment by one gradient. -/
theorem adamMNext_adamFirstMoment (β₁ : ℝ) (g : ℕ → Vec n) (t : ℕ) :
    adamMNext β₁ (TauCeti.adamFirstMoment β₁ g t) (g (t + 1)) =
      TauCeti.adamFirstMoment β₁ g (t + 1) := by
  funext i
  simp

/-- `adamVNext` advances TauCeti's second moment by one gradient. -/
theorem adamVNext_adamSecondMoment (β₂ : ℝ) (g : ℕ → Vec n) (t : ℕ) :
    adamVNext β₂ (TauCeti.adamSecondMoment β₂ g t) (g (t + 1)) =
      TauCeti.adamSecondMoment β₂ g (t + 1) := by
  funext i
  simp

/-- A sequence of first moments that starts at zero and is advanced by `adamMNext` is TauCeti's
`adamFirstMoment`. -/
theorem eq_adamFirstMoment {β₁ : ℝ} {g m : ℕ → Vec n} (h0 : m 0 = 0)
    (hs : ∀ t, m (t + 1) = adamMNext β₁ (m t) (g (t + 1))) :
    m = TauCeti.adamFirstMoment β₁ g := by
  funext t
  induction t with
  | zero => simpa using h0
  | succ t ih => rw [hs, ih, adamMNext_adamFirstMoment]

/-- A sequence of second moments that starts at zero and is advanced by `adamVNext` is TauCeti's
`adamSecondMoment`. -/
theorem eq_adamSecondMoment {β₂ : ℝ} {g v : ℕ → Vec n} (h0 : v 0 = 0)
    (hs : ∀ t, v (t + 1) = adamVNext β₂ (v t) (g (t + 1))) :
    v = TauCeti.adamSecondMoment β₂ g := by
  funext t
  induction t with
  | zero => simpa using h0
  | succ t ih => rw [hs, ih, adamVNext_adamSecondMoment]

/-! ### The closed forms -/

/-- The first moment after `t` gradients is `∑_{j < t} (1 − β₁) β₁ʲ g (t − j)`, read off TauCeti's
`adamFirstMoment_eq_sum`. -/
theorem moment_eq_sum {β₁ : ℝ} {g m : ℕ → Vec n} (h0 : m 0 = 0)
    (hs : ∀ t, m (t + 1) = adamMNext β₁ (m t) (g (t + 1))) (t : ℕ) (i : Fin n) :
    m t i = ∑ j ∈ Finset.range t, (1 - β₁) * β₁ ^ j * g (t - j) i := by
  rw [eq_adamFirstMoment h0 hs, TauCeti.adamFirstMoment_eq_sum]
  simp

/-- The second moment after `t` gradients is `∑_{j < t} (1 − β₂) β₂ʲ g (t − j)²`, read off
TauCeti's `adamSecondMoment_eq_sum`. -/
theorem secondMoment_eq_sum {β₂ : ℝ} {g v : ℕ → Vec n} (h0 : v 0 = 0)
    (hs : ∀ t, v (t + 1) = adamVNext β₂ (v t) (g (t + 1))) (t : ℕ) (i : Fin n) :
    v t i = ∑ j ∈ Finset.range t, (1 - β₂) * β₂ ^ j * g (t - j) i ^ 2 := by
  rw [eq_adamSecondMoment h0 hs, TauCeti.adamSecondMoment_eq_sum]

/-! ### The step bound -/

/-- The constant of TauCeti's `adam_step_le` after `t` gradients: with `r = β₁² / β₂`,
`(1 − β₁) / (1 − β₁ᵗ) · √((1 − β₂ᵗ) / (1 − β₂)) · √((1 − rᵗ) / (1 − r))`. -/
noncomputable def adamStepBound (β₁ β₂ : ℝ) (t : ℕ) : ℝ :=
  (1 - β₁) / (1 - β₁ ^ t) * √((1 - β₂ ^ t) / (1 - β₂)) *
    √((1 - (β₁ ^ 2 / β₂) ^ t) / (1 - β₁ ^ 2 / β₂))

/-- The step constant is nonnegative when `β₁² < β₂ < 1`. -/
theorem adamStepBound_nonneg {β₁ β₂ : ℝ} (hβ₂ : β₂ < 1) (hβ : β₁ ^ 2 < β₂) (t : ℕ) :
    0 ≤ adamStepBound β₁ β₂ t := by
  have hβ₁ : |β₁| < 1 := (sq_lt_one_iff_abs_lt_one β₁).1 (hβ.trans hβ₂)
  have h1 : 0 ≤ 1 - β₁ := sub_nonneg.2 ((le_abs_self _).trans hβ₁.le)
  have ht : 0 ≤ 1 - β₁ ^ t := by
    refine sub_nonneg.2 ((le_abs_self _).trans ?_)
    rw [abs_pow]
    exact pow_le_one₀ (abs_nonneg _) hβ₁.le
  exact mul_nonneg (mul_nonneg (div_nonneg h1 ht) (Real.sqrt_nonneg _)) (Real.sqrt_nonneg _)

/-- **The adaptive term of an AdamW step is bounded.** After `t + 1` gradients, with the
bias-correction denominators `1 − β₁ᵗ⁺¹` and `1 − β₂ᵗ⁺¹`, the term `m̂ / (√v̂ + ε)` that
`adamWParam` scales by `lr` is at most `adamStepBound β₁ β₂ (t + 1)` in absolute value. Read off
TauCeti's `adam_step_le`. -/
theorem abs_adaptive_le {β₁ β₂ ε : ℝ} (hβ₂ : β₂ < 1) (hβ : β₁ ^ 2 < β₂) (hε : 0 < ε)
    (g : ℕ → Vec n) (t : ℕ) (i : Fin n) :
    |adamMNext β₁ (TauCeti.adamFirstMoment β₁ g t) (g (t + 1)) i / (1 - β₁ ^ (t + 1)) /
        (√(adamVNext β₂ (TauCeti.adamSecondMoment β₂ g t) (g (t + 1)) i / (1 - β₂ ^ (t + 1))) + ε)|
      ≤ adamStepBound β₁ β₂ (t + 1) := by
  rw [adamMNext_adamFirstMoment, adamVNext_adamSecondMoment]
  set s := √(TauCeti.adamSecondMoment β₂ g (t + 1) i / (1 - β₂ ^ (t + 1))) with hs
  have hs0 : 0 ≤ s := Real.sqrt_nonneg _
  have hC := adamStepBound_nonneg hβ₂ hβ (t + 1)
  have hle : |TauCeti.adamFirstMoment β₁ g (t + 1) i / (1 - β₁ ^ (t + 1))| ≤
      adamStepBound β₁ β₂ (t + 1) * s := TauCeti.adam_step_le hβ₂ hβ g (t + 1) i
  have hpos : 0 < s + ε := add_pos_of_nonneg_of_pos hs0 hε
  rw [abs_div, abs_of_pos hpos, div_le_iff₀ hpos]
  exact hle.trans (mul_le_mul_of_nonneg_left (le_add_of_nonneg_right hε.le) hC)

/-- **One AdamW step moves a coordinate at most `|lr| · C` from its weight-decayed value.** With
the moments of `t` gradients coming in and the bias-correction denominators of step `t + 1`,
`|θ' i − (θ i − wd · lr · θ i)| ≤ |lr| · adamStepBound β₁ β₂ (t + 1)`. -/
theorem abs_adamWParam_sub_le {β₁ β₂ ε : ℝ} (hβ₂ : β₂ < 1) (hβ : β₁ ^ 2 < β₂) (hε : 0 < ε)
    (lr wd : ℝ) (θ : Vec n) (g : ℕ → Vec n) (t : ℕ) (i : Fin n) :
    |adamWParam β₁ β₂ ε lr wd (1 - β₁ ^ (t + 1)) (1 - β₂ ^ (t + 1)) θ
          (TauCeti.adamFirstMoment β₁ g t) (TauCeti.adamSecondMoment β₂ g t) (g (t + 1)) i -
        (θ i - wd * lr * θ i)|
      ≤ |lr| * adamStepBound β₁ β₂ (t + 1) := by
  rw [adamWParam_apply, show ∀ a b c : ℝ, a - b - c - (a - c) = -b from fun _ _ _ => by ring,
    abs_neg, abs_mul]
  exact mul_le_mul_of_nonneg_left (abs_adaptive_le hβ₂ hβ hε g t i) (abs_nonneg _)

end AdamBridge
end Proofs
