module

public import LeanMlir.Proofs.Training.SgdDescent.Basic
public import TauCeti.Analysis.Optimization.LipschitzSmooth
public import TauCeti.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.Deriv.MeanValue

@[expose] public section

/-!
# The descent lemma ↔ TauCeti bridge

`Training/SgdDescent/Basic` proves the descent lemma along a segment by the mean value theorem,
coordinatewise over `Vec`, and says what that costs: the curvature term is `C · D²`, not the
textbook `C · D² / 2`. Its smoothness hypothesis is local to the step segment, `ℓ∞` on the
gradient against `ℓ1` on the displacement.

TauCeti has the descent lemma twice. `Analysis/Calculus/MeanValue` has it on a segment with the
sharp constant, `le_add_apply_add_of_norm_sub_le`. `Analysis/Optimization/LipschitzSmooth` has
`LipschitzSmoothWith ℝ K f`, a global quadratic bound on a Hilbert space, with the sufficient
decrease of an exact gradient step and the bound of the gradient by the gap to a lower bound.

The lemmas here read ours off both:

* `descent_segment_half`: `descent_segment` with the curvature term halved, under the same
  hypotheses. Read off `le_add_apply_add_of_norm_sub_le` on the line `t ↦ f (x + t • d)`.
* `sgd_descent_inexact_half`, `sgd_descends_half`: the inexact SGD step with the halved curvature
  tax, so the dominance condition of `sgd_descends` on the curvature is twice as easy to meet.
* `gradient_eq`, `norm_gradient_sq`: on `EuclideanSpace`, the Hilbert-space gradient of `f` has
  the entries `gradAt f x`, and its squared norm is `∑ gradAt f x i ^ 2`.
* `sgd_exact_le_of_lipschitzSmoothWith`, `sum_gradAt_sq_le_of_lipschitzSmoothWith`: for a
  globally `K`-smooth loss, an exact step gives
  `f (x − lr • ∇f) ≤ f x − lr (1 − K lr / 2) ‖∇f‖₂²`, and `‖∇f‖₂² ≤ 2 K (f x − m)` for a loss
  bounded below by `m`. Read off `LipschitzSmoothWith.apply_sub_smul_gradient_le` and
  `LipschitzSmoothWith.norm_gradient_sq_le`.

The global statements do not apply to a ReLU net, whose loss is not differentiable everywhere;
the segment statements are the ones the per-net discharges in `SgdDescent.Linear`, `Mlp` and
`Cnn` feed.

Opt-in: no other proof module imports this file.
-/

open scoped NNReal Gradient

namespace Proofs
namespace DescentBridge

variable {m : Nat}

/-! ### The segment lemma with the sharp constant -/

/-- **The descent lemma along a segment, with the curvature term halved.** Under the hypotheses of
`descent_segment`, `f (x + d) ≤ f x + ⟨d, ∇f x⟩ + C · D² / 2`. Read off TauCeti's
`le_add_apply_add_of_norm_sub_le` on the line `t ↦ f (x + t • d)`. -/
theorem descent_segment_half (f : Vec m → ℝ) (x d : Vec m) {C D : ℝ} (hC : 0 ≤ C)
    (hdiff : ∀ t ∈ Set.Icc (0 : ℝ) 1, DifferentiableAt ℝ f (x + t • d))
    (hD : (∑ j, |d j|) ≤ D)
    (hLip : ∀ t ∈ Set.Icc (0 : ℝ) 1, ∀ i,
      |gradAt f (x + t • d) i - gradAt f x i| ≤ C * (t * D)) :
    f (x + d) ≤ f x + (∑ i, d i * gradAt f x i) + C * D ^ 2 / 2 := by
  have hS0 : 0 ≤ ∑ j, |d j| := Finset.sum_nonneg fun j _ => abs_nonneg _
  have hD0 : 0 ≤ D := hS0.trans hD
  -- The slope of the line at `t`, and the derivative of the line there.
  set c : ℝ → ℝ := fun t => ∑ i, d i * gradAt f (x + t • d) i with hc
  have hpath : ∀ t : ℝ, HasDerivAt (fun s : ℝ => x + s • d) d t := fun t => by
    simpa using ((hasDerivAt_id t).smul_const d).const_add x
  have hder : ∀ t ∈ Set.Icc (0 : ℝ) 1, HasDerivAt (fun s : ℝ => f (x + s • d)) (c t) t :=
    fun t ht => by
      have h := ((hdiff t ht).hasFDerivAt).comp_hasDerivAt t (hpath t)
      rwa [fderiv_apply_eq_sum_grad] at h
  have hseg : segment ℝ (0 : ℝ) (0 + 1) = Set.Icc 0 1 := by
    rw [zero_add, segment_eq_Icc zero_le_one]
  -- The slope drifts by at most `(‖d‖₁ · C · D) · t`.
  have hdrift : ∀ t ∈ Set.Icc (0 : ℝ) 1, |c t - c 0| ≤ (∑ j, |d j|) * C * D * t := fun t ht => by
    have h0 : c 0 = ∑ i, d i * gradAt f x i := by simp [hc]
    rw [h0, hc, ← Finset.sum_sub_distrib]
    calc |∑ i, (d i * gradAt f (x + t • d) i - d i * gradAt f x i)|
        ≤ ∑ i, |d i * gradAt f (x + t • d) i - d i * gradAt f x i| :=
          Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ i, |d i| * (C * (t * D)) := Finset.sum_le_sum fun i _ => by
          rw [← mul_sub, abs_mul]
          exact mul_le_mul_of_nonneg_left (hLip t ht i) (abs_nonneg _)
      _ = (∑ j, |d j|) * C * D * t := by rw [← Finset.sum_mul]; ring
  have hap : ∀ a v : ℝ, (a • (1 : ℝ →L[ℝ] ℝ)) v = a * v := fun a v => by simp
  have key := TauCeti.le_add_apply_add_of_norm_sub_le (f := fun s : ℝ => f (x + s • d))
    (x := 0) (h := 1) (L := (∑ j, |d j|) * C * D) (D := fun t => c t • (1 : ℝ →L[ℝ] ℝ))
    (fun t ht => by
      rw [hseg] at ht
      exact (hasFDerivAt_iff_hasDerivAt.2 (by simpa using hder t ht)).hasFDerivWithinAt)
    (fun t ht => by
      rw [hseg] at ht
      rw [sub_zero, ← sub_smul, Real.norm_of_nonneg ht.1]
      refine ContinuousLinearMap.opNorm_le_bound _
        (mul_nonneg (mul_nonneg (mul_nonneg hS0 hC) hD0) ht.1) fun v => ?_
      rw [hap, Real.norm_eq_abs, Real.norm_eq_abs, abs_mul]
      exact mul_le_mul_of_nonneg_right (hdrift t ht) (abs_nonneg _))
  have h0 : c 0 = ∑ i, d i * gradAt f x i := by simp [hc]
  simp only [zero_add, one_smul, zero_smul, add_zero, hap, mul_one, norm_one, one_pow,
    h0] at key
  have hSD : (∑ j, |d j|) * C * D ≤ C * D ^ 2 := by
    nlinarith [mul_le_mul_of_nonneg_right hD (mul_nonneg hC hD0)]
  linarith

/-- **One inexact SGD step, with the curvature tax halved**: `sgd_descent_inexact` through
`descent_segment_half`. -/
theorem sgd_descent_inexact_half (f : Vec m → ℝ) (x gh : Vec m) {lr η C : ℝ} (hlr : 0 ≤ lr)
    (hC : 0 ≤ C) (hgh : ∀ i, |gh i - gradAt f x i| ≤ η)
    (hdiff : ∀ t ∈ Set.Icc (0 : ℝ) 1, DifferentiableAt ℝ f (x + t • (-(lr • gh))))
    (hLip : ∀ t ∈ Set.Icc (0 : ℝ) 1, ∀ i,
      |gradAt f (x + t • (-(lr • gh))) i - gradAt f x i| ≤
        C * (t * (lr * ((∑ j, |gradAt f x j|) + m * η)))) :
    f (x - lr • gh) ≤
      f x - lr * (∑ i, gradAt f x i ^ 2) + lr * η * (∑ i, |gradAt f x i|)
        + C * (lr * ((∑ j, |gradAt f x j|) + m * η)) ^ 2 / 2 := by
  have hD := sgd_step_l1_le (gradAt f x) gh hlr hgh
  have hinner : (∑ i, (-(lr • gh)) i * gradAt f x i) ≤
      -(lr * ∑ i, gradAt f x i ^ 2) + lr * η * ∑ i, |gradAt f x i| := by
    have h1 : ∀ i, (-(lr • gh)) i * gradAt f x i ≤
        -(lr * gradAt f x i ^ 2) + lr * η * |gradAt f x i| := by
      intro i
      have h3 := abs_le.mp (hgh i)
      have h4 : -(η * |gradAt f x i|) ≤ (gh i - gradAt f x i) * gradAt f x i := by
        rcases abs_cases (gradAt f x i) with ⟨ha, _⟩ | ⟨ha, _⟩ <;> nlinarith [h3.1, h3.2]
      have h5 := mul_le_mul_of_nonneg_left h4 hlr
      have h6 : (-(lr • gh)) i = -(lr * gh i) := by simp
      rw [h6]
      nlinarith [h5]
    calc (∑ i, (-(lr • gh)) i * gradAt f x i)
        ≤ ∑ i, (-(lr * gradAt f x i ^ 2) + lr * η * |gradAt f x i|) :=
          Finset.sum_le_sum fun i _ => h1 i
      _ = -(lr * ∑ i, gradAt f x i ^ 2) + lr * η * ∑ i, |gradAt f x i| := by
          rw [Finset.sum_add_distrib, Finset.sum_neg_distrib, ← Finset.mul_sum,
            ← Finset.mul_sum]
  have hmain := descent_segment_half f x (-(lr • gh)) hC hdiff hD hLip
  rw [sub_eq_add_neg]
  linarith

/-- **Strict descent under explicit dominance, with the curvature condition halved**: where
`sgd_descends` asks `C · R² ≤ lr ‖∇f‖₂² / 4` of the step radius `R`, this asks
`C · R² / 2 ≤ lr ‖∇f‖₂² / 4`. -/
theorem sgd_descends_half (f : Vec m → ℝ) (x gh : Vec m) {lr η C : ℝ} (hlr : 0 ≤ lr)
    (hC : 0 ≤ C) (hgh : ∀ i, |gh i - gradAt f x i| ≤ η)
    (hdiff : ∀ t ∈ Set.Icc (0 : ℝ) 1, DifferentiableAt ℝ f (x + t • (-(lr • gh))))
    (hLip : ∀ t ∈ Set.Icc (0 : ℝ) 1, ∀ i,
      |gradAt f (x + t • (-(lr • gh))) i - gradAt f x i| ≤
        C * (t * (lr * ((∑ j, |gradAt f x j|) + m * η))))
    (h1 : lr * η * (∑ i, |gradAt f x i|) ≤ lr * (∑ i, gradAt f x i ^ 2) / 4)
    (h2 : C * (lr * ((∑ j, |gradAt f x j|) + m * η)) ^ 2 / 2 ≤
      lr * (∑ i, gradAt f x i ^ 2) / 4) :
    f (x - lr • gh) ≤ f x - lr * (∑ i, gradAt f x i ^ 2) / 2 := by
  have := sgd_descent_inexact_half f x gh hlr hC hgh hdiff hLip
  linarith

/-! ### Globally smooth losses -/

/-- **The Hilbert-space gradient has the entries `gradAt f x`.** For `f` differentiable at `x`,
the gradient of `y ↦ f y.ofLp` on `EuclideanSpace` at `x` is `gradAt f x`. -/
theorem gradient_eq (f : Vec m → ℝ) {x : Vec m} (hf : DifferentiableAt ℝ f x) :
    ∇ (fun y : EuclideanSpace ℝ (Fin m) => f y.ofLp) (WithLp.toLp 2 x) =
      WithLp.toLp 2 (gradAt f x) := by
  have hcomp : HasFDerivAt (fun y : EuclideanSpace ℝ (Fin m) => f y.ofLp)
      ((fderiv ℝ f x).comp (EuclideanSpace.equiv (Fin m) ℝ : _ →L[ℝ] _)) (WithLp.toLp 2 x) :=
    hf.hasFDerivAt.comp (WithLp.toLp 2 x) (EuclideanSpace.equiv (Fin m) ℝ).hasFDerivAt
  refine HasGradientAt.gradient (hasGradientAt_iff_hasFDerivAt.2 ?_)
  convert hcomp using 1
  ext v
  simp [fderiv_apply_eq_sum_grad, PiLp.inner_apply, mul_comm]

/-- The squared norm of the Hilbert-space gradient is `∑ gradAt f x i ^ 2`. -/
theorem norm_gradient_sq (f : Vec m → ℝ) {x : Vec m} (hf : DifferentiableAt ℝ f x) :
    ‖∇ (fun y : EuclideanSpace ℝ (Fin m) => f y.ofLp) (WithLp.toLp 2 x)‖ ^ 2 =
      ∑ i, gradAt f x i ^ 2 := by
  rw [gradient_eq f hf, EuclideanSpace.norm_sq_eq]
  simp

/-- A globally smooth loss on `EuclideanSpace` is differentiable on `Vec`. -/
private theorem differentiableAt_of_smooth {f : Vec m → ℝ} {K : ℝ≥0}
    (hf : TauCeti.LipschitzSmoothWith ℝ K (fun y : EuclideanSpace ℝ (Fin m) => f y.ofLp))
    (x : Vec m) : DifferentiableAt ℝ f x := by
  have h := (hf.differentiable (WithLp.toLp 2 x)).comp x
    (EuclideanSpace.equiv (Fin m) ℝ).symm.differentiableAt
  exact h

/-- **An exact gradient step on a globally `K`-smooth loss**:
`f (x − lr • ∇f x) ≤ f x − lr (1 − K lr / 2) ∑ gradAt f x i ^ 2`. Read off TauCeti's
`LipschitzSmoothWith.apply_sub_smul_gradient_le`. -/
theorem sgd_exact_le_of_lipschitzSmoothWith {f : Vec m → ℝ} {K : ℝ≥0}
    (hf : TauCeti.LipschitzSmoothWith ℝ K (fun y : EuclideanSpace ℝ (Fin m) => f y.ofLp))
    (x : Vec m) (lr : ℝ) :
    f (x - lr • gradAt f x) ≤ f x - lr * (1 - K * lr / 2) * ∑ i, gradAt f x i ^ 2 := by
  have hd := differentiableAt_of_smooth hf x
  have h := hf.apply_sub_smul_gradient_le (WithLp.toLp 2 x) lr
  rw [norm_gradient_sq f hd, gradient_eq f hd] at h
  exact h

/-- **The gradient of a globally `K`-smooth loss bounded below by `m₀`**:
`∑ gradAt f x i ^ 2 ≤ 2 K (f x − m₀)`. Read off TauCeti's
`LipschitzSmoothWith.norm_gradient_sq_le`. -/
theorem sum_gradAt_sq_le_of_lipschitzSmoothWith {f : Vec m → ℝ} {K : ℝ≥0} {m₀ : ℝ}
    (hf : TauCeti.LipschitzSmoothWith ℝ K (fun y : EuclideanSpace ℝ (Fin m) => f y.ofLp))
    (hm : ∀ y, m₀ ≤ f y) (x : Vec m) : ∑ i, gradAt f x i ^ 2 ≤ 2 * K * (f x - m₀) := by
  have h := hf.norm_gradient_sq_le (m := m₀) (fun y => hm y.ofLp) (WithLp.toLp 2 x)
  rwa [norm_gradient_sq f (differentiableAt_of_smooth hf x)] at h

end DescentBridge
end Proofs
