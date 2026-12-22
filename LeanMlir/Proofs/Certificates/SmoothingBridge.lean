module

public import LeanMlir.Proofs.Certificates.Smoothing.Gaussian
public import LeanMlir.Proofs.Certificates.Smoothing.PhiBounds
public import TauCeti.Probability.Distributions.Gaussian.Quantile
public import TauCeti.Probability.RandomizedSmoothing.CertifiedRadius
public import TauCeti.Probability.RandomizedSmoothing.Lipschitz

@[expose] public section

/-!
# Randomized smoothing ↔ TauCeti bridge

`Certificates/GaussianQuantile` and `Certificates/Smoothing/` state randomized smoothing on
their own vocabulary: `stdNormalCDF`, `stdNormalQuantile`, the smoothed score written out as an
integral against `stdGaussian`, and the certificate written out as a statement about every
perturbation `δ`. TauCeti's `Probability/RandomizedSmoothing` and
`Probability/Distributions/Gaussian` state the same mathematics on `cdf (gaussianReal 0 1)`,
`Measure.quantile`, `smooth`, `classProb` and `SmoothCertified`.

The lemmas here match the two vocabularies, in the style of `TauCetiBridge`:

* `stdNormalCDF_eq_cdf`, `stdNormalQuantile_eq_quantile`: `Φ` and `Φ⁻¹` are TauCeti's, the
  second at EVERY level, the junk values outside `(0, 1)` included (both are `0` there).
* `stdNormalCDF_neg'`, `stdNormalCDF_quantile'`, `stdNormalQuantile_cdf'`,
  `stdNormalQuantile_anti'`, `stdNormalCDF_panel'`: the local facts about `Φ` and `Φ⁻¹`, read
  off TauCeti's.
* `smoothInt_eq_smooth`, `smoothProb_eq_classProb`: the smoothed score and the class probability
  are TauCeti's `smooth` and `classProb`.
* `smoothCertified_iff_forall`: the local certificate is `SmoothCertified`.
* `stdGaussian_np_shift'`, `smoothing_probit_lipschitz'`, `smoothing_certified_of_le'`: the
  Neyman–Pearson shift, the probit's Lipschitz constant and the Cohen radius, read off
  `cdf_gaussianReal_sub_norm_div_le_smooth_add`, `lipschitzWith_quantile_gaussianReal_smooth`
  and `smoothCertified_of_lower_bound`. TauCeti's are stated on any finite-dimensional inner
  product space and need neither `Measurable f` nor the `hp` hypothesis (every class
  probability inside `(0, 1)`), so the primed forms drop them.

Opt-in, as `TauCetiBridge` is: no other proof module imports this file.
-/

open MeasureTheory ProbabilityTheory Set Metric
open TauCeti TauCeti.Probability TauCeti.Probability.RandomizedSmoothing

namespace Proofs
namespace SmoothingBridge

/-! ### `Φ` and `Φ⁻¹` -/

/-- `stdNormalCDF` is the CDF TauCeti states its Gaussian results on. -/
theorem stdNormalCDF_eq_cdf : stdNormalCDF = cdf (gaussianReal 0 1) :=
  rfl

/-- `stdNormalQuantile` is TauCeti's `Measure.quantile` of the standard normal, at every level:
inside `(0, 1)` both invert `Φ`, and outside it both take the junk value `0`. -/
theorem stdNormalQuantile_eq_quantile (p : ℝ) :
    stdNormalQuantile p = (gaussianReal 0 1).quantile p := by
  rcases le_or_gt p 0 with h0 | h0
  · rw [stdNormalQuantile_of_nonpos h0, Measure.quantile_of_nonpos _ h0]
  rcases lt_or_ge p 1 with h1 | h1
  · -- both are the inverse of the strictly monotone `Φ` at `p`
    have hp : p ∈ Ioo (0 : ℝ) 1 := ⟨h0, h1⟩
    apply stdNormalCDF_strictMono.injective
    rw [stdNormalCDF_quantile hp, stdNormalCDF_eq_cdf,
      cdf_quantile_gaussianReal 0 one_ne_zero hp]
  · -- `Φ < 1 ≤ p` everywhere: the local set is all of `ℝ`, TauCeti's is empty
    have hloc : {t | stdNormalCDF t < p} = univ :=
      eq_univ_of_forall fun t => (stdNormalCDF_mem_Ioo t).2.trans_le h1
    have htc : {x : ℝ | p ≤ cdf (gaussianReal 0 1) x} = ∅ :=
      eq_empty_of_forall_notMem fun x hx =>
        absurd (h1.trans hx) (not_le.mpr (stdNormalCDF_mem_Ioo x).2)
    rw [stdNormalQuantile, hloc, Real.sSup_univ, Measure.quantile_def, htc, Real.sInf_empty]

/-- `Φ(-t) = 1 - Φ(t)`, read off TauCeti's `cdf_gaussianReal_zero_one_neg`. -/
theorem stdNormalCDF_neg' (t : ℝ) : stdNormalCDF (-t) = 1 - stdNormalCDF t :=
  cdf_gaussianReal_zero_one_neg t

/-- `Φ (Φ⁻¹ p) = p` on `(0, 1)`, read off TauCeti's `cdf_quantile_gaussianReal`. -/
theorem stdNormalCDF_quantile' {p : ℝ} (hp : p ∈ Ioo (0 : ℝ) 1) :
    stdNormalCDF (stdNormalQuantile p) = p := by
  rw [stdNormalQuantile_eq_quantile]
  exact cdf_quantile_gaussianReal 0 one_ne_zero hp

/-- `Φ⁻¹ (Φ s) = s`, read off TauCeti's `quantile_cdf_gaussianReal`. -/
theorem stdNormalQuantile_cdf' (s : ℝ) : stdNormalQuantile (stdNormalCDF s) = s := by
  rw [stdNormalQuantile_eq_quantile]
  exact quantile_cdf_gaussianReal 0 one_ne_zero s

/-- `Φ⁻¹ (1 - q) = -Φ⁻¹ q` on `(0, 1)`, read off TauCeti's `quantile_gaussianReal_one_sub`. -/
theorem stdNormalQuantile_anti' {q : ℝ} (hq : q ∈ Ioo (0 : ℝ) 1) :
    stdNormalQuantile (1 - q) = -stdNormalQuantile q := by
  rw [stdNormalQuantile_eq_quantile, stdNormalQuantile_eq_quantile,
    quantile_gaussianReal_one_sub 0 1 hq]
  ring

/-- The one-panel bound behind the decimal grid, `Φ b ≤ Φ a + (b - a) φ(a)` for `0 ≤ a ≤ b`,
read off TauCeti's `cdf_gaussianReal_sub_le_sub_mul_gaussianPDFReal`. -/
theorem stdNormalCDF_panel' {a b : ℝ} (h0 : 0 ≤ a) (hab : a ≤ b) :
    stdNormalCDF b ≤ stdNormalCDF a + (b - a) * gaussianPDFReal 0 1 a := by
  have h := cdf_gaussianReal_sub_le_sub_mul_gaussianPDFReal 0 1 h0 hab
  rw [stdNormalCDF_eq_cdf]
  linarith

/-! ### The smoothed score, the class probability and the certificate -/

section Smoothing

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E]

omit [BorelSpace E] in
/-- The smoothed score, as the local theorems write it, is TauCeti's `smooth`. -/
theorem smoothInt_eq_smooth (σ : ℝ) (f : E → ℝ) (x : E) :
    (∫ z, f (x + σ • z) ∂(stdGaussian E)) = smooth σ f x :=
  (smooth_def σ f x).symm

/-- The class probability, as the local theorems write it (the integral of a `0`/`1` vote), is
TauCeti's `classProb`. -/
theorem smoothProb_eq_classProb {ι : Type*} [MeasurableSpace ι] [MeasurableSingletonClass ι]
    [DecidableEq ι] {C : E → ι} (hC : Measurable C) (σ : ℝ) (c : ι) (x : E) :
    (∫ z, (if C (x + σ • z) = c then (1 : ℝ) else 0) ∂(stdGaussian E)) = classProb σ C c x := by
  rw [classProb_eq_smooth hC, smooth_def]
  refine integral_congr_ae (Filter.Eventually.of_forall fun z => ?_)
  by_cases h : C (x + σ • z) = c <;> simp [Set.indicator, h]

/-- The local certificate, "every `‖δ‖ < R` keeps class `A` the strict argmax of the smoothed
votes", is TauCeti's `SmoothCertified`. -/
theorem smoothCertified_iff_forall {ι : Type*} [MeasurableSpace ι] [MeasurableSingletonClass ι]
    [DecidableEq ι] {C : E → ι} (hC : Measurable C) (σ : ℝ) (x : E) (A : ι) (R : ℝ) :
    SmoothCertified σ C x A R ↔
      ∀ δ : E, ‖δ‖ < R → ∀ j, j ≠ A →
        (∫ z, (if C (x + δ + σ • z) = j then (1 : ℝ) else 0) ∂(stdGaussian E))
          < ∫ z, (if C (x + δ + σ • z) = A then (1 : ℝ) else 0) ∂(stdGaussian E) := by
  simp only [smoothProb_eq_classProb hC]
  exact smoothCertified_iff

/-- **The Neyman–Pearson shift**, read off TauCeti's
`cdf_gaussianReal_sub_norm_div_le_smooth_add` at `σ = 1`. On any finite-dimensional inner
product space, with no measurability hypothesis on `f`. -/
theorem stdGaussian_np_shift' {f : E → ℝ} (hf0 : ∀ z, 0 ≤ f z) (hf1 : ∀ z, f z ≤ 1)
    {δ : E} {t : ℝ} (hp : stdNormalCDF t ≤ ∫ z, f z ∂(stdGaussian E)) :
    stdNormalCDF (t - ‖δ‖) ≤ ∫ z, f (z + δ) ∂(stdGaussian E) := by
  rw [stdNormalCDF_eq_cdf] at hp ⊢
  have hp' : cdf (gaussianReal 0 1) t ≤ smooth 1 f 0 := by
    simpa [smooth_def] using hp
  have h := cdf_gaussianReal_sub_norm_div_le_smooth_add hf0 hf1 one_ne_zero hp' δ
  simpa [smooth_def, add_comm] using h

/-- **The smoothed probit is `1/σ`-Lipschitz**, read off TauCeti's
`lipschitzWith_quantile_gaussianReal_smooth`. -/
theorem smoothing_probit_lipschitz' {σ : ℝ} (hσ : 0 < σ) {f : E → ℝ}
    (hf0 : ∀ z, 0 ≤ f z) (hf1 : ∀ z, f z ≤ 1)
    (hp : ∀ x : E, (∫ z, f (x + σ • z) ∂(stdGaussian E)) ∈ Ioo (0 : ℝ) 1) :
    LipschitzL2 (1 / σ) (fun x => stdNormalQuantile (∫ z, f (x + σ • z) ∂(stdGaussian E))) := by
  have h := lipschitzWith_quantile_gaussianReal_smooth hσ.ne' hf0 hf1
    (fun x => by rw [← smoothInt_eq_smooth]; exact hp x)
  have hK : ((|σ|⁻¹.toNNReal : NNReal) : ℝ) = 1 / σ := by
    rw [abs_of_pos hσ, Real.coe_toNNReal _ (inv_nonneg.mpr hσ.le), one_div]
  rw [← hK, lipschitzL2_iff_lipschitzWith]
  simpa only [stdNormalQuantile_eq_quantile, smoothInt_eq_smooth] using h

/-- **The Cohen radius from a lower bound on the top class**, read off TauCeti's
`smoothCertified_of_lower_bound`. The local `smoothing_certified_of_le` is this at
`E = EuclideanSpace ℝ (Fin (n + 1))`, `ι = Fin k`; TauCeti's needs no `hp`. A level `q ≤ 0`
gives radius `0` and certifies vacuously. -/
theorem smoothing_certified_of_le' {ι : Type*} [MeasurableSpace ι] [MeasurableSingletonClass ι]
    [DecidableEq ι] {σ : ℝ} (hσ : 0 < σ) {C : E → ι} (hC : Measurable C)
    {x δ : E} {i : ι} {q : ℝ} (hq1 : q < 1)
    (hq : q ≤ ∫ z, (if C (x + σ • z) = i then (1 : ℝ) else 0) ∂(stdGaussian E))
    (hδ : ‖δ‖ < σ * stdNormalQuantile q) :
    ∀ j, j ≠ i →
      (∫ z, (if C (x + δ + σ • z) = j then (1 : ℝ) else 0) ∂(stdGaussian E))
        < ∫ z, (if C (x + δ + σ • z) = i then (1 : ℝ) else 0) ∂(stdGaussian E) := by
  rcases le_or_gt q 0 with h0 | h0
  · -- radius `σ · 0`: no `δ` has negative norm
    rw [stdNormalQuantile_of_nonpos h0, mul_zero] at hδ
    exact absurd hδ (not_lt.mpr (norm_nonneg δ))
  · rw [smoothProb_eq_classProb hC] at hq
    rw [stdNormalQuantile_eq_quantile] at hδ
    exact (smoothCertified_iff_forall hC σ x i _).mp
      (smoothCertified_of_lower_bound hσ.le hC ⟨h0, hq1⟩ hq) δ hδ

end Smoothing

end SmoothingBridge
end Proofs
