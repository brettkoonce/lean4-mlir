module

public import LeanMlir.Proofs.Certificates.Smoothing.Gaussian
public import LeanMlir.Proofs.Certificates.Smoothing.PhiBounds
public import LeanMlir.Proofs.Certificates.Smoothing.CP
public import TauCeti.Probability.Distributions.Gaussian.Quantile
public import TauCeti.Probability.RandomizedSmoothing.CertifiedRadius
public import TauCeti.Probability.RandomizedSmoothing.Lipschitz
public import TauCeti.Probability.RandomizedSmoothing.MonteCarlo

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

* `binomTail_eq_tail`, `cpLower_eq_cpLower`, `sum_ite_eq_hitCount`: the binomial tail, the
  Clopper–Pearson lower bound and the vote count are TauCeti's `tail`, `cpLower` and `hitCount`.
  The two `cpLower`s are an infimum and a supremum and agree for `α < 1` and `k ≤ N`; outside
  that range they do NOT (at `α ≥ 1` ours is `0` and TauCeti's is `1`).
* `smoothCertified_cp`, `smoothing_cp_certified'`: the exact Clopper–Pearson guarantee, read off
  `measureReal_certifyFailure_le`, in TauCeti's vocabulary and in ours.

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

/-! ### Clopper–Pearson -/

/-- `binomTail` is TauCeti's binomial `tail`, on the unit interval. -/
theorem binomTail_eq_tail (N k : ℕ) (q : unitInterval) :
    binomTail N k q = RandomizedSmoothing.tail N k q := by
  rw [tail_eq_sum, binomTail]

/-- The two Clopper–Pearson lower bounds agree for `α < 1` and `k ≤ N`. Ours is the infimum
of the success probabilities whose tail exceeds `α`, TauCeti's the supremum of those whose tail
does not; the tail is monotone, and at `q = 1` it is `1 > α`, so the two sets split `[0, 1]`. -/
theorem cpLower_eq_cpLower {α : ℝ} (hα : α < 1) {N k : ℕ} (hk : k ≤ N) :
    Proofs.cpLower α N k = RandomizedSmoothing.cpLower α N k := by
  set S : Set ℝ := {q | q ∈ Icc (0 : ℝ) 1 ∧ α < binomTail N k q} with hS
  have hbdd : BddBelow S := ⟨0, fun q hq => hq.1.1⟩
  have h1S : (1 : ℝ) ∈ S := by
    refine ⟨⟨zero_le_one, le_rfl⟩, ?_⟩
    have h : binomTail N k ((1 : unitInterval) : ℝ) = 1 := by
      rw [binomTail_eq_tail, tail_prob_one hk]
    change α < binomTail N k ((1 : unitInterval) : ℝ)
    rw [h]
    exact hα
  have hloc : Proofs.cpLower α N k = sInf S := rfl
  have hloc0 : 0 ≤ Proofs.cpLower α N k := hloc ▸ le_csInf ⟨1, h1S⟩ fun q hq => hq.1.1
  have hloc1 : Proofs.cpLower α N k ≤ 1 := hloc ▸ csInf_le hbdd h1S
  apply le_antisymm
  · -- a level strictly between the two would be admissible for TauCeti's, above its supremum
    by_contra hlt
    obtain ⟨r, hr1, hr2⟩ := exists_between (not_le.mp hlt)
    have hr0 : 0 ≤ r := (RandomizedSmoothing.cpLower_nonneg α N k).trans hr1.le
    have hrI : r ∈ Icc (0 : ℝ) 1 := ⟨hr0, hr2.le.trans hloc1⟩
    have htail : RandomizedSmoothing.tail N k ⟨r, hrI⟩ ≤ α := by
      rw [← binomTail_eq_tail]
      exact binomTail_le_of_lt_cpLower hrI hr2
    exact absurd (RandomizedSmoothing.le_cpLower_of_tail_le htail) (not_le.mpr hr1)
  · -- every level TauCeti admits lies below every level ours admits
    rw [cpLower_def]
    refine Real.sSup_le ?_ hloc0
    rintro _ ⟨q, hq, rfl⟩
    rw [hloc]
    refine le_csInf ⟨1, h1S⟩ fun s hs => ?_
    by_contra hlt
    have hsq : (⟨s, hs.1⟩ : unitInterval) ≤ q := Subtype.coe_le_coe.1 (not_le.mp hlt).le
    have h := (monotone_tail N k hsq).trans hq
    rw [← binomTail_eq_tail] at h
    exact absurd hs.2 (not_lt.mpr h)

section CP

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E] {ι : Type*} [MeasurableSpace ι] [MeasurableSingletonClass ι]

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [MeasurableSpace E]
  [BorelSpace E] [MeasurableSpace ι] [MeasurableSingletonClass ι] in
/-- The vote count, as the local theorems write it, is TauCeti's `hitCount`. -/
theorem sum_ite_eq_hitCount {E : Type*} [Add E] [SMul ℝ E] [DecidableEq ι] {N : ℕ} (σ : ℝ)
    (C : E → ι) (x : E) (y : ι) (ω : Fin N → E) :
    (∑ i, if C (x + σ • ω i) = y then 1 else 0) = RandomizedSmoothing.hitCount σ C x y ω := by
  rw [hitCount_def, Finset.card_filter]

/-- The standard normal quantile is nonpositive at every level up to `1/2`. -/
theorem quantile_gaussianReal_nonpos_of_le_half {c : ℝ} (hc : c ≤ 1 / 2) :
    (gaussianReal 0 1).quantile c ≤ 0 := by
  rcases le_or_gt c 0 with h0 | h0
  · rw [Measure.quantile_of_nonpos _ h0]
  · have hhalf : (gaussianReal 0 1).quantile (1 / 2) = 0 := by
      have h := quantile_cdf_gaussianReal 0 one_ne_zero (0 : ℝ)
      rwa [cdf_gaussianReal_self 0 one_ne_zero] at h
    have hmono := Measure.monotoneOn_quantile (gaussianReal 0 1)
      (show c ∈ Ioo (0 : ℝ) 1 from ⟨h0, by linarith⟩)
      (show (1 / 2 : ℝ) ∈ Ioo (0 : ℝ) 1 by norm_num) hc
    exact hmono.trans hhalf.le

/-- **The exact Clopper–Pearson guarantee, in TauCeti's vocabulary.** With probability at least
`1 - α` over `N` Gaussian samples, class `A` is certified at the radius `σ Φ⁻¹ (cpLower …)`.
Read off `measureReal_certifyFailure_le`: TauCeti counts a failure only when the bound exceeds
`1/2`, and below that the radius is nonpositive and certifies vacuously. -/
theorem smoothCertified_cp {σ : ℝ} (hσ : 0 ≤ σ) {C : E → ι} (hC : Measurable C) (x : E) (A : ι)
    (N : ℕ) {α : ℝ} (hα : 0 ≤ α) :
    1 - α ≤ (Measure.pi fun _ : Fin N => stdGaussian E).real
      {ω | SmoothCertified σ C x A (σ * (gaussianReal 0 1).quantile
        (RandomizedSmoothing.cpLower α N (RandomizedSmoothing.hitCount σ C x A ω)))} := by
  have hfail := measureReal_certifyFailure_le hC σ x A N hα
  have hcompl : (Measure.pi fun _ : Fin N => stdGaussian E).real (certifyFailure σ C x A α N)ᶜ
      = 1 - (Measure.pi fun _ : Fin N => stdGaussian E).real (certifyFailure σ C x A α N) :=
    probReal_compl_eq_one_sub (measurableSet_certifyFailure hC σ x A α N)
  have hsub : (certifyFailure σ C x A α N)ᶜ ⊆
      {ω | SmoothCertified σ C x A (σ * (gaussianReal 0 1).quantile
        (RandomizedSmoothing.cpLower α N (RandomizedSmoothing.hitCount σ C x A ω)))} := by
    intro ω hω
    rw [mem_compl_iff, mem_certifyFailure_iff, not_and, not_not] at hω
    rcases lt_or_ge (1 / 2 : ℝ)
      (RandomizedSmoothing.cpLower α N (RandomizedSmoothing.hitCount σ C x A ω)) with h | h
    · exact hω h
    · exact smoothCertified_of_nonpos
        (mul_nonpos_of_nonneg_of_nonpos hσ (quantile_gaussianReal_nonpos_of_le_half h))
  calc 1 - α ≤ 1 - (Measure.pi fun _ : Fin N => stdGaussian E).real
        (certifyFailure σ C x A α N) := by linarith
    _ = _ := hcompl.symm
    _ ≤ _ := measureReal_mono hsub

/-- **The exact Clopper–Pearson guarantee, in the local vocabulary.** The local
`smoothing_cp_certified` is this at `E = EuclideanSpace ℝ (Fin (n + 1))`, `ι = Fin k`, with the
extra hypothesis `hp`; here it is `smoothCertified_cp` with the two `cpLower`s matched, which
needs `α < 1` (at `α ≥ 1` the bound `1 - α ≤ …` is trivial). -/
theorem smoothing_cp_certified' [DecidableEq ι] {σ : ℝ} (hσ : 0 < σ) {C : E → ι}
    (hC : Measurable C) (x : E) (y : ι) (N : ℕ) {α : ℝ} (hα : 0 ≤ α) (hα1 : α < 1) :
    1 - α ≤ (Measure.pi fun _ : Fin N => stdGaussian E).real
      {ω | ∀ δ : E, ‖δ‖ < σ * stdNormalQuantile
          (Proofs.cpLower α N (∑ i, if C (x + σ • ω i) = y then 1 else 0)) →
        ∀ j, j ≠ y →
          (∫ z, (if C (x + δ + σ • z) = j then (1 : ℝ) else 0) ∂(stdGaussian E))
            < ∫ z, (if C (x + δ + σ • z) = y then (1 : ℝ) else 0) ∂(stdGaussian E)} := by
  refine (smoothCertified_cp hσ.le hC x y N hα).trans (measureReal_mono fun ω hω => ?_)
  rw [mem_ofPred_eq] at hω ⊢
  rw [sum_ite_eq_hitCount, cpLower_eq_cpLower hα1 (hitCount_le σ C x y ω),
    stdNormalQuantile_eq_quantile]
  exact (smoothCertified_iff_forall hC σ x y _).mp hω

end CP

end SmoothingBridge
end Proofs
