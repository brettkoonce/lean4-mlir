module

public import LeanMlir.Proofs.Foundation.Muon.NewtonSchulz
public import TauCeti.Analysis.InnerProductSpace.Polar.NewtonSchulz
public import TauCeti.Analysis.SpectralSteepestDescent.Descent

@[expose] public section

/-!
# Muon's Newton–Schulz iteration ↔ TauCeti bridge

`Foundation/Muon/NewtonSchulz` states the iteration on square real matrices handed over in
singular value decomposition coordinates, `X = U (diagonal σ) Vᵀ`: `nsStep a b c` acts on `σ` by
the scalar map `nsScalar a b c`. It proves convergence to `U Vᵀ` for the cubic and for Higham's
quintic when every `σᵢ` lies in `(0, 1]`, and for Muon's tuned quintic a five-step bound at the
single point `σ = 1/2`.

TauCeti states the same iteration twice. `Analysis/SpecialFunctions/NewtonSchulz` has the scalar
maps as `oddScalar c`, with the cubic on `(0, √3)`, the error recursions, and for Muon's quintic
an invariant band `[17/25, 5/4]` that every orbit from `[1/270, 5/4]` has entered by step five.
`Analysis/InnerProductSpace/Polar/NewtonSchulz` has the step as `oddStep c` on any linear map
between finite-dimensional inner product spaces, with no decomposition handed over and no rank
assumption. `Analysis/SpectralSteepestDescent/Descent` has the descent inequality for a step
direction of bounded operator norm that captures a fraction of the nuclear norm.

The lemmas here match the two, in the style of `Certificates/TauCetiBridge`:

* `nsScalar_eq_oddScalar`, `gCubic_eq`, `q5Scalar_eq`, `qScalar_eq`: the scalar maps are
  `oddScalar` at `![a, b, c]`, `cubicCoeffs`, `quinticCoeffs` and `muonCoeffs`.
* `gCubic_iterate_tendsto_one_of_lt_sqrt_three`, `one_sub_gCubic_iterate_succ_le`,
  `one_sub_q5Scalar_le`: the cubic converges from all of `(0, √3)`, quadratically, and the
  quintic's defect is cubic. Read off `tendsto_cubic_iterate`, `one_sub_cubic_iterate_succ_le`
  and `one_sub_oddScalar_quinticCoeffs_le`.
* `qScalar_mapsTo_band`, `qScalar_iterate_five_mem_band`, `qScalar_iterate_mem_band`: the band of
  Muon's quintic, on an interval. Read off `mapsTo_oddScalar_muonCoeffs_Icc`,
  `muon_iterate_five_mem_Icc` and `muon_iterate_mem_Icc`.
* `nsStep_cubic_iterate_tendsto_polar_of_lt_sqrt_three`, `nsStep_muon_iterate_five_band`: the
  two lifted to matrices in decomposition coordinates.
* `toEuclideanLin_nsStep`, `toEuclideanLin_nsStep_iterate`, `toEuclideanLin_muonStep_iterate`:
  as a linear map on `EuclideanSpace`, `nsStep a b c` is TauCeti's `oddStep ![a, b, c]`.
* `opNorm_nsStep_iterate_sub_polarFactor`, `tendsto_nsStep_cubic_iterate_polarFactor`,
  `tendsto_nsStep_q5_iterate_polarFactor`: so the error formula and the convergence hold of
  every square matrix, rank-deficient ones included, with the polar factor TauCeti's.
* `opNorm_muon_iterate_five_le`, `opNorm_muon_iterate_five_sub_polarFactor_le`,
  `nuclear_le_traceInner_muon_iterate_five`: five steps of Muon's quintic from a map whose
  nonzero singular values lie in `[1/270, 5/4]` give a direction of operator norm at most `5/4`,
  within `8/25` of the polar factor, that captures `17/25` of the nuclear norm.
* `muon_five_descent`: so TauCeti's `spectral_descent` holds of it with `κ = 17/25`, `ρ = 5/4`.

Opt-in: no other proof module imports this file.
-/

open Filter Set Topology
open scoped Matrix

namespace Proofs
namespace MuonBridge

open MuonNewtonSchulz

/-! ### The scalar maps -/

/-- `nsScalar a b c` is TauCeti's odd polynomial with coefficients `![a, b, c]`. -/
theorem nsScalar_eq_oddScalar (a b c : ℝ) : nsScalar a b c = TauCeti.oddScalar ![a, b, c] := by
  funext t
  simp [nsScalar, TauCeti.oddScalar_def, Fin.sum_univ_three, add_assoc]

/-- The cubic is TauCeti's `oddScalar cubicCoeffs`. -/
theorem gCubic_eq : gCubic = TauCeti.oddScalar TauCeti.cubicCoeffs := by
  funext t
  rw [TauCeti.oddScalar_cubicCoeffs, gCubic]

/-- Higham's quintic is TauCeti's `oddScalar quinticCoeffs`. -/
theorem q5Scalar_eq : q5Scalar = TauCeti.oddScalar TauCeti.quinticCoeffs := by
  funext t
  rw [TauCeti.oddScalar_quinticCoeffs, q5Scalar, nsScalar]
  ring

/-- Muon's tuned quintic is TauCeti's `oddScalar muonCoeffs`. -/
theorem qScalar_eq : qScalar = TauCeti.oddScalar TauCeti.muonCoeffs := by
  funext t
  rw [TauCeti.oddScalar_muonCoeffs, qScalar, nsScalar]
  norm_num
  ring

/-- The coefficient vector of Muon's tuned quintic is TauCeti's `muonCoeffs`. -/
theorem muonCoeffs_eq : ![(3.4445 : ℝ), -4.7750, 2.0315] = TauCeti.muonCoeffs := by
  rw [TauCeti.muonCoeffs_def]
  norm_num

/-- **The cubic converges from all of `(0, √3)`**, not only from `(0, 1]`. Read off TauCeti's
`tendsto_cubic_iterate`. -/
theorem gCubic_iterate_tendsto_one_of_lt_sqrt_three {t₀ : ℝ} (h : t₀ ∈ Ioo 0 √3) :
    Tendsto (fun k => gCubic^[k] t₀) atTop (𝓝 1) := by
  rw [gCubic_eq]
  exact TauCeti.tendsto_cubic_iterate h

/-- **The cubic converges quadratically**: on `[0, 1]` the errors `eₖ = 1 − gCubic^[k] t₀`
satisfy `0 ≤ eₖ₊₁ ≤ (3/2) eₖ²`. Read off TauCeti's `one_sub_cubic_iterate_succ_le`. -/
theorem one_sub_gCubic_iterate_succ_le {t₀ : ℝ} (h : t₀ ∈ Icc 0 1) (k : ℕ) :
    0 ≤ 1 - gCubic^[k + 1] t₀ ∧ 1 - gCubic^[k + 1] t₀ ≤ 3 / 2 * (1 - gCubic^[k] t₀) ^ 2 := by
  rw [gCubic_eq]
  exact TauCeti.one_sub_cubic_iterate_succ_le h k

/-- **Higham's quintic has a cubic defect**: `1 − q₅(t) ≤ (5/2) (1 − t)³` on `[−4, 1]`. Read off
TauCeti's `one_sub_oddScalar_quinticCoeffs_le`. -/
theorem one_sub_q5Scalar_le {t : ℝ} (h : t ∈ Icc (-4) 1) :
    1 - q5Scalar t ≤ 5 / 2 * (1 - t) ^ 3 := by
  rw [q5Scalar_eq]
  exact TauCeti.one_sub_oddScalar_quinticCoeffs_le h

/-- **Muon's tuned quintic keeps the band `[17/25, 5/4]`.** Read off TauCeti's
`mapsTo_oddScalar_muonCoeffs_Icc`. -/
theorem qScalar_mapsTo_band : MapsTo qScalar (Icc (17 / 25) (5 / 4)) (Icc (17 / 25) (5 / 4)) := by
  rw [qScalar_eq]
  exact TauCeti.mapsTo_oddScalar_muonCoeffs_Icc

/-- **Five steps of Muon's tuned quintic take `[1/270, 5/4]` into the band `[17/25, 5/4]`.** The
interval form of `qScalar_iterate_band_half`. Read off TauCeti's `muon_iterate_five_mem_Icc`. -/
theorem qScalar_iterate_five_mem_band {s : ℝ} (hs : s ∈ Icc (1 / 270) (5 / 4)) :
    qScalar^[5] s ∈ Icc (17 / 25) (5 / 4) := by
  rw [qScalar_eq]
  exact TauCeti.muon_iterate_five_mem_Icc hs

/-- The orbit of `s ∈ (0, 5/4]` under Muon's tuned quintic lies in the band from step
`1 + ⌈log₃ (3 / (10 s))⌉₊` on. Read off TauCeti's `muon_iterate_mem_Icc`. -/
theorem qScalar_iterate_mem_band {s : ℝ} (hs : s ∈ Ioc 0 (5 / 4)) {k : ℕ}
    (hk : ⌈Real.logb 3 (3 / (10 * s))⌉₊ < k) : qScalar^[k] s ∈ Icc (17 / 25) (5 / 4) := by
  rw [qScalar_eq]
  exact TauCeti.muon_iterate_mem_Icc hs hk

/-! ### Matrices in decomposition coordinates -/

variable {n : ℕ}

/-- **The cubic matmul iteration converges to `U Vᵀ` whenever every `σᵢ` lies in `(0, √3)`.**
`nsStep_cubic_iterate_tendsto_polar` with the range of
`gCubic_iterate_tendsto_one_of_lt_sqrt_three`. -/
theorem nsStep_cubic_iterate_tendsto_polar_of_lt_sqrt_three
    (U V : Matrix (Fin n) (Fin n) ℝ) (σ : Fin n → ℝ)
    (hU : Uᵀ * U = 1) (hV : Vᵀ * V = 1) (hσ : ∀ i, σ i ∈ Ioo 0 √3) :
    Tendsto (fun k => (nsStep (3 / 2) (-1 / 2) 0)^[k] (U * Matrix.diagonal σ * Vᵀ))
      atTop (𝓝 (U * Vᵀ)) := by
  have hseq : (fun k => (nsStep (3 / 2) (-1 / 2) 0)^[k] (U * Matrix.diagonal σ * Vᵀ))
      = (fun k => U * Matrix.diagonal (fun i => gCubic^[k] (σ i)) * Vᵀ) := by
    funext k
    rw [nsStep_iterate_spectral _ _ _ U V σ hU hV k, ← gCubic_eq_nsScalar]
  have hpi : Tendsto (fun k => fun i => gCubic^[k] (σ i)) atTop (𝓝 (fun _ : Fin n => (1 : ℝ))) :=
    tendsto_pi_nhds.mpr fun i => gCubic_iterate_tendsto_one_of_lt_sqrt_three (hσ i)
  have hF : Continuous (fun d : Fin n → ℝ => U * Matrix.diagonal d * Vᵀ) :=
    (continuous_const.matrix_mul continuous_id.matrix_diagonal).matrix_mul continuous_const
  have hcomp := (hF.tendsto _).comp hpi
  rw [hseq, show U * Vᵀ = U * Matrix.diagonal (fun _ : Fin n => (1 : ℝ)) * Vᵀ from by
    rw [Matrix.diagonal_one, Matrix.mul_one]]
  exact hcomp

/-- **Five steps of Muon's tuned iteration land every singular value in `[17/25, 5/4]`**, for
`X = U (diagonal σ) Vᵀ` with every `σᵢ` in `[1/270, 5/4]`: the iterate is `U (diagonal d) Vᵀ`
with every `dᵢ` in the band. -/
theorem nsStep_muon_iterate_five_band
    (U V : Matrix (Fin n) (Fin n) ℝ) (σ : Fin n → ℝ)
    (hU : Uᵀ * U = 1) (hV : Vᵀ * V = 1) (hσ : ∀ i, σ i ∈ Icc (1 / 270) (5 / 4)) :
    ∃ d : Fin n → ℝ, (∀ i, d i ∈ Icc (17 / 25) (5 / 4)) ∧
      (nsStep 3.4445 (-4.7750) 2.0315)^[5] (U * Matrix.diagonal σ * Vᵀ)
        = U * Matrix.diagonal d * Vᵀ :=
  ⟨fun i => qScalar^[5] (σ i), fun i => qScalar_iterate_five_mem_band (hσ i),
    nsStep_iterate_spectral _ _ _ U V σ hU hV 5⟩

/-! ### The step as a linear map -/

/-- **`nsStep a b c` is TauCeti's `oddStep ![a, b, c]`** on the linear maps of `EuclideanSpace`. -/
theorem toEuclideanLin_nsStep (a b c : ℝ) (X : Matrix (Fin n) (Fin n) ℝ) :
    Matrix.toEuclideanLin (nsStep a b c X) =
      TauCeti.oddStep ![a, b, c] (Matrix.toEuclideanLin X) := by
  rw [TauCeti.oddStep_fin_three, ← Matrix.toEuclideanLin_conjTranspose_eq_adjoint,
    Matrix.conjTranspose_eq_transpose_of_trivial, nsStep]
  simp [Matrix.toLpLin_mul_same, LinearMap.comp_assoc]

/-- `k` steps of `nsStep a b c` are `k` steps of `oddStep ![a, b, c]`. -/
theorem toEuclideanLin_nsStep_iterate (a b c : ℝ) (k : ℕ) (X : Matrix (Fin n) (Fin n) ℝ) :
    Matrix.toEuclideanLin ((nsStep a b c)^[k] X) =
      (TauCeti.oddStep ![a, b, c])^[k] (Matrix.toEuclideanLin X) := by
  induction k with
  | zero => rfl
  | succ k ih => rw [Function.iterate_succ_apply', Function.iterate_succ_apply',
      toEuclideanLin_nsStep, ih]

/-- `k` steps of Muon's tuned iteration are `k` steps of `oddStep muonCoeffs`. -/
theorem toEuclideanLin_muonStep_iterate (k : ℕ) (X : Matrix (Fin n) (Fin n) ℝ) :
    Matrix.toEuclideanLin ((nsStep 3.4445 (-4.7750) 2.0315)^[k] X) =
      (TauCeti.oddStep TauCeti.muonCoeffs)^[k] (Matrix.toEuclideanLin X) := by
  rw [toEuclideanLin_nsStep_iterate, muonCoeffs_eq]

/-- **The operator-norm error of `k` Newton–Schulz steps**, for every square matrix: the largest
`|φ^[k](σᵢ) − 1|` over the nonzero singular values, `φ = nsScalar a b c`. Read off TauCeti's
`opNorm_oddStep_iterate_sub_polarFactor`. -/
theorem opNorm_nsStep_iterate_sub_polarFactor (a b c : ℝ) (k : ℕ)
    (X : Matrix (Fin n) (Fin n) ℝ) :
    TauCeti.UnitarilyInvariantSeminorm.opNorm ℝ _ _
        (Matrix.toEuclideanLin ((nsStep a b c)^[k] X) - (Matrix.toEuclideanLin X).polarFactor) =
      ⨆ i : Fin (Module.finrank ℝ (LinearMap.range (Matrix.toEuclideanLin X))),
        |(nsScalar a b c)^[k] ((Matrix.toEuclideanLin X).singularValues i) - 1| := by
  rw [toEuclideanLin_nsStep_iterate, TauCeti.opNorm_oddStep_iterate_sub_polarFactor,
    nsScalar_eq_oddScalar]

/-- **The cubic matmul iteration converges to the polar factor of every square matrix whose
singular values are below `√3`**, rank-deficient ones included. Read off TauCeti's
`tendsto_oddStep_cubicCoeffs_iterate`. -/
theorem tendsto_nsStep_cubic_iterate_polarFactor (X : Matrix (Fin n) (Fin n) ℝ)
    (h : ∀ i, (Matrix.toEuclideanLin X).singularValues i < √3) :
    Tendsto (fun k => LinearMap.toContinuousLinearMap
        (Matrix.toEuclideanLin ((nsStep (3 / 2) (-1 / 2) 0)^[k] X))) atTop
      (𝓝 (LinearMap.toContinuousLinearMap (Matrix.toEuclideanLin X).polarFactor)) := by
  have hc : TauCeti.oddStep ![(3 / 2 : ℝ), -1 / 2, 0] (𝕜 := ℝ)
      (E := EuclideanSpace ℝ (Fin n)) (F := EuclideanSpace ℝ (Fin n)) =
      TauCeti.oddStep TauCeti.cubicCoeffs := by
    funext Y
    simp [TauCeti.oddStep_def, Fin.sum_univ_three, Fin.sum_univ_two, TauCeti.cubicCoeffs_def]
  simp only [toEuclideanLin_nsStep_iterate, hc]
  exact TauCeti.tendsto_oddStep_cubicCoeffs_iterate _ h

/-- **Higham's quintic matmul iteration converges to the polar factor of every square matrix whose
singular values are at most `1`.** Read off TauCeti's `tendsto_oddStep_quinticCoeffs_iterate`. -/
theorem tendsto_nsStep_q5_iterate_polarFactor (X : Matrix (Fin n) (Fin n) ℝ)
    (h : ∀ i, (Matrix.toEuclideanLin X).singularValues i ≤ 1) :
    Tendsto (fun k => LinearMap.toContinuousLinearMap
        (Matrix.toEuclideanLin ((nsStep (15 / 8) (-5 / 4) (3 / 8))^[k] X))) atTop
      (𝓝 (LinearMap.toContinuousLinearMap (Matrix.toEuclideanLin X).polarFactor)) := by
  have hc : ![(15 / 8 : ℝ), -5 / 4, 3 / 8] = TauCeti.quinticCoeffs := by
    rw [TauCeti.quinticCoeffs_def]
  simp only [toEuclideanLin_nsStep_iterate, hc]
  exact TauCeti.tendsto_oddStep_quinticCoeffs_iterate _ h

/-! ### Muon's five steps as a descent direction -/

section Descent

open TauCeti.UnitarilyInvariantSeminorm

variable {E F : Type*}
  [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F] [FiniteDimensional ℝ F]

/-- Five steps of Muon's quintic take a nonzero singular value in `[1/270, 5/4]` into the band. -/
private theorem muon_five_mem {X : E →ₗ[ℝ] F}
    (hσ : ∀ i, X.singularValues i ≠ 0 → X.singularValues i ∈ Icc (1 / 270 : ℝ) (5 / 4))
    (i : Fin (Module.finrank ℝ (LinearMap.range X))) :
    (TauCeti.oddScalar TauCeti.muonCoeffs)^[5] (X.singularValues i) ∈ Icc (17 / 25 : ℝ) (5 / 4) :=
  TauCeti.muon_iterate_five_mem_Icc
    (hσ i (X.singularValues_ne_zero_iff_lt_finrank_range.2 i.2))

/-- **Five steps of Muon's quintic have operator norm at most `5/4`**, from a map whose nonzero
singular values lie in `[1/270, 5/4]`. -/
theorem opNorm_muon_iterate_five_le {X : E →ₗ[ℝ] F}
    (hσ : ∀ i, X.singularValues i ≠ 0 → X.singularValues i ∈ Icc (1 / 270 : ℝ) (5 / 4)) :
    opNorm ℝ E F ((TauCeti.oddStep TauCeti.muonCoeffs)^[5] X) ≤ 5 / 4 := by
  rw [TauCeti.opNorm_oddStep_iterate]
  refine Real.iSup_le (fun i => ?_) (by norm_num)
  have h := muon_five_mem hσ i
  exact abs_le.2 ⟨by linarith [h.1], h.2⟩

/-- **Five steps of Muon's quintic are within `8/25` of the polar factor** in operator norm, from
a map whose nonzero singular values lie in `[1/270, 5/4]`. -/
theorem opNorm_muon_iterate_five_sub_polarFactor_le {X : E →ₗ[ℝ] F}
    (hσ : ∀ i, X.singularValues i ≠ 0 → X.singularValues i ∈ Icc (1 / 270 : ℝ) (5 / 4)) :
    opNorm ℝ E F ((TauCeti.oddStep TauCeti.muonCoeffs)^[5] X - X.polarFactor) ≤ 8 / 25 := by
  rw [TauCeti.opNorm_oddStep_iterate_sub_polarFactor]
  refine Real.iSup_le (fun i => ?_) (by norm_num)
  have h := muon_five_mem hσ i
  exact abs_le.2 ⟨by linarith [h.1], by linarith [h.2]⟩

/-- **Five steps of Muon's quintic capture `17/25` of the nuclear norm**: the trace pairing of
`X` with the five-step iterate is at least `(17/25) ‖X‖₁`, for a map whose nonzero singular values
lie in `[1/270, 5/4]`. -/
theorem nuclear_le_traceInner_muon_iterate_five {X : E →ₗ[ℝ] F}
    (hσ : ∀ i, X.singularValues i ≠ 0 → X.singularValues i ∈ Icc (1 / 270 : ℝ) (5 / 4)) :
    17 / 25 * nuclear ℝ E F X ≤
      LinearMap.traceInner X ((TauCeti.oddStep TauCeti.muonCoeffs)^[5] X) := by
  rw [LinearMap.traceInner_comm, TauCeti.traceInner_oddStep_iterate, nuclear_apply, Finsupp.sum,
    LinearMap.support_singularValues, Finset.mul_sum]
  refine Finset.sum_le_sum fun i hi => ?_
  have h := muon_five_mem hσ ⟨i, Finset.mem_range.1 hi⟩
  rw [mul_comm]
  exact mul_le_mul_of_nonneg_left h.1 (X.singularValues_nonneg i)

/-- **Muon's five-step direction descends.** Let `G = c • X` with `c ≥ 0` be the gradient of `f`
at `W` for the trace pairing, where the nonzero singular values of the normalized gradient `X`
lie in `[1/270, 5/4]`, and let `D` be five steps of Muon's quintic from `X`. If the derivative of
`f` is `L`-Lipschitz along the segment from `W` to `W − η D`, then

`f (W − η D) ≤ f W − (17/25) η ‖G‖₁ + (L / 2) η² (5/4)²`.

TauCeti's `spectral_descent` at `κ = 17/25`, `ρ = 5/4`. -/
theorem muon_five_descent {f : (E →L[ℝ] F) → ℝ} {W : E →L[ℝ] F} {G X : E →ₗ[ℝ] F}
    {c L η : ℝ} (hc : 0 ≤ c) (hGX : G = c • X)
    (hσ : ∀ i, X.singularValues i ≠ 0 → X.singularValues i ∈ Icc (1 / 270 : ℝ) (5 / 4))
    (hη : 0 ≤ η) (hL₀ : 0 ≤ L)
    (hG : ∀ Z : E →L[ℝ] F, fderiv ℝ f W Z = LinearMap.traceInner G (Z : E →ₗ[ℝ] F))
    (hf : ∀ y ∈ segment ℝ W (W - η • LinearMap.toContinuousLinearMap
        ((TauCeti.oddStep TauCeti.muonCoeffs)^[5] X)), DifferentiableAt ℝ f y)
    (hL : ∀ y ∈ segment ℝ W (W - η • LinearMap.toContinuousLinearMap
        ((TauCeti.oddStep TauCeti.muonCoeffs)^[5] X)),
      ‖fderiv ℝ f y - fderiv ℝ f W‖ ≤ L * ‖y - W‖) :
    f (W - η • LinearMap.toContinuousLinearMap ((TauCeti.oddStep TauCeti.muonCoeffs)^[5] X)) ≤
      f W - η * (17 / 25) * nuclear ℝ E F G + L / 2 * η ^ 2 * (5 / 4) ^ 2 := by
  refine TauCeti.spectral_descent hη hL₀ hG (opNorm_muon_iterate_five_le hσ) ?_ hf hL
  have hk := mul_le_mul_of_nonneg_left (nuclear_le_traceInner_muon_iterate_five hσ) hc
  have hn : nuclear ℝ E F G = c * nuclear ℝ E F X := by
    rw [hGX, map_smul_eq_mul, Real.norm_of_nonneg hc]
  have ht : LinearMap.traceInner G ((TauCeti.oddStep TauCeti.muonCoeffs)^[5] X) =
      c * LinearMap.traceInner X ((TauCeti.oddStep TauCeti.muonCoeffs)^[5] X) := by
    rw [hGX]
    exact LinearMap.traceInner_smul_left X _ c
  rw [hn, ht]
  linarith

end Descent

end MuonBridge
end Proofs
