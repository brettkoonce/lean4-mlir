module

public import LeanMlir.Proofs.Certificates.IntervalBound
public import TauCeti.Analysis.NeuralNetwork.Robustness.IntervalBound
public import TauCeti.Analysis.NeuralNetwork.Robustness.ProductBound
public import TauCeti.Analysis.Matrix.L2OpNorm
public import TauCeti.Analysis.NeuralNetwork.Robustness.LipSDP.Basic
public import LeanMlir.Proofs.Certificates.LipschitzCert.PairSDP

@[expose] public section

/-!
# `Proofs.Robustness` ↔ TauCeti robustness bridge

The certificate engines in `Certificates/` state their layers and certificates on their own
types. `denseE W` takes a weight table `W : Fin k → Fin n → ℝ` on `EuclideanSpace`, and
`CertifiedAt` / `CertifiedAtLinf` quantify over a perturbation `δ`. TauCeti's
`Analysis/NeuralNetwork/Robustness` states the same mathematics on `Matrix`, on `Fin n → ℝ`,
and on a target set: `CertifiedOn f S i`, with `S` a ball or a box.

The lemmas here match the two vocabularies, so a certificate can be read off a TauCeti theorem
without re-deriving it:

* `denseE_eq_mulVec`, `reluE_eq`: the layers are Mathlib's `*ᵥ` and TauCeti's `max 0`, through
  `WithLp.toLp` / `WithLp.ofLp`.
* `certifiedAt_iff_certifiedOn_ball`, `certifiedAtLinf_iff_certifiedOn_Icc`: the two
  certificates are `CertifiedOn` on the open L2 ball and on the L∞ box.
* `denseLo_eq_ibpAffine_fst`, `denseHi_eq_ibpAffine_snd`: the sign-split interval images are
  TauCeti's centre-and-radius `ibpAffine` at zero bias, for every box. They need no `lo ≤ hi`.
* `mlp2Spec`, `mlp2Weights`, `mlp2_eq_realizeWeights`, `mlp2_ibpBounds`: the one-hidden-layer
  net `denseE W2 ∘ reluE ∘ denseE W1` is a two-layer TauCeti `MLPSpec` with ReLU hidden
  activation and zero biases, and its interval bounds are ours.
* `ibp2_certifiedAtLinf`, `CertifiedAt.of_lipschitzWith_margin`: the IBP and Lipschitz-margin
  certificates, read off `certifiedOn_Icc_of_ibpBounds` and `certifiedOn_ball_of_lipschitzWith`.
* `mlp2_lipschitzWith_l2_opNNNorm`, `mlp2_lipschitzL2_of_frobenius`: the product bound, read off
  `lipschitzWith_toLp_realize_prod`, and the Frobenius product certificate through it.
* `posSemidef_lipSDPMatrix_of_slack`, `pair_sq_bound_mlp_of_lipSDP`: the per-pair slack
  certificate makes TauCeti's `lipSDPMatrix` positive semidefinite, and `pair_sq_bound_mlp`
  follows from `lipschitzWith_gap_of_posSemidef_lipSDPMatrix`.

Opt-in, as `LeanMlir.Proofs.Foundation.MatBridge` is: no other proof module imports this file, so TauCeti
enters the build only here, through the `Certs` root that names it.
-/

open Matrix Set Metric TauCeti TauCeti.Neuromanifold

namespace Proofs
namespace Robustness

/-! ### Layers -/

/-- `denseE W` is Mathlib's `Matrix.mulVec` on the underlying vector. -/
theorem denseE_eq_mulVec {n k : ℕ} (W : Fin k → Fin n → ℝ) (x : EuclideanSpace ℝ (Fin n)) :
    denseE W x = WithLp.toLp 2 (Matrix.of W *ᵥ WithLp.ofLp x) :=
  rfl

/-- `reluE` is TauCeti's ReLU `t ↦ max 0 t`, coordinatewise. -/
theorem reluE_eq {n : ℕ} (x : EuclideanSpace ℝ (Fin n)) :
    reluE x = WithLp.toLp 2 (fun i => max 0 (WithLp.ofLp x i)) := by
  ext i
  simp [reluE_apply, max_comm]

/-! ### Certificates -/

/-- The L2 certificate `CertifiedAt f ε x i` is TauCeti's `CertifiedOn` on the open ball. -/
theorem certifiedAt_iff_certifiedOn_ball {n k : ℕ}
    {f : EuclideanSpace ℝ (Fin n) → EuclideanSpace ℝ (Fin k)} {ε : ℝ}
    {x : EuclideanSpace ℝ (Fin n)} {i : Fin k} :
    CertifiedAt f ε x i ↔ CertifiedOn (fun y => (f y : Fin k → ℝ)) (ball x ε) i := by
  rw [certifiedOn_iff]
  constructor
  · intro h y hy j hj
    have hδ : ‖y - x‖ < ε := by rwa [mem_ball, dist_eq_norm] at hy
    simpa using h (y - x) hδ j hj
  · intro h δ hδ j hj
    exact h (x + δ) (by rwa [mem_ball, dist_eq_norm, add_sub_cancel_left]) j hj

/-- The L∞ certificate `CertifiedAtLinf f ε x y` is TauCeti's `CertifiedOn` on the box
`[x - ε, x + ε]`, read on `Fin n → ℝ`. -/
theorem certifiedAtLinf_iff_certifiedOn_Icc {n k : ℕ}
    {f : EuclideanSpace ℝ (Fin n) → EuclideanSpace ℝ (Fin k)} {ε : ℝ}
    {x : EuclideanSpace ℝ (Fin n)} {y : Fin k} :
    CertifiedAtLinf f ε x y ↔
      CertifiedOn (fun z : Fin n → ℝ => (f (WithLp.toLp 2 z) : Fin k → ℝ))
        (Icc (fun i => x i - ε) (fun i => x i + ε)) y := by
  rw [certifiedOn_iff]
  constructor
  · intro h z hz j hj
    have hδ : ∀ i, |(WithLp.toLp 2 z - x) i| ≤ ε := fun i => by
      have h1 := hz.1 i
      have h2 := hz.2 i
      simp only at h1 h2
      rw [abs_le]
      simp only [PiLp.sub_apply]
      constructor <;> linarith
    simpa using h (WithLp.toLp 2 z - x) hδ j hj
  · intro h δ hδ j hj
    have hz : WithLp.ofLp (x + δ) ∈ Icc (fun i => x i - ε) (fun i => x i + ε) := by
      constructor <;> intro i <;> have := abs_le.mp (hδ i) <;>
        simp only [WithLp.ofLp_add, Pi.add_apply] <;> linarith [this.1, this.2]
    simpa using h _ hz j hj

/-! ### Interval bounds -/

/-- The sign-split lower image `denseLo` is TauCeti's centre-and-radius `ibpAffine` at zero
bias. The two formulas agree weight by weight, on every box. -/
theorem denseLo_eq_ibpAffine_fst {m n : ℕ} (W : Fin m → Fin n → ℝ) (lo hi : Fin n → ℝ) :
    denseLo W lo hi = (ibpAffine (Matrix.of W) 0 lo hi).1 := by
  funext p
  simp only [ibpAffine_fst, denseLo, Pi.sub_apply, Pi.add_apply, add_zero,
    mulVec, dotProduct, Matrix.map_apply, Matrix.of_apply, Pi.smul_apply, smul_eq_mul]
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  split_ifs with hw
  · rw [abs_of_nonneg hw]; ring
  · rw [abs_of_neg (not_le.mp hw)]; ring

/-- The sign-split upper image `denseHi` is TauCeti's `ibpAffine` at zero bias. -/
theorem denseHi_eq_ibpAffine_snd {m n : ℕ} (W : Fin m → Fin n → ℝ) (lo hi : Fin n → ℝ) :
    denseHi W lo hi = (ibpAffine (Matrix.of W) 0 lo hi).2 := by
  funext p
  simp only [ibpAffine_snd, denseHi, Pi.add_apply, Pi.sub_apply, add_zero,
    mulVec, dotProduct, Matrix.map_apply, Matrix.of_apply, Pi.smul_apply, smul_eq_mul]
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  split_ifs with hw
  · rw [abs_of_nonneg hw]; ring
  · rw [abs_of_neg (not_le.mp hw)]; ring

/-! ### The one-hidden-layer net as an `MLPSpec` -/

/-- `denseE W2 ∘ reluE ∘ denseE W1` as a TauCeti `MLPSpec`: widths `n`, `h`, `k` and ReLU on the
hidden layer. -/
abbrev mlp2Spec (n h k : ℕ) : MLPSpec ℝ 2 where
  width := ![n, h, k]
  activation _ t := max 0 t

/-- The two weight tables as `mlp2Spec` weights. -/
def mlp2Weights {n h k : ℕ} (W1 : Fin h → Fin n → ℝ) (W2 : Fin k → Fin h → ℝ) :
    (mlp2Spec n h k).Weights
  | 0 => Matrix.of W1
  | 1 => Matrix.of W2

@[simp] theorem mlp2Weights_zero {n h k : ℕ} (W1 : Fin h → Fin n → ℝ) (W2 : Fin k → Fin h → ℝ) :
    mlp2Weights W1 W2 0 = Matrix.of W1 :=
  rfl

@[simp] theorem mlp2Weights_one {n h k : ℕ} (W1 : Fin h → Fin n → ℝ) (W2 : Fin k → Fin h → ℝ) :
    mlp2Weights W1 W2 1 = Matrix.of W2 :=
  rfl

@[simp] theorem mlp2Weights_last {n h k : ℕ} (W1 : Fin h → Fin n → ℝ) (W2 : Fin k → Fin h → ℝ) :
    mlp2Weights W1 W2 (Fin.last 1) = Matrix.of W2 :=
  rfl

/-- The hidden layer of `mlp2Spec` applies ReLU. -/
@[simp] theorem mlp2Spec_layerActivation_zero {n h k : ℕ} :
    (mlp2Spec n h k).layerActivation 0 = fun t => max 0 t :=
  (mlp2Spec n h k).layerActivation_castSucc (0 : Fin 1)

/-- The output layer of `mlp2Spec` is affine. -/
@[simp] theorem mlp2Spec_layerActivation_one {n h k : ℕ} :
    (mlp2Spec n h k).layerActivation 1 = id :=
  (mlp2Spec n h k).layerActivation_last

/-- Our one-hidden-layer net is the bias-free realization of `mlp2Spec`. -/
theorem mlp2_eq_realizeWeights {n h k : ℕ} (W1 : Fin h → Fin n → ℝ) (W2 : Fin k → Fin h → ℝ)
    (x : EuclideanSpace ℝ (Fin n)) :
    (denseE W2 ∘ reluE ∘ denseE W1) x =
      WithLp.toLp 2 ((mlp2Spec n h k).realizeWeights (mlp2Weights W1 W2) (WithLp.ofLp x)) := by
  set θ := (mlp2Spec n h k).zeroBias (mlp2Weights W1 W2)
  have hz : (mlp2Spec n h k).evalPrefix θ (WithLp.ofLp x) (Fin.castSucc 0) = WithLp.ofLp x :=
    MLPSpec.evalPrefix_zero ..
  have hid : (mlp2Spec n h k).evalPrefix θ (WithLp.ofLp x) (Fin.last 1).castSucc =
      fun t => max 0 ((Matrix.of W1 *ᵥ WithLp.ofLp x) t) := by
    refine ((mlp2Spec n h k).evalPrefix_succ θ (WithLp.ofLp x) 0).trans ?_
    rw [hz]
    simp only [θ, MLPSpec.zeroBias_apply, mlp2Weights_zero, mlp2Spec_layerActivation_zero,
      Pi.zero_apply, add_zero]
    rfl
  have hr : (mlp2Spec n h k).realizeWeights (mlp2Weights W1 W2) (WithLp.ofLp x) =
      (mlp2Spec n h k).realize θ (WithLp.ofLp x) :=
    by rw [MLPSpec.realizeWeights_def]; rfl
  rw [hr, MLPSpec.realize_succ, hid]
  simp only [θ, MLPSpec.zeroBias_apply, mlp2Weights_last, add_zero]
  ext j
  simp [denseE_apply, reluE_apply, mulVec, dotProduct, max_comm]
  rfl

/-- The TauCeti interval bounds of `mlp2Spec` at its output are our nested `denseLo` / `denseHi`
through `reluLo` / `reluHi`. -/
theorem mlp2_ibpBounds {n h k : ℕ} (W1 : Fin h → Fin n → ℝ) (W2 : Fin k → Fin h → ℝ)
    (lo hi : Fin n → ℝ) :
    (mlp2Spec n h k).ibpBounds ((mlp2Spec n h k).zeroBias (mlp2Weights W1 W2)) lo hi
        (Fin.last 2) =
      (denseLo W2 (reluLo (denseLo W1 lo hi)) (reluHi (denseHi W1 lo hi)),
        denseHi W2 (reluLo (denseLo W1 lo hi)) (reluHi (denseHi W1 lo hi))) := by
  set θ := (mlp2Spec n h k).zeroBias (mlp2Weights W1 W2)
  have hz : (mlp2Spec n h k).ibpBounds θ lo hi (Fin.castSucc 0) = (lo, hi) :=
    MLPSpec.ibpBounds_zero ..
  have e1 : (mlp2Spec n h k).ibpBounds θ lo hi (1 : Fin 2).castSucc =
      (reluLo (denseLo W1 lo hi), reluHi (denseHi W1 lo hi)) := by
    refine ((mlp2Spec n h k).ibpBounds_succ θ lo hi 0).trans ?_
    rw [hz]
    ext t <;> simp [θ, denseLo_eq_ibpAffine_fst, denseHi_eq_ibpAffine_snd, reluLo, reluHi] <;>
      exact max_comm _ _
  refine ((mlp2Spec n h k).ibpBounds_succ θ lo hi 1).trans ?_
  rw [e1]
  ext t <;> simp [θ, denseLo_eq_ibpAffine_fst, denseHi_eq_ibpAffine_snd] <;> rfl


/-! ### Our certificates, read off TauCeti -/

/-- The L∞ certificate of `ibp2_certified_at_eps`, from TauCeti's
`MLPSpec.certifiedOn_Icc_of_ibpBounds` through `mlp2_ibpBounds`. The hypothesis is the generated
scorecards' separation check, unchanged. -/
theorem ibp2_certifiedAtLinf {n h k : ℕ} (W1 : Fin h → Fin n → ℝ) (W2 : Fin k → Fin h → ℝ)
    {x : EuclideanSpace ℝ (Fin n)} {ε : ℝ} {y : Fin k}
    (hcmp : ∀ j, j ≠ y →
      denseHi W2 (reluLo (denseLo W1 (fun i => x i - ε) (fun i => x i + ε)))
                 (reluHi (denseHi W1 (fun i => x i - ε) (fun i => x i + ε))) j
        < denseLo W2 (reluLo (denseLo W1 (fun i => x i - ε) (fun i => x i + ε)))
                     (reluHi (denseHi W1 (fun i => x i - ε) (fun i => x i + ε))) y) :
    CertifiedAtLinf (denseE W2 ∘ reluE ∘ denseE W1) ε x y := by
  have hσ : ∀ j, Monotone ((mlp2Spec n h k).activation j) := fun _ _ _ hab => max_le_max le_rfl hab
  have hc := (mlp2Spec n h k).certifiedOn_Icc_of_ibpBounds
    ((mlp2Spec n h k).zeroBias (mlp2Weights W1 W2)) hσ (l := fun i => x i - ε)
    (u := fun i => x i + ε) (i := y) (by
      intro j hj
      have e := mlp2_ibpBounds W1 W2 (fun i => x i - ε) (fun i => x i + ε)
      exact lt_of_eq_of_lt (congrArg (fun p => p.2 j) e)
        (lt_of_lt_of_eq (hcmp j hj) (congrArg (fun p => p.1 y) e).symm))
  rw [certifiedAtLinf_iff_certifiedOn_Icc]
  refine certifiedOn_iff.2 fun z hz j hj => ?_
  have e := mlp2_eq_realizeWeights W1 W2 (WithLp.toLp 2 z)
  rw [MLPSpec.realizeWeights_def] at e
  show (denseE W2 ∘ reluE ∘ denseE W1) (WithLp.toLp 2 z) j
    < (denseE W2 ∘ reluE ∘ denseE W1) (WithLp.toLp 2 z) y
  rw [e]
  exact hc.lt hz hj

/-- `CertifiedAt.of_margin`, from TauCeti's `certifiedOn_ball_of_lipschitzWith`: an
`L`-Lipschitz map whose margin at `x` clears `(14143/10000)·L·ε` is certified at radius `ε`. -/
theorem CertifiedAt.of_lipschitzWith_margin {n k : ℕ} {L m ε : ℝ}
    {f : EuclideanSpace ℝ (Fin n) → EuclideanSpace ℝ (Fin k)}
    (hf : LipschitzL2 L f) (hL : 0 < L) {x : EuclideanSpace ℝ (Fin n)}
    {i : Fin k} (hmargin : ∀ j, j ≠ i → m ≤ f x i - f x j)
    (hε : ((14143 : ℝ)/10000) * L * ε ≤ m) (hε0 : 0 ≤ ε) : CertifiedAt f ε x i := by
  rcases hε0.eq_or_lt with rfl | hεpos
  · exact fun δ hδ => absurd hδ (not_lt.mpr (norm_nonneg δ))
  have hm : 0 < m := (mul_pos (mul_pos (by norm_num) hL) hεpos).trans_le hε
  lift L to NNReal using hL.le
  rw [certifiedAt_iff_certifiedOn_ball]
  exact certifiedOn_ball_of_lipschitzWith (lipschitzL2_iff_lipschitzWith.mp hf) hm hmargin
    ((mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right sqrt_two_le_rat L.2) hε0).trans hε)


/-! ### The product bound -/

open scoped Matrix.Norms.L2Operator in
/-- The product bound for the one-hidden-layer net, from TauCeti's
`MLPSpec.lipschitzWith_toLp_realize_prod`: the product of the two ℓ² operator norms, ReLU
contributing `1`. -/
theorem mlp2_lipschitzWith_l2_opNNNorm {n h k : ℕ} (W1 : Fin h → Fin n → ℝ)
    (W2 : Fin k → Fin h → ℝ) :
    LipschitzWith (‖Matrix.of W1‖₊ * ‖Matrix.of W2‖₊) (denseE W2 ∘ reluE ∘ denseE W1) := by
  have hK : ∀ j, LipschitzWith 1 ((mlp2Spec n h k).activation j) :=
    fun _ => LipschitzWith.id.const_max 0
  have hp := (mlp2Spec n h k).lipschitzWith_toLp_realize_prod
    ((mlp2Spec n h k).zeroBias (mlp2Weights W1 W2)) hK
  simp only [Fin.prod_univ_two, Finset.prod_const_one, mul_one, MLPSpec.zeroBias_apply,
    mlp2Weights_zero, mlp2Weights_one] at hp
  have e : (denseE W2 ∘ reluE ∘ denseE W1) = fun x : EuclideanSpace ℝ (Fin n) =>
      WithLp.toLp 2 ((mlp2Spec n h k).realize ((mlp2Spec n h k).zeroBias (mlp2Weights W1 W2))
        (WithLp.ofLp x)) :=
    funext fun x => by rw [mlp2_eq_realizeWeights, MLPSpec.realizeWeights_def]; rfl
  rw [e]
  exact hp

open scoped Matrix.Norms.L2Operator in
/-- The Frobenius product certificate, through TauCeti: if `∑ W1² ≤ C1²` and `∑ W2² ≤ C2²`,
the one-hidden-layer net is `C1·C2`-Lipschitz in L2. This is the bound
`denseE_lipschitzL2` and `LipschitzL2.comp` give, read off `mlp2_lipschitzWith_l2_opNNNorm` and
TauCeti's `Matrix.l2_opNorm_sq_le_sum_sum_norm_sq`. -/
theorem mlp2_lipschitzL2_of_frobenius {n h k : ℕ} (W1 : Fin h → Fin n → ℝ)
    (W2 : Fin k → Fin h → ℝ) {C1 C2 : ℝ} (hC1 : 0 ≤ C1) (hC2 : 0 ≤ C2)
    (hW1 : ∑ i, ∑ j, W1 i j ^ 2 ≤ C1 ^ 2) (hW2 : ∑ i, ∑ j, W2 i j ^ 2 ≤ C2 ^ 2) :
    LipschitzL2 (C1 * C2) (denseE W2 ∘ reluE ∘ denseE W1) := by
  have hop {a b : ℕ} (W : Fin a → Fin b → ℝ) {C : ℝ} (hC : 0 ≤ C)
      (hW : ∑ i, ∑ j, W i j ^ 2 ≤ C ^ 2) : ‖Matrix.of W‖ ≤ C := by
    refine (pow_le_pow_iff_left₀ (norm_nonneg _) hC two_ne_zero).1 ?_
    refine (Matrix.l2_opNorm_sq_le_sum_sum_norm_sq _).trans ?_
    simpa only [Matrix.of_apply, Real.norm_eq_abs, sq_abs] using hW
  have hL := lipschitzL2_iff_lipschitzWith.mpr (mlp2_lipschitzWith_l2_opNNNorm W1 W2)
  refine hL.mono ?_
  simp only [NNReal.coe_mul, coe_nnNorm]
  exact mul_le_mul (hop W1 hC1 hW1) (hop W2 hC2 hW2) (norm_nonneg _) hC1


/-! ### LipSDP -/

/-- Our per-pair slack certificate `hS` (the inequality the generated LDLᵀ witnesses discharge)
makes TauCeti's LipSDP matrix positive semidefinite, at `α = 0`, `β = 1` and the single output
row `v`. The two are the same completing-the-square argument. -/
theorem posSemidef_lipSDPMatrix_of_slack {n h : ℕ} (W : Fin h → Fin n → ℝ)
    (G : Fin h → Fin h → ℝ) (hG : ∀ a b, G a b = ∑ j, W a j * W b j)
    (v T : Fin h → ℝ) {ρ : ℝ} (hρ : 0 < ρ)
    (hS : ∀ z : Fin h → ℝ,
      (∑ k, v k * z k) ^ 2
        + (1/ρ) * (∑ a, ∑ b, (T a * z a) * (G a b * (T b * z b)))
        ≤ 2 * ∑ k, T k * z k ^ 2) :
    (lipSDPMatrix (Matrix.of W) (replicateRow Unit v) 0 1 ρ T).PosSemidef := by
  refine Matrix.posSemidef_iff_dotProduct_mulVec.2 ⟨?_, fun w => ?_⟩
  · unfold Matrix.IsHermitian
    rw [conjTranspose_eq_transpose_of_trivial]
    exact isSymm_lipSDPMatrix
  set x : Fin n → ℝ := w ∘ Sum.inl
  set y : Fin h → ℝ := w ∘ Sum.inr
  have hw : w = Sum.elim x y := (Sum.elim_comp_inl_inr w).symm
  rw [hw, star_trivial, dotProduct_mulVec_lipSDPMatrix, replicateRow_mulVec_eq_const]
  set c : Fin n → ℝ := fun j => ∑ k, W k j * (T k * y k)
  have hQ : ∑ a, ∑ b, (T a * y a) * (G a b * (T b * y b)) = ∑ j, c j ^ 2 := by
    rw [sum_sq_matTvec_eq W (fun k => T k * y k) G hG]
    simp only [Finset.mul_sum]
  have hcross : ∑ p, T p * y p * (Matrix.of W *ᵥ x) p = ∑ j, c j * x j := by
    simp only [c, mulVec, dotProduct, Matrix.of_apply, Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => by ring
  have hsq : 0 ≤ ∑ j, (ρ * x j - c j) ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
  have hexp : ∑ j, (ρ * x j - c j) ^ 2
      = ρ ^ 2 * (x ⬝ᵥ x) - 2 * ρ * (∑ j, c j * x j) + ∑ j, c j ^ 2 := by
    simp only [dotProduct, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  have hslack := hS y
  rw [hQ] at hslack
  have e1 : Function.const Unit (v ⬝ᵥ y) ⬝ᵥ Function.const Unit (v ⬝ᵥ y)
      = (∑ k, v k * y k) ^ 2 := by
    simp [dotProduct, sq]
  have e2 : ∑ p, 2 * T p * (y p - 0 * (Matrix.of W *ᵥ x) p) * (1 * (Matrix.of W *ᵥ x) p - y p)
      = 2 * (∑ p, T p * y p * (Matrix.of W *ᵥ x) p) - 2 * ∑ k, T k * y k ^ 2 := by
    simp only [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun p _ => by ring
  rw [e1, e2, hcross]
  have h3 : 0 ≤ ρ * (x ⬝ᵥ x) - 2 * (∑ j, c j * x j) + 1 / ρ * ∑ j, c j ^ 2 := by
    have hd := div_nonneg (hexp ▸ hsq) hρ.le
    have e3 : (ρ ^ 2 * (x ⬝ᵥ x) - 2 * ρ * (∑ j, c j * x j) + ∑ j, c j ^ 2) / ρ
        = ρ * (x ⬝ᵥ x) - 2 * (∑ j, c j * x j) + 1 / ρ * ∑ j, c j ^ 2 := by
      field_simp
    rwa [e3] at hd
  linarith

/-- `pair_sq_bound_mlp`, read off TauCeti's per-pair LipSDP theorem
`lipschitzWith_gap_of_posSemidef_lipSDPMatrix` through `posSemidef_lipSDPMatrix_of_slack`. The
hypotheses are the generated `pairSq*` theorems' own. -/
theorem pair_sq_bound_mlp_of_lipSDP {n h k : ℕ} (W1 : Fin h → Fin n → ℝ)
    (W2 : Fin k → Fin h → ℝ) (G : Fin h → Fin h → ℝ) (hG : ∀ a b, G a b = ∑ j, W1 a j * W1 b j)
    (i j : Fin k) (T : Fin h → ℝ) {ρ : ℝ} (hρ : 0 < ρ)
    (hS : ∀ z : Fin h → ℝ,
      (∑ t, (W2 i t - W2 j t) * z t) ^ 2
        + (1/ρ) * (∑ a, ∑ b, (T a * z a) * (G a b * (T b * z b)))
        ≤ 2 * ∑ t, T t * z t ^ 2)
    (x x' : EuclideanSpace ℝ (Fin n)) :
    (((denseE W2 ∘ reluE ∘ denseE W1) x i - (denseE W2 ∘ reluE ∘ denseE W1) x j)
      - ((denseE W2 ∘ reluE ∘ denseE W1) x' i - (denseE W2 ∘ reluE ∘ denseE W1) x' j)) ^ 2
      ≤ ρ * ‖x - x'‖ ^ 2 := by
  have hM := posSemidef_lipSDPMatrix_of_slack W1 G hG (fun t => W2 i t - W2 j t) T hρ hS
  have hL := lipschitzWith_gap_of_posSemidef_lipSDPMatrix (W₂ := Matrix.of W2) (i := i) (j := j)
    slopeRestricted_relu hM 0 0
  have hgap : ∀ u : EuclideanSpace ℝ (Fin n),
      (denseE W2 ∘ reluE ∘ denseE W1) u i - (denseE W2 ∘ reluE ∘ denseE W1) u j =
        (Matrix.of W2 *ᵥ (fun q => max 0 ((Matrix.of W1 *ᵥ u + 0) q)) + 0) i -
          (Matrix.of W2 *ᵥ (fun q => max 0 ((Matrix.of W1 *ᵥ u + 0) q)) + 0) j := fun u => by
    simp [denseE_apply, reluE_apply, mulVec, dotProduct, max_comm]
  rw [hgap, hgap]
  have hd := hL.dist_le_mul x x'
  rw [Real.dist_eq, dist_eq_norm] at hd
  have hs : ((NNReal.sqrt ρ.toNNReal : ℝ)) ^ 2 = ρ := by
    rw [Real.coe_sqrt, Real.sq_sqrt (NNReal.coe_nonneg _), Real.coe_toNNReal _ hρ.le]
  calc _ = |_| ^ 2 := (sq_abs _).symm
    _ ≤ ((NNReal.sqrt ρ.toNNReal : ℝ) * ‖x - x'‖) ^ 2 :=
        pow_le_pow_left₀ (abs_nonneg _) hd 2
    _ = ρ * ‖x - x'‖ ^ 2 := by rw [mul_pow, hs]

end Robustness
end Proofs
