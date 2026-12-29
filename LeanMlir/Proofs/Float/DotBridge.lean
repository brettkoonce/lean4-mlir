module

public import LeanMlir.Proofs.Float.Binary32Instance
public import TauCeti.NumericalAnalysis.BackwardError.InnerProduct

@[expose] public section

/-!
# Rounded dot products ↔ TauCeti bridge

`Float/FloatBridge` rounds a dot product as a left fold, `FloatModel.dot`, and bounds its error by
`((1 + u) ^ (n + 1) − 1) · ∑ |xᵢ yᵢ|`. The compiled kernels do not promise that order: a backend
may reduce pairwise, in blocks, or in whatever order its vectorizer picks.

TauCeti's `TauCeti.NumericalAnalysis.BackwardError.InnerProduct` has the rounded dot product on any
summation tree, `IsComputedDot`, with the standard constant `γₙ = n u / (1 − n u)` and the
backward-error form. The lemmas here read ours off it:

* `hasRelativeError_rnd`, `hasStableEvaluation_rnd`: a `FloatModel` is TauCeti's standard model, at
  every rounding and so at every addition of every summation tree.
* `dotTree`, `isComputedDot_dotTree`: the dot product rounded on a tree `t` whose leaves are
  `0, …, n − 1` in some order is a computed inner product.
* `dotTree_close`, `dotTree_backward`: for `n u < 1` its error is at most `γₙ · ∑ |xᵢ| |yᵢ|`,
  and it is the exact dot product of a perturbed `x` (or `y`), entrywise within `γₙ`. Both hold
  for every order of the additions.
* `sumTree_close`, `sumTree_balanced_close`: the rounded sum on a tree is within
  `γ_depth · ∑ |xᵢ|`, so pairwise summation of `2 ^ r` terms is within `γᵣ · ∑ |xᵢ|`.
* `dot_eq_dotTree_leftComb`, `isComputedDot_dot`, `dot_close_gamma`, `dot_backward`: when the
  rounding is idempotent, the left fold `FloatModel.dot` is the tree `leftComb`, so it carries
  the `γₙ` bound and the backward-error form.
* `isComputedMulVec_dot`, `mulVec_dot_backward`: a matrix-vector product whose rows are
  `FloatModel.dot` is `(A + ΔA) x` with `|ΔA| ≤ γₙ |A|` entrywise.
* `rndP_idem`, `binary32_rnd_idem`, `binary32_dot_close_gamma`: the rounding `rndP` of the named
  models is idempotent, so the binary32 model meets the hypothesis.

Opt-in: no other proof module imports this file.
-/

namespace Proofs
namespace DotBridge

open TauCeti FreeAddMagma Matrix

/-! ### The rounding of the named models is idempotent -/

/-- An integer with `2 ^ p ≤ |m| ≤ 2 ^ (p + 1)` is on the `p`-bit grid. -/
theorem rndP_intCast (p : ℕ) (m : ℤ) (hlo : (2 : ℤ) ^ p ≤ |m|) (hhi : |m| ≤ (2 : ℤ) ^ (p + 1)) :
    rndP p (m : ℝ) = m := by
  have hm : m ≠ 0 := by
    rintro rfl
    have : (0 : ℤ) < 2 ^ p := by positivity
    simp at hlo
    omega
  have hm0 : (m : ℝ) ≠ 0 := by exact_mod_cast hm
  have hpos : (0 : ℝ) < |(m : ℝ)| := abs_pos.mpr hm0
  have hloR : (2 : ℝ) ^ p ≤ |(m : ℝ)| := by
    rw [← Int.cast_abs]
    exact_mod_cast hlo
  rw [rndP, ite_eq_right hm0]
  rcases hhi.lt_or_eq with hlt | heq
  · have hltR : |(m : ℝ)| < (2 : ℝ) ^ (p + 1) := by
      rw [← Int.cast_abs]
      exact_mod_cast hlt
    have hlog : Int.log 2 |(m : ℝ)| = p := by
      apply le_antisymm
      · have h := (Int.lt_zpow_iff_log_lt (b := 2) (by norm_num) hpos (x := (p : ℤ) + 1)).mp
          (by rw [Nat.cast_ofNat]; exact_mod_cast hltR)
        omega
      · exact (Int.zpow_le_iff_le_log (b := 2) (by norm_num) hpos).mp
          (by rw [Nat.cast_ofNat]; exact_mod_cast hloR)
    rw [hlog, sub_self, zpow_zero, div_one, mul_one, round_intCast]
  · have hR : |(m : ℝ)| = (2 : ℝ) ^ ((p : ℤ) + 1) := by
      rw [← Int.cast_abs, heq]
      norm_cast
    have hlog : Int.log 2 |(m : ℝ)| = p + 1 := by
      rw [hR]
      have := Int.log_zpow (R := ℝ) (b := 2) (by norm_num) ((p : ℤ) + 1)
      rwa [Nat.cast_ofNat] at this
    rw [hlog, add_sub_cancel_left, zpow_one]
    obtain ⟨k, rfl⟩ : ∃ k : ℤ, m = 2 * k := by
      rcases abs_eq (by positivity) |>.mp heq with h | h
      · exact ⟨2 ^ p, by rw [h, pow_succ]; ring⟩
      · exact ⟨-2 ^ p, by rw [h, pow_succ]; ring⟩
    have h2 : ((2 * k : ℤ) : ℝ) / 2 = (k : ℝ) := by push_cast; ring
    rw [h2, round_intCast]
    push_cast
    ring

/-- **`rndP` is idempotent**: a rounded value is on the grid. -/
theorem rndP_idem (p : ℕ) (x : ℝ) : rndP p (rndP p x) = rndP p x := by
  rcases eq_or_ne x 0 with rfl | hx
  · simp
  have hpos : (0 : ℝ) < |x| := abs_pos.mpr hx
  obtain ⟨e, he⟩ : ∃ e : ℤ, e = Int.log 2 |x| := ⟨_, rfl⟩
  have hq : (0 : ℝ) < (2 : ℝ) ^ (e - (p : ℤ)) := zpow_pos two_pos _
  have hlo : (2 : ℝ) ^ e ≤ |x| := by
    have h := Int.zpow_log_le_self (b := 2) (by norm_num) hpos
    rwa [Nat.cast_ofNat, ← he] at h
  have hhi : |x| < (2 : ℝ) ^ (e + 1) := by
    have h := Int.lt_zpow_succ_log_self (b := 2) (by norm_num) |x|
    rwa [Nat.cast_ofNat, ← he] at h
  have hq1 : (2 : ℝ) ^ p * (2 : ℝ) ^ (e - (p : ℤ)) = (2 : ℝ) ^ e := by
    rw [← zpow_natCast, ← zpow_add₀ two_ne_zero]
    congr 1
    ring
  have hq2 : (2 : ℝ) ^ (p + 1) * (2 : ℝ) ^ (e - (p : ℤ)) = (2 : ℝ) ^ (e + 1) := by
    rw [← zpow_natCast, ← zpow_add₀ two_ne_zero]
    congr 1
    push_cast
    ring
  -- The scaled value `t` lies in `[2^p, 2^(p+1))`, so its rounding lies in `[2^p, 2^(p+1)]`.
  set t : ℝ := x / (2 : ℝ) ^ (e - (p : ℤ)) with ht
  have htabs : |t| = |x| / (2 : ℝ) ^ (e - (p : ℤ)) := by rw [ht, abs_div, abs_of_pos hq]
  have htlo : (2 : ℝ) ^ p ≤ |t| := by rw [htabs, le_div_iff₀ hq, hq1]; exact hlo
  have hthi : |t| < (2 : ℝ) ^ (p + 1) := by rw [htabs, div_lt_iff₀ hq, hq2]; exact hhi
  have hround : |t - round t| ≤ 1 / 2 := abs_sub_round t
  have hcast : ((|round t| : ℤ) : ℝ) = |(round t : ℝ)| := Int.cast_abs
  have h1 : |t| - |(round t : ℝ)| ≤ |t - round t| := abs_sub_abs_le_abs_sub _ _
  have h2 : |(round t : ℝ)| - |t| ≤ |t - round t| := by
    rw [abs_sub_comm t]; exact abs_sub_abs_le_abs_sub _ _
  have hmlo : (2 : ℤ) ^ p ≤ |round t| := by
    by_contra h
    have h' : |round t| + 1 ≤ (2 : ℤ) ^ p := by omega
    have h'' : ((|round t| : ℤ) : ℝ) + 1 ≤ (2 : ℝ) ^ p := by exact_mod_cast h'
    linarith
  have hmhi : |round t| ≤ (2 : ℤ) ^ (p + 1) := by
    by_contra h
    have h' : (2 : ℤ) ^ (p + 1) + 1 ≤ |round t| := by omega
    have h'' : (2 : ℝ) ^ (p + 1) + 1 ≤ ((|round t| : ℤ) : ℝ) := by exact_mod_cast h'
    linarith
  have hx' : rndP p x = (2 : ℝ) ^ (e - (p : ℤ)) * (round t : ℝ) := by
    rw [rndP, ite_eq_right hx, ← he, mul_comm]
  rw [hx', rndP_zpow_mul, rndP_intCast p _ hmlo hmhi]

/-! ### A `FloatModel` is the standard model -/

variable (M : FloatModel)

/-- Every rounding of a `FloatModel` has relative error at most `u`. -/
theorem hasRelativeError_rnd (x : ℝ) : HasRelativeError M.u x (M.rnd x) := by
  rcases eq_or_ne x 0 with rfl | hx
  · rw [M.rnd_zero]
    exact hasRelativeError_self M.u_nonneg
  · exact (hasRelativeError_iff_abs_sub_le hx).2 (M.err x)

/-- Every summation tree evaluates stably under a `FloatModel`: each addition has relative error
at most `u`. -/
theorem hasStableEvaluation_rnd {ι : Type*} (x : ι → ℝ) (t : FreeAddMagma ι) :
    t.HasStableEvaluation M.rnd x M.u := by
  induction t using FreeAddMagma.recOnAdd with
  | ih1 i => simp
  | ih2 a b iha ihb =>
    refine hasStableEvaluation_add_iff.2 ⟨iha, ihb, ?_⟩
    rw [roundedEval_add]
    exact hasRelativeError_rnd M _

/-! ### Dot products and sums in any order -/

/-- The dot product with every product rounded and the additions rounded along the tree `t`. -/
noncomputable def dotTree {n : ℕ} (t : FreeAddMagma (Fin n)) (x y : Vec n) : ℝ :=
  t.roundedEval M.rnd fun i => M.mul (x i) (y i)

/-- **A dot product rounded on any summation tree is a computed inner product.** -/
theorem isComputedDot_dotTree {n : ℕ} (t : FreeAddMagma (Fin n))
    (hperm : t.leaves.Perm (List.finRange n)) (x y : Vec n) :
    IsComputedDot M.rnd M.u x y (dotTree M t x y) :=
  isComputedDot_iff.2 (.inr ⟨t, hperm, fun _ => hasRelativeError_rnd M _,
    hasStableEvaluation_rnd M _ t, rfl⟩)

/-- **Forward error in any order**: for `n u < 1`, the dot product rounded on any tree is within
`γₙ · ∑ |xᵢ| |yᵢ|` of the exact one. -/
theorem dotTree_close {n : ℕ} (t : FreeAddMagma (Fin n))
    (hperm : t.leaves.Perm (List.finRange n)) (x y : Vec n) (hn : (n : ℝ) * M.u < 1) :
    |dotTree M t x y - ∑ i, x i * y i| ≤ roundingGamma M.u n * ∑ i, |x i| * |y i| :=
  (isComputedDot_dotTree M t hperm x y).abs_sub_le hn

/-- **Backward error in any order**: for `n u < 1`, the dot product rounded on any tree is the
exact dot product of `x + Δx` with `y`, and of `x` with `y + Δy`, the perturbations entrywise
within `γₙ`. -/
theorem dotTree_backward {n : ℕ} (t : FreeAddMagma (Fin n))
    (hperm : t.leaves.Perm (List.finRange n)) (x y : Vec n) (hn : (n : ℝ) * M.u < 1) :
    (∃ Δx : Vec n, (∀ i, |Δx i| ≤ roundingGamma M.u n * |x i|) ∧
        dotTree M t x y = ∑ i, (x i + Δx i) * y i) ∧
      ∃ Δy : Vec n, (∀ i, |Δy i| ≤ roundingGamma M.u n * |y i|) ∧
        dotTree M t x y = ∑ i, x i * (y i + Δy i) :=
  (isComputedDot_dotTree M t hperm x y).exists_eq_sum_mul_perturbed hn

/-- **A rounded sum in any order**: for `(n − 1) u < 1`, the sum rounded on a tree is within
`γ_depth · ∑ |xᵢ|` of the exact one. -/
theorem sumTree_close {n : ℕ} (t : FreeAddMagma (Fin n))
    (hperm : t.leaves.Perm (List.finRange n)) (x : Vec n) (hn : ((n - 1 : ℕ) : ℝ) * M.u < 1) :
    |t.roundedEval M.rnd x - ∑ i, x i| ≤ roundingGamma M.u t.depth * ∑ i, |x i| :=
  (t.abs_roundedEval_sub_sum_le hperm hn (hasStableEvaluation_rnd M x t)).1

/-- **Pairwise summation**: for `r u < 1`, the sum of `2 ^ r` terms rounded on the balanced tree
is within `γᵣ · ∑ |xᵢ|`, where the left fold has `γ` at `2 ^ r − 1`. -/
theorem sumTree_balanced_close {r : ℕ} (x : Vec (2 ^ r)) (hr : (r : ℝ) * M.u < 1) :
    |(balanced r).roundedEval M.rnd x - ∑ i, x i| ≤ roundingGamma M.u r * ∑ i, |x i| :=
  abs_roundedEval_balanced_sub_sum_le hr (hasStableEvaluation_rnd M x _)

/-! ### The left fold `FloatModel.dot` -/

/-- **The left fold is the left comb**, when the rounding is idempotent: the fold's seed
addition `0 + fl(x₀ y₀)` then rounds nothing. -/
theorem dot_eq_dotTree_leftComb (hid : ∀ a, M.rnd (M.rnd a) = M.rnd a) :
    ∀ {n : ℕ} (x y : Vec (n + 1)), M.dot x y = dotTree M (leftComb n) x y := by
  intro n
  induction n with
  | zero =>
    intro x y
    simp [FloatModel.dot, FloatModel.add, FloatModel.mul, dotTree, hid]
  | succ n ih =>
    intro x y
    rw [FloatModel.dot_succ, ih]
    simp [dotTree, FloatModel.add, Function.comp_def]

/-- **The left fold is a computed inner product**, when the rounding is idempotent. -/
theorem isComputedDot_dot (hid : ∀ a, M.rnd (M.rnd a) = M.rnd a) {n : ℕ} (x y : Vec n) :
    IsComputedDot M.rnd M.u x y (M.dot x y) := by
  cases n with
  | zero => exact isComputedDot_zero M.rnd M.u x y
  | succ n =>
    rw [dot_eq_dotTree_leftComb M hid]
    exact isComputedDot_dotTree M _ (by rw [leaves_leftComb]) x y

/-- **The left fold with the standard constant**: for `n u < 1`,
`|fl(x · y) − x · y| ≤ γₙ · ∑ |xᵢ| |yᵢ|`. -/
theorem dot_close_gamma (hid : ∀ a, M.rnd (M.rnd a) = M.rnd a) {n : ℕ} (x y : Vec n)
    (hn : (n : ℝ) * M.u < 1) :
    |M.dot x y - ∑ i, x i * y i| ≤ roundingGamma M.u n * ∑ i, |x i| * |y i| :=
  (isComputedDot_dot M hid x y).abs_sub_le hn

/-- **Backward error of the left fold**: for `n u < 1`, `fl(x · y)` is the exact dot product of
`x + Δx` with `y`, and of `x` with `y + Δy`, the perturbations entrywise within `γₙ`. -/
theorem dot_backward (hid : ∀ a, M.rnd (M.rnd a) = M.rnd a) {n : ℕ} (x y : Vec n)
    (hn : (n : ℝ) * M.u < 1) :
    (∃ Δx : Vec n, (∀ i, |Δx i| ≤ roundingGamma M.u n * |x i|) ∧
        M.dot x y = ∑ i, (x i + Δx i) * y i) ∧
      ∃ Δy : Vec n, (∀ i, |Δy i| ≤ roundingGamma M.u n * |y i|) ∧
        M.dot x y = ∑ i, x i * (y i + Δy i) :=
  (isComputedDot_dot M hid x y).exists_eq_sum_mul_perturbed hn

/-- A matrix-vector product whose rows are `FloatModel.dot` is a computed product. -/
theorem isComputedMulVec_dot (hid : ∀ a, M.rnd (M.rnd a) = M.rnd a) {m n : ℕ}
    (A : Matrix (Fin m) (Fin n) ℝ) (x : Vec n) :
    IsComputedMulVec M.rnd M.u A x fun i => M.dot (A i) x :=
  isComputedMulVec_iff.2 fun i => isComputedDot_dot M hid (A i) x

/-- **Backward error of a rounded matrix-vector product**: for `n u < 1` the computed `A x` is
`(A + ΔA) x` exactly, with `|ΔA| ≤ γₙ |A|` entrywise. A dense layer's rounded pre-activation is
the exact pre-activation of nearby weights. -/
theorem mulVec_dot_backward (hid : ∀ a, M.rnd (M.rnd a) = M.rnd a) {m n : ℕ}
    (A : Matrix (Fin m) (Fin n) ℝ) (x : Vec n) (hn : (n : ℝ) * M.u < 1) :
    ∃ ΔA : Matrix (Fin m) (Fin n) ℝ, (fun i => M.dot (A i) x) = (A + ΔA) *ᵥ x ∧
      ∀ i j, |ΔA i j| ≤ roundingGamma M.u n * |A i j| :=
  ((isComputedMulVec_dot M hid A x).exists_eq hn).1

/-! ### The binary32 model -/

/-- The rounding of the `binary32` model is idempotent. -/
theorem binary32_rnd_idem (a : ℝ) : binary32.rnd (binary32.rnd a) = binary32.rnd a :=
  rndP_idem 23 a

/-- **The binary32 left fold with the standard constant**: for `n · 2⁻²⁴ < 1`,
`|fl(x · y) − x · y| ≤ γₙ · ∑ |xᵢ| |yᵢ|` at `u = 2⁻²⁴`. -/
theorem binary32_dot_close_gamma {n : ℕ} (x y : Vec n) (hn : (n : ℝ) * u32 < 1) :
    |binary32.dot x y - ∑ i, x i * y i| ≤ roundingGamma u32 n * ∑ i, |x i| * |y i| :=
  dot_close_gamma binary32 binary32_rnd_idem x y hn

end DotBridge
end Proofs
