module

public import LeanMlir.Proofs.Architectures.StridedConv
public import TauCeti.Analysis.NeuralNetwork.Conv2d.Gradient
public import TauCeti.Analysis.NeuralNetwork.Conv2d.SamePadding

@[expose] public section

/-!
# Convolution ↔ TauCeti bridge

`Architectures/CNN` states the same-padded stride-one layer `conv2d W b x` on `Tensor3` with the
pad written as a guarded read, and its three backward passes one at a time: the input gradient
as `conv2dInputGradFormula`, the kernel gradient through the flattened `conv2dWeightGradHasVJP`,
the bias gradient through `conv2dBiasGradHasVJP`. `Architectures/StridedConv` gets the stride-two
layer by decimating the stride-one output in flat coordinates, and says that no lemma states its
index formula.

TauCeti's `Analysis/NeuralNetwork/Conv2d` states one layer `conv2d s p W x` for every stride,
padding and size, reading the zero-extended image through `padRead`, with the transposed
convolution `convTranspose2d` as its adjoint, `kernelGrad`, and the derivative of the layer with
bias in all three arguments at once.

The lemmas here match the two for a square `k × k` kernel, where our pad `(k − 1) / 2` is one
number, in the style of `Certificates/TauCetiBridge`:

* `padTap_eq_padRead`: our guarded read is `padRead`.
* `conv2d_eq`: `conv2d W b x` is the bias plus TauCeti's `conv2d 1 ((k − 1) / 2) W x`.
* `flatConvStride2_eq`: the decimated layer is the bias plus TauCeti's stride-two
  `conv2d 2 ((k − 1) / 2) W`. This is the stride-two index formula.
* `conv2dInputGradFormula_eq`, `conv2dWeightGrad_eq`, `conv2dBiasGrad_eq`: the three backward
  passes are `convTranspose2d`, `kernelGrad`, and the spatial sum `conv2dBiasGradFormula`.
* `sum_conv2d_mul_eq_sum_mul_inputGrad`: so the input backward is the adjoint of the bias-free
  layer, read off `conv2d_adjoint`.
* `conv2dInputGradFormula_eq_conv2d_flipTranspose`: for an odd kernel the input backward is our
  own layer at the flipped, channel-transposed kernel, read off `convTranspose2d_one_of_odd`.
* `fderiv_conv2d_pairing`: the derivative of `(W, b, x) ↦ ⟨g, conv2d W b x⟩` in a direction
  `(V, β, ξ)` pairs `V`, `β`, `ξ` with our three backward passes, read off `fderiv_conv2dLayer`.

Opt-in: no other proof module imports this file.
-/

open Finset

namespace Proofs
namespace ConvBridge

/-! ### The padded read -/

/-- Our guarded read at tap `(a, b)` of output position `(i, j)`, pad `p`, is TauCeti's
`padRead` at `(i + a − p, j + b − p)`. -/
theorem padTap_eq_padRead {C h w : ℕ} (x : Tensor3 C h w) (c : Fin C) (p a i b j : ℕ) :
    (if hpad : p ≤ a + i ∧ a + i - p < h ∧ p ≤ b + j ∧ b + j - p < w then
        x c ⟨a + i - p, hpad.2.1⟩ ⟨b + j - p, hpad.2.2.2⟩ else 0) =
      TauCeti.padRead x c ((i : ℤ) + a - p) ((j : ℤ) + b - p) := by
  split_ifs with hpad
  · rw [← TauCeti.padRead_coe x c ⟨a + i - p, hpad.2.1⟩ ⟨b + j - p, hpad.2.2.2⟩]
    congr 1
    · show ((a + i - p : ℕ) : ℤ) = _
      omega
    · show ((b + j - p : ℕ) : ℤ) = _
      omega
  · rw [TauCeti.padRead_eq_zero]
    rintro ⟨⟨h1, h2⟩, h3, h4⟩
    exact hpad ⟨by omega, by omega, by omega, by omega⟩

/-! ### The forward layers -/

variable {ic oc h w k : ℕ}

/-- **`conv2d W b x` is the bias plus TauCeti's stride-one layer at padding `(k − 1) / 2`.** -/
theorem conv2d_eq (W : Kernel4 oc ic k k) (b : Vec oc) (x : Tensor3 ic h w)
    (o : Fin oc) (i : Fin h) (j : Fin w) :
    conv2d W b x o i j = b o + TauCeti.conv2d 1 ((k - 1) / 2) W x o i j := by
  rw [TauCeti.conv2d_apply]
  simp only [conv2d]
  congr 1
  refine sum_congr rfl fun c _ => sum_congr rfl fun a _ => sum_congr rfl fun b' _ => ?_
  congr 1
  simp only [Nat.cast_one, one_mul]
  exact padTap_eq_padRead x c ((k - 1) / 2) a i b' j

/-- **The stride-two layer is the bias plus TauCeti's `conv2d 2 ((k − 1) / 2) W`**: the index
formula of `flatConvStride2`, which is defined by decimating the stride-one output. -/
theorem flatConvStride2_eq (W : Kernel4 oc ic k k) (b : Vec oc)
    (v : Vec (ic * (2 * h) * (2 * w))) :
    flatConvStride2 W b v =
      Tensor3.flatten (fun o i j =>
        b o + TauCeti.conv2d 2 ((k - 1) / 2) W (Tensor3.unflatten v) o i j :
          Tensor3 oc h w) := by
  funext idx
  simp only [flatConvStride2, Function.comp_apply, decimateFlat, decimateIdx, flatConv,
    Tensor3.flatten, Equiv.symm_apply_apply]
  rw [conv2d_eq, TauCeti.conv2d_apply, TauCeti.conv2d_apply]
  push_cast
  simp only [one_mul]

/-! ### The backward passes -/

private theorem sum_comm₄ {α β γ δ : Type*} [Fintype α] [Fintype β] [Fintype γ] [Fintype δ]
    (f : α → β → γ → δ → ℝ) :
    ∑ a, ∑ b, ∑ u, ∑ v, f a b u v = ∑ u, ∑ v, ∑ a, ∑ b, f a b u v := by
  calc ∑ a, ∑ b, ∑ u, ∑ v, f a b u v = ∑ a, ∑ u, ∑ b, ∑ v, f a b u v :=
        sum_congr rfl fun a _ => sum_comm
    _ = ∑ u, ∑ a, ∑ b, ∑ v, f a b u v := sum_comm
    _ = ∑ u, ∑ a, ∑ v, ∑ b, f a b u v :=
        sum_congr rfl fun u _ => sum_congr rfl fun a _ => sum_comm
    _ = ∑ u, ∑ v, ∑ a, ∑ b, f a b u v := sum_congr rfl fun u _ => sum_comm

/-- **The input backward is TauCeti's transposed convolution** at stride one and padding
`(k − 1) / 2`. -/
theorem conv2dInputGradFormula_eq (W : Kernel4 oc ic k k) (dy : Tensor3 oc h w) :
    conv2dInputGradFormula W dy = TauCeti.convTranspose2d 1 ((k - 1) / 2) W dy := by
  funext ci hi wi
  rw [TauCeti.convTranspose2d_apply_eq_sum]
  simp only [conv2dInputGradFormula, TauCeti.upsampleRead_one, TauCeti.padRead_eq_sum, mul_sum,
    mul_ite, mul_zero]
  refine sum_congr rfl fun co _ => ?_
  refine Eq.trans ?_ (sum_comm₄ _).symm
  refine sum_congr rfl fun u _ => sum_congr rfl fun v _ => ?_
  split_ifs with hg
  · have hc : ((u : ℕ) : ℤ) = (hi : ℕ) - (((⟨hi + (k - 1) / 2 - u, hg.2.1⟩ : Fin k) : ℕ) -
          ((k - 1) / 2 : ℕ)) ∧
        ((v : ℕ) : ℤ) = (wi : ℕ) - (((⟨wi + (k - 1) / 2 - v, hg.2.2.2⟩ : Fin k) : ℕ) -
          ((k - 1) / 2 : ℕ)) := by
      constructor <;> (simp only []; omega)
    rw [Fintype.sum_eq_single ⟨hi + (k - 1) / 2 - u, hg.2.1⟩,
      Fintype.sum_eq_single ⟨wi + (k - 1) / 2 - v, hg.2.2.2⟩, ite_eq_left hc]
    · intro b' hb
      refine ite_eq_right fun hcond => hb (Fin.ext ?_)
      have := hcond.2
      simp only []
      omega
    · intro a ha
      refine sum_eq_zero fun b' _ => ite_eq_right fun hcond => ha (Fin.ext ?_)
      have := hcond.1
      simp only []
      omega
  · symm
    refine sum_eq_zero fun a _ => sum_eq_zero fun b' _ => ite_eq_right fun hcond => hg ?_
    have ha := a.isLt
    have hb := b'.isLt
    obtain ⟨h1, h2⟩ := hcond
    exact ⟨by omega, by omega, by omega, by omega⟩

/-- **The kernel backward is TauCeti's `kernelGrad`** at stride one and padding `(k − 1) / 2`. -/
theorem conv2dWeightGrad_eq (W : Kernel4 oc ic k k) (b : Vec oc) (x : Tensor3 ic h w)
    (dy : Tensor3 oc h w) :
    conv2dWeightGrad W b x dy = TauCeti.kernelGrad 1 ((k - 1) / 2) x dy := by
  funext o c a b'
  rw [TauCeti.kernelGrad_apply]
  simp only [conv2dWeightGrad, conv2dWeightGradHasVJP, Kernel4.unflatten, Tensor3.flatten,
    Equiv.symm_apply_apply]
  refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
  rw [mul_comm]
  congr 1
  simp only [Nat.cast_one, one_mul]
  exact padTap_eq_padRead x c ((k - 1) / 2) a i b' j

/-- **The bias backward is the spatial sum**: the VJP-framework `conv2dBiasGrad` is the closed
form `conv2dBiasGradFormula`, TauCeti's bias gradient. -/
theorem conv2dBiasGrad_eq {kH kW : ℕ} (W : Kernel4 oc ic kH kW) (b : Vec oc)
    (x : Tensor3 ic h w) (dy : Tensor3 oc h w) :
    conv2dBiasGrad W b x dy = conv2dBiasGradFormula dy := by
  funext o
  simp only [conv2dBiasGrad, conv2dBiasGradHasVJP, conv2dBiasGradFormula, Tensor3.flatten,
    Equiv.symm_apply_apply]

/-- **The input backward is the adjoint of the bias-free layer.** Read off TauCeti's
`conv2d_adjoint`. -/
theorem sum_conv2d_mul_eq_sum_mul_inputGrad (W : Kernel4 oc ic k k) (x : Tensor3 ic h w)
    (y : Tensor3 oc h w) :
    ∑ o, ∑ i, ∑ j, conv2d W 0 x o i j * y o i j =
      ∑ c, ∑ u, ∑ v, x c u v * conv2dInputGradFormula W y c u v := by
  simp only [conv2d_eq, Pi.zero_apply, zero_add, conv2dInputGradFormula_eq]
  exact TauCeti.conv2d_adjoint 1 ((k - 1) / 2) W x y

/-- **For an odd kernel the input backward is our own layer at the flipped, channel-transposed
kernel**, with zero bias. Read off TauCeti's `convTranspose2d_one_of_odd`. -/
theorem conv2dInputGradFormula_eq_conv2d_flipTranspose (hk : Odd k) (W : Kernel4 oc ic k k)
    (dy : Tensor3 oc h w) :
    conv2dInputGradFormula W dy = conv2d (TauCeti.flipTranspose W) 0 dy := by
  funext c u v
  rw [conv2dInputGradFormula_eq, TauCeti.convTranspose2d_one_of_odd hk, conv2d_eq,
    Pi.zero_apply, zero_add]

/-- **The derivative of the layer in all three arguments, in our backward passes.** For a
cotangent `g`, the pairing `(W, b, x) ↦ ∑ g · conv2d W b x` is differentiable, and its derivative
in the direction `(V, β, ξ)` is `⟨V, conv2dWeightGrad⟩ + ⟨β, conv2dBiasGradFormula⟩ +
⟨ξ, conv2dInputGradFormula⟩`. Read off TauCeti's `fderiv_conv2dLayer`. -/
theorem fderiv_conv2d_pairing (g : Tensor3 oc h w) (W : Kernel4 oc ic k k) (b : Vec oc)
    (x : Tensor3 ic h w) (V : Kernel4 oc ic k k) (β : Vec oc) (ξ : Tensor3 ic h w) :
    fderiv ℝ (fun θ : Kernel4 oc ic k k × Vec oc × Tensor3 ic h w =>
        ∑ o, ∑ i, ∑ j, g o i j * conv2d θ.1 θ.2.1 θ.2.2 o i j) (W, b, x) (V, β, ξ) =
      (∑ o, ∑ c, ∑ a, ∑ b', V o c a b' * conv2dWeightGrad W b x g o c a b') +
        (∑ o, β o * conv2dBiasGradFormula g o) +
        ∑ c, ∑ u, ∑ v, ξ c u v * conv2dInputGradFormula W g c u v := by
  have hfun : (fun θ : Kernel4 oc ic k k × Vec oc × Tensor3 ic h w =>
        ∑ o, ∑ i, ∑ j, g o i j * conv2d θ.1 θ.2.1 θ.2.2 o i j) =
      fun θ => ∑ o, ∑ i, ∑ j,
        g o i j * (TauCeti.conv2d 1 ((k - 1) / 2) θ.1 θ.2.2 o i j + θ.2.1 o) := by
    funext θ
    simp only [conv2d_eq, add_comm]
  rw [hfun, (TauCeti.fderiv_conv2dLayer 1 ((k - 1) / 2) g W b x).2 V β ξ, conv2dWeightGrad_eq,
    conv2dInputGradFormula_eq]
  rfl

end ConvBridge
end Proofs
