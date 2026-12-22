module

public import LeanMlir.Proofs.Architectures.Softmax
public import LeanMlir.Proofs.Architectures.Attention
public import TauCeti.Analysis.SpecialFunctions.Softmax.CrossEntropy
public import TauCeti.Analysis.SpecialFunctions.Softmax.Attention

@[expose] public section

/-!
# Softmax, cross-entropy and attention ↔ TauCeti bridge

`Architectures/Softmax` and `Architectures/Attention` state softmax, cross-entropy at a hard
label and scaled dot-product attention on `Vec n = Fin n → ℝ` and `Mat m n`, with derivatives as
`pdiv` and backward passes written out by hand. TauCeti's
`Analysis/SpecialFunctions/Softmax/{Basic,CrossEntropy,Attention}` states the same functions on
any finite index type, with `fderiv` and a soft label `y`.

The lemmas here match the two, in the style of `Certificates/TauCetiBridge`:

* `softmax_eq`, `crossEntropy_eq`: softmax is TauCeti's, and cross-entropy at a hard label is
  TauCeti's at the one-hot label.
* `softmax_differentiable'`, `pdiv_softmax'`, `crossEntropy_differentiable'`,
  `softmaxCE_grad'`: smoothness, the softmax Jacobian and the `softmax − onehot` gradient, read
  off `differentiable_softmax`, `fderiv_softmax_apply`, `differentiable_crossEntropy` and
  `hasFDerivAt_crossEntropy`.
* `sdpaWeights_eq`, `sdpa_eq`: the attention weights and scaled dot-product attention are
  TauCeti's `attentionProbs` and `attention`.
* `sdpaBackQ_eq`, `sdpaBackK_eq`, `sdpaBackV_eq`: the three hand-written backward passes are
  TauCeti's `attentionBackQ`, `attentionBackK`, `attentionBackV`.
* `sum_attentionDeriv_dotProduct_sdpaBack`: so TauCeti's adjoint identity holds of ours.

Opt-in: no other proof module imports this file.
-/

open Matrix

namespace Proofs
namespace SoftmaxBridge

/-! ### Softmax and cross-entropy -/

/-- `softmax c` is TauCeti's `softmax` on `Fin c`. -/
theorem softmax_eq (c : Nat) : softmax c = (TauCeti.softmax : (Fin c → ℝ) → Fin c → ℝ) := by
  funext z j
  rw [softmax_apply, TauCeti.softmax_apply]

/-- Cross-entropy at a hard label is TauCeti's `crossEntropy` at the one-hot label. -/
theorem crossEntropy_eq (c : Nat) (z : Vec c) (label : Fin c) :
    crossEntropy c z label = TauCeti.crossEntropy (oneHot c label) z := by
  rw [TauCeti.crossEntropy_def, crossEntropy, softmax_eq]
  simp [oneHot]

/-- Softmax is differentiable, read off TauCeti's `differentiable_softmax`. -/
theorem softmax_differentiable' (c : Nat) : Differentiable ℝ (softmax c) := by
  rw [softmax_eq]
  exact TauCeti.differentiable_softmax

/-- The softmax Jacobian, `∂ softmax_j / ∂ z_i = p_j (δ_ij − p_i)`, read off TauCeti's
`fderiv_softmax_apply`. -/
theorem pdiv_softmax' (c : Nat) (z : Vec c) (i j : Fin c) :
    pdiv (softmax c) z i j =
      softmax c z j * ((if i = j then 1 else 0) - softmax c z i) := by
  rw [pdiv, softmax_eq, TauCeti.fderiv_softmax_apply, TauCeti.softmaxJacobian_mulVec]
  simp [dotProduct, basisVec, eq_comm]

/-- Cross-entropy at a hard label is differentiable in the logits, read off TauCeti's
`differentiable_crossEntropy`. -/
theorem crossEntropy_differentiable' (c : Nat) (label : Fin c) :
    Differentiable ℝ (fun z : Vec c => crossEntropy c z label) := by
  have h : (fun z : Vec c => crossEntropy c z label) = TauCeti.crossEntropy (oneHot c label) :=
    funext fun z => crossEntropy_eq c z label
  rw [h]
  exact TauCeti.differentiable_crossEntropy _

/-- **The softmax cross-entropy gradient is `softmax − onehot`**, read off TauCeti's
`hasFDerivAt_crossEntropy`: its gradient at a soft label `y` is `(∑ y) • softmax z − y`, and a
one-hot label sums to `1`. -/
theorem softmaxCE_grad' (c : Nat) (logits : Vec c) (label : Fin c) (j : Fin c) :
    pdiv (fun (z : Vec c) (_ : Fin 1) => crossEntropy c z label) logits j 0
      = softmax c logits j - oneHot c label j := by
  have hsum : ∑ k, oneHot c label k = 1 := by simp [oneHot]
  have hf : (fun (z : Vec c) (_ : Fin 1) => crossEntropy c z label) =
      fun z _ => TauCeti.crossEntropy (oneHot c label) z :=
    funext fun z => funext fun _ => crossEntropy_eq c z label
  have hd : HasFDerivAt (fun (z : Vec c) (_ : Fin 1) => TauCeti.crossEntropy (oneHot c label) z)
      (ContinuousLinearMap.pi fun _ : Fin 1 =>
        TauCeti.dotProductCLM ((∑ k, oneHot c label k) • TauCeti.softmax logits -
          oneHot c label)) logits :=
    hasFDerivAt_pi.2 fun _ => TauCeti.hasFDerivAt_crossEntropy (oneHot c label) logits
  rw [pdiv, hf, hd.fderiv, hsum, softmax_eq]
  simp [dotProduct, basisVec]

/-! ### Scaled dot-product attention -/

/-- The attention weights are TauCeti's `attentionProbs`. -/
theorem sdpaWeights_eq (n d : Nat) (Q K : Mat n d) :
    sdpaWeights n d Q K = TauCeti.attentionProbs Q K := by
  funext i
  rw [TauCeti.attentionProbs_def]
  show softmax n _ = _
  rw [softmax_eq]
  congr 1
  funext j
  rw [TauCeti.attentionScores_apply]
  simp [sdpaScale, Mat.mul, Mat.transpose, dotProduct, div_eq_inv_mul]

/-- Scaled dot-product attention is TauCeti's `attention`. -/
theorem sdpa_eq (n d : Nat) (Q K V : Mat n d) : sdpa n d Q K V = TauCeti.attention Q K V := by
  rw [sdpa_eq_mul_weights]
  funext i l
  rw [TauCeti.attention_apply, sdpaWeights_eq]
  rfl

/-- The score cotangent, before the `1/√d` scale, is TauCeti's `attentionBackScores`. -/
theorem sdpaDScaled_eq (n d : Nat) (Q K V dOut : Mat n d) :
    sdpaDScaled n d Q K V dOut = TauCeti.attentionBackScores Q K V dOut := by
  funext i j
  rw [TauCeti.attentionBackScores_apply, ← sdpaWeights_eq]
  simp [sdpaDScaled, sdpaDWeights, Mat.mul, Mat.transpose, dotProduct]

/-- The backward pass to the queries is TauCeti's `attentionBackQ`. -/
theorem sdpaBackQ_eq (n d : Nat) (Q K V dOut : Mat n d) :
    sdpaBackQ n d Q K V dOut = TauCeti.attentionBackQ Q K V dOut := by
  funext i l
  rw [TauCeti.attentionBackQ_def, ← sdpaDScaled_eq]
  simp [sdpaBackQ, sdpaDScores, sdpaScale, Mat.mul, Finset.mul_sum, mul_assoc]

/-- The backward pass to the keys is TauCeti's `attentionBackK`. -/
theorem sdpaBackK_eq (n d : Nat) (Q K V dOut : Mat n d) :
    sdpaBackK n d Q K V dOut = TauCeti.attentionBackK Q K V dOut := by
  funext j l
  rw [TauCeti.attentionBackK_def, ← sdpaDScaled_eq]
  simp [sdpaBackK, sdpaDScores, sdpaScale, Mat.mul, Mat.transpose, Finset.mul_sum, mul_assoc]

/-- The backward pass to the values is TauCeti's `attentionBackV`. -/
theorem sdpaBackV_eq (n d : Nat) (Q K V dOut : Mat n d) :
    sdpaBackV n d Q K V dOut = TauCeti.attentionBackV Q K dOut := by
  funext j l
  rw [TauCeti.attentionBackV_def, ← sdpaWeights_eq]
  simp [sdpaBackV, Mat.mul, Mat.transpose]

/-- **TauCeti's adjoint identity, for the hand-written backward passes.** Pairing the derivative
of attention in the direction `(dQ, dK, dV)` with an output cotangent `dOut` is the pairing of
the direction with `sdpaBackQ`, `sdpaBackK` and `sdpaBackV`. -/
theorem sum_attentionDeriv_dotProduct_sdpaBack (n d : Nat) (Q K V dQ dK dV dOut : Mat n d) :
    ∑ i, TauCeti.attentionDeriv Q K V dQ dK dV i ⬝ᵥ dOut i =
      ∑ i, dQ i ⬝ᵥ sdpaBackQ n d Q K V dOut i + ∑ j, dK j ⬝ᵥ sdpaBackK n d Q K V dOut j +
        ∑ j, dV j ⬝ᵥ sdpaBackV n d Q K V dOut j := by
  rw [sdpaBackQ_eq, sdpaBackK_eq, sdpaBackV_eq]
  exact TauCeti.sum_attentionDeriv_dotProduct Q K V dQ dK dV dOut

end SoftmaxBridge
end Proofs
