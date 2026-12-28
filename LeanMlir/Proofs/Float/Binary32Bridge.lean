module

public import LeanMlir.Proofs.Float.Binary32Instance
public import TauCeti.NumericalAnalysis.FloatingPoint.Rounding.RelativeError

@[expose] public section

/-!
# The `rndP` grid ↔ TauCeti's floating-point formats

`Float/RndP` rounds to nearest on a grid with a `p`-bit fraction and every exponent: no
overflow, no subnormal floor. `Float/Binary32Instance` names the `p = 23` grid `binary32` and
says, under "what stays trusted", that the real format has both and that no subnormal-aware model
is stated.

TauCeti's `NumericalAnalysis/FloatingPoint` has the real formats: a `FloatingPointFormat` is a
finite set of numbers with bounded exponents and gradual underflow, `binary32` and `binary64` are
instances, and `IsRoundToNearest` is any map onto a nearest number of the format.

The lemmas here say how far the grid is from the format, for every format of radix `2` and
precision `p + 1`:

* `exponent_eq`, `quantum_eq`, `rndP_eq`: on `|x| ≥ minNormal`, TauCeti's exponent is
  `Int.log 2 |x|`, its quantum is our grid step `2^(e − p)`, and `rndP p x` is `x` rounded to the
  nearest multiple of the quantum.
* `rndP_mem_numbers`, `abs_rndP_sub_le`: on the normal range, `rndP p x` is a number of the
  format, and no number of the format is closer to `x`.
* `abs_sub_eq_abs_rndP_sub`, `eq_rndP_of_forall_lt`: so every round-to-nearest function of the
  format makes the same error as `rndP p` on the normal range, and is equal to it wherever the
  nearest number is unique. The two can differ only at a tie, where `rndP` goes up and IEEE goes
  to even.

For binary32, with `FloatingPointFormat.binary32` TauCeti's format and `binary32` our
`FloatModel`:

* `u32_eq_unitRoundoff`: our `u32` is its unit roundoff.
* `rndP_isNearest_binary32`, `binary32_abs_sub_eq`, `binary32_eq_rnd`: the three statements above
  at `p = 23`, the last two against our `binary32.rnd`.
* `binary32_abs_sub_le`: a round-to-nearest function of the real format satisfies our
  `FloatModel` bound `|r x − x| ≤ u32 · |x|` on the normal range.
* `binary32_abs_sub_le_of_abs_le_maxFinite`: the subnormal-aware bound. Below overflow,
  `|r x − x| ≤ u32 · |x| + u32 · 2^(−126)`; the second term is half the subnormal spacing. Read
  off TauCeti's `IsRounding.exists_relative_add_absolute`.

What stays trusted is unchanged in kind and smaller in extent: that the hardware rounds to
nearest on this format, and its operation order. Above `maxFinite` the grid and the format part
ways and nothing here speaks.

Opt-in: no other proof module imports this file.
-/

namespace Proofs
namespace Binary32Bridge

open TauCeti TauCeti.FloatingPointFormat

/-! ### Rounding to a multiple of a step -/

/-- Rounding does not leave a symmetric integer range. -/
private theorem abs_round_le {y : ℝ} {N : ℤ} (h : |y| ≤ N) : |round y| ≤ N := by
  rw [abs_le] at h ⊢
  rw [round_eq]
  constructor
  · rw [Int.le_floor]
    push_cast
    linarith [h.1]
  · rw [Int.floor_le_iff]
    linarith [h.2]

/-- `round (x / q) * q` is at least as close to `x` as every multiple of `q`. -/
private theorem abs_round_mul_sub_le (x : ℝ) {q : ℝ} (hq : 0 < q) (N : ℤ) :
    |(round (x / q) : ℝ) * q - x| ≤ |(N : ℝ) * q - x| := by
  have h1 : (round (x / q) : ℝ) * q - x = -((x / q - round (x / q)) * q) := by
    rw [sub_mul, div_mul_cancel₀ x hq.ne']
    ring
  have h2 : (N : ℝ) * q - x = -((x / q - N) * q) := by
    rw [sub_mul, div_mul_cancel₀ x hq.ne']
    ring
  rw [h1, h2, abs_neg, abs_neg, abs_mul, abs_mul]
  exact mul_le_mul_of_nonneg_right (round_le _ _) (abs_nonneg _)

/-! ### The grid inside a format of radix `2` and precision `p + 1` -/

section Format

variable (F : FloatingPointFormat) {p : ℕ}

/-- At or above the least normal number, TauCeti's exponent is the binade exponent `rndP` uses. -/
theorem exponent_eq (hr : F.radix = 2) {x : ℝ} (hx : F.minNormal ≤ |x|) :
    F.exponent x = Int.log 2 |x| := by
  have hpos : 0 < |x| := F.minNormal_pos.trans_le hx
  have hle : F.emin ≤ Int.log 2 |x| := by
    apply (Int.zpow_le_iff_le_log (by norm_num) hpos).mp
    rw [F.minNormal_def, hr] at hx
    exact_mod_cast hx
  rw [F.exponent_def, hr, max_eq_right hle]

/-- At or above the least normal number, TauCeti's quantum is the grid step `2^(e − p)`. -/
theorem quantum_eq (hr : F.radix = 2) (hp : F.precision = p + 1) {x : ℝ}
    (hx : F.minNormal ≤ |x|) : F.quantum x = (2 : ℝ) ^ (Int.log 2 |x| - (p : ℤ)) := by
  rw [F.quantum_def, exponent_eq F hr hx, hr, hp]
  push_cast
  congr 1
  ring

/-- At or above the least normal number, `rndP p x` is `x` rounded to the nearest multiple of
TauCeti's quantum. -/
theorem rndP_eq (hr : F.radix = 2) (hp : F.precision = p + 1) {x : ℝ}
    (hx : F.minNormal ≤ |x|) :
    rndP p x = (round (x / F.quantum x) : ℝ) * F.quantum x := by
  have hx0 : x ≠ 0 := abs_pos.mp (F.minNormal_pos.trans_le hx)
  rw [quantum_eq F hr hp hx, rndP, ite_eq_right hx0]

/-- **On the normal range, `rndP p x` is a number of the format.** -/
theorem rndP_mem_numbers (hr : F.radix = 2) (hp : F.precision = p + 1) {x : ℝ}
    (hx : x ∈ F.normalRange) : rndP p x ∈ F.numbers := by
  obtain ⟨hlo, hhi⟩ := F.mem_normalRange_iff.1 hx
  have hx0 : x ≠ 0 := abs_pos.mp (F.minNormal_pos.trans_le hlo)
  have hq := F.quantum_pos x
  rw [rndP_eq F hr hp hlo]
  have hexp : F.exponent x ≤ F.emax := F.exponent_le_emax_of_abs_le_maxFinite hx0 hhi
  have hm : |round (x / F.quantum x)| ≤ (F.radix : ℤ) ^ F.precision := by
    apply abs_round_le
    rw [abs_div, abs_of_pos hq, div_le_iff₀ hq]
    push_cast
    exact (F.abs_lt_radix_pow_mul_quantum x).le
  rcases F.intCast_mul_quantum_mem_numbers_or_maxFinite_lt hexp hm with h | h
  · exact h
  · exfalso
    obtain ⟨N, hN⟩ := F.exists_int_mul_quantum F.maxFinite_mem_numbers
      (F.exponent_mono hx0 (by rwa [abs_of_pos F.maxFinite_pos]))
    have hmN : |round (x / F.quantum x)| ≤ N :=
      abs_round_le (by rw [abs_div, abs_of_pos hq, div_le_iff₀ hq, ← hN]; exact hhi)
    have hle : |(round (x / F.quantum x) : ℝ) * F.quantum x| ≤ F.maxFinite := by
      rw [abs_mul, abs_of_pos hq, hN]
      exact mul_le_mul_of_nonneg_right (by exact_mod_cast hmN) hq.le
    linarith

/-- **On the normal range, no number of the format is closer to `x` than `rndP p x`.** A number
in the binade of `x` or above is a multiple of the quantum, and `rndP` rounds to the nearest
multiple. A number below the binade is farther from `x` than the bottom of the binade, which is a
multiple. -/
theorem abs_rndP_sub_le (hr : F.radix = 2) (hp : F.precision = p + 1) {x : ℝ}
    (hx : x ∈ F.normalRange) {t : ℝ} (ht : t ∈ F.numbers) : |rndP p x - x| ≤ |t - x| := by
  obtain ⟨hlo, -⟩ := F.mem_normalRange_iff.1 hx
  have hpos : 0 < |x| := F.minNormal_pos.trans_le hlo
  have hx0 : x ≠ 0 := abs_pos.mp hpos
  have hq := F.quantum_pos x
  rw [rndP_eq F hr hp hlo]
  rcases le_or_gt (F.exponent x) (F.exponent t) with h | h
  · obtain ⟨N, hN⟩ := F.exists_int_mul_quantum ht h
    rw [hN]
    exact abs_round_mul_sub_le x hq N
  · -- `t` lies below the binade `[2^e, 2^(e+1))` of `x`.
    have he := exponent_eq F hr hlo
    have h2e : (2 : ℝ) ^ Int.log 2 |x| ≤ |x| := by
      exact_mod_cast Int.zpow_log_le_self (b := 2) (by norm_num) hpos
    have htlt : |t| < (2 : ℝ) ^ Int.log 2 |x| := by
      rcases eq_or_ne t 0 with rfl | ht0
      · simpa using zpow_pos (by norm_num : (0 : ℝ) < 2) (Int.log 2 |x|)
      · have hlog : Int.log 2 |t| < Int.log 2 |x| := by
          have := F.log_le_exponent t
          rw [hr] at this
          omega
        exact_mod_cast (Int.lt_zpow_iff_log_lt (b := 2) (by norm_num) (abs_pos.mpr ht0)).mpr hlog
    -- The bottom of the binade, with the sign of `x`, is a multiple of the quantum.
    have hpow : ((2 ^ p : ℤ) : ℝ) * F.quantum x = (2 : ℝ) ^ Int.log 2 |x| := by
      rw [quantum_eq F hr hp hlo]
      push_cast
      rw [← zpow_natCast (2 : ℝ) p, ← zpow_add₀ (by norm_num : (2 : ℝ) ≠ 0)]
      congr 1
      ring
    obtain ⟨E, hE⟩ : ∃ E : ℝ, E = (2 : ℝ) ^ Int.log 2 |x| := ⟨_, rfl⟩
    rw [← hE] at h2e htlt hpow
    have hb : ∃ N : ℤ, |(N : ℝ) * F.quantum x - x| = |x| - E := by
      rcases lt_or_gt_of_ne hx0 with hneg | hposx
      · refine ⟨-(2 ^ p : ℤ), ?_⟩
        rw [abs_of_neg hneg] at h2e ⊢
        rw [Int.cast_neg, neg_mul, hpow, abs_of_nonneg (by linarith)]
        ring
      · refine ⟨(2 ^ p : ℤ), ?_⟩
        rw [abs_of_pos hposx] at h2e ⊢
        rw [hpow, abs_sub_comm, abs_of_nonneg (by linarith)]
    obtain ⟨N, hN⟩ := hb
    calc |(round (x / F.quantum x) : ℝ) * F.quantum x - x|
        ≤ |(N : ℝ) * F.quantum x - x| := abs_round_mul_sub_le x hq N
      _ = |x| - E := hN
      _ ≤ |x| - |t| := by linarith
      _ ≤ |x - t| := abs_sub_abs_le_abs_sub x t
      _ = |t - x| := abs_sub_comm x t

/-- **Every round-to-nearest function of the format makes the same error as `rndP p` on the
normal range.** -/
theorem abs_sub_eq_abs_rndP_sub (hr : F.radix = 2) (hp : F.precision = p + 1) {r : ℝ → ℝ}
    (h : F.IsRoundToNearest r) {x : ℝ} (hx : x ∈ F.normalRange) :
    |r x - x| = |rndP p x - x| :=
  le_antisymm ((F.isRoundToNearest_iff.1 h x).2 _ (rndP_mem_numbers F hr hp hx))
    (abs_rndP_sub_le F hr hp hx (F.isRoundToNearest_iff.1 h x).1)

/-- **Away from ties, every round-to-nearest function of the format is `rndP p`** on the normal
range: if `rndP p x` is strictly closer to `x` than every other number of the format, then
`r x = rndP p x`. -/
theorem eq_rndP_of_forall_lt (hr : F.radix = 2) (hp : F.precision = p + 1) {r : ℝ → ℝ}
    (h : F.IsRoundToNearest r) {x : ℝ} (hx : x ∈ F.normalRange)
    (huniq : ∀ t ∈ F.numbers, t ≠ rndP p x → |rndP p x - x| < |t - x|) : r x = rndP p x := by
  by_contra hne
  have h1 := huniq (r x) (F.isRoundToNearest_iff.1 h x).1 hne
  have h2 := abs_sub_eq_abs_rndP_sub F hr hp h hx
  linarith

end Format

/-! ### binary32 -/

section Binary32

/-- TauCeti's IEEE 754 binary32 format. `binary32` alone is our `FloatModel`. -/
local notation "F32" => FloatingPointFormat.binary32

/-- Our `u32` is the unit roundoff of TauCeti's binary32 format. -/
theorem u32_eq_unitRoundoff : u32 = unitRoundoff F32 .nearest := by
  rw [binary32_unitRoundoff, u32, zpow_neg]
  norm_num

/-- **On the normal range of binary32, `rndP 23 x` is a nearest number of the format.** -/
theorem rndP_isNearest_binary32 {x : ℝ} (hx : x ∈ normalRange F32) :
    rndP 23 x ∈ numbers F32 ∧ ∀ t ∈ numbers F32, |rndP 23 x - x| ≤ |t - x| :=
  ⟨rndP_mem_numbers F32 binary32_radix binary32_precision hx,
    fun _ ht => abs_rndP_sub_le F32 binary32_radix binary32_precision hx ht⟩

/-- **Our `binary32` model makes the error of the real format** on its normal range, against
every round-to-nearest function of the format. -/
theorem binary32_abs_sub_eq {r : ℝ → ℝ} (h : IsRoundToNearest F32 r) {x : ℝ}
    (hx : x ∈ normalRange F32) : |r x - x| = |binary32.rnd x - x| :=
  abs_sub_eq_abs_rndP_sub F32 binary32_radix binary32_precision h hx

/-- **Away from ties, our `binary32` model is the real format's rounding** on its normal
range. -/
theorem binary32_eq_rnd {r : ℝ → ℝ} (h : IsRoundToNearest F32 r) {x : ℝ}
    (hx : x ∈ normalRange F32)
    (huniq : ∀ t ∈ numbers F32, t ≠ binary32.rnd x → |binary32.rnd x - x| < |t - x|) :
    r x = binary32.rnd x :=
  eq_rndP_of_forall_lt F32 binary32_radix binary32_precision h hx huniq

/-- **The real format satisfies the `FloatModel` bound on its normal range**:
`|r x − x| ≤ u32 · |x|` for every round-to-nearest function of binary32. -/
theorem binary32_abs_sub_le {r : ℝ → ℝ} (h : IsRoundToNearest F32 r) {x : ℝ}
    (hx : x ∈ normalRange F32) : |r x - x| ≤ u32 * |x| := by
  rw [binary32_abs_sub_eq h hx]
  exact binary32.err x

/-- **The subnormal-aware bound.** Below overflow, every round-to-nearest function of binary32
satisfies `|r x − x| ≤ u32 · |x| + u32 · 2^(−126)`: the relative model, plus half the subnormal
spacing. Read off TauCeti's `IsRounding.exists_relative_add_absolute`. -/
theorem binary32_abs_sub_le_of_abs_le_maxFinite {r : ℝ → ℝ} (h : IsRoundToNearest F32 r)
    {x : ℝ} (hx : |x| ≤ maxFinite F32) :
    |r x - x| ≤ u32 * |x| + u32 * (2 : ℝ) ^ (-126 : ℤ) := by
  obtain ⟨y, ε, η, hy, hyx, hε, hη, -⟩ :=
    (isRounding_nearest_coe F32 h).exists_relative_add_absolute hx
  have hry : r x = y := by exact_mod_cast hy
  have hmin : minNormal F32 = (2 : ℝ) ^ (-126 : ℤ) := by
    rw [minNormal_def]
    norm_num
  rw [← u32_eq_unitRoundoff] at hε hη
  rw [hmin] at hη
  have hsub : r x - x = x * ε + η := by rw [hry, hyx]; ring
  rw [hsub]
  calc |x * ε + η| ≤ |x| * |ε| + |η| := (abs_add_le _ _).trans_eq (by rw [abs_mul])
    _ ≤ |x| * u32 + (2 : ℝ) ^ (-126 : ℤ) * u32 :=
        add_le_add (mul_le_mul_of_nonneg_left hε (abs_nonneg _)) hη
    _ = u32 * |x| + u32 * (2 : ℝ) ^ (-126 : ℤ) := by ring

end Binary32

end Binary32Bridge
end Proofs
