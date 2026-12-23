import ProtogaLattice.Spec.Parameters.V2Key28
import ProtogaLattice.Implementation.Folding.Lane.Computation.CompressError

/-! # Profile ceiling comparisons and verifier error for 128 claims -/

namespace ProtogaLattice.Params

/-- Externally derived 128-bit ADPS16 quantum L2 bound ceiling (rounded down to 10^8) for
`(κ = 16, N = 64, m = 2^18, q = 2^64 - 59)`, verified outside Lean by `paper/checks/v2_security.py`
(`83.8e9` gives `beta_bkz = 484` / 128.26 bits; `83.9e9` drops to `beta_bkz = 483` / 127.995 bits). -/
def adps16Ceiling : ℕ := 83800000000

/-- Integer comparison showing both rank-16 whole-witness L2 extraction norms sit below the
externally derived `adps16Ceiling` threshold; lattice-cost estimation stays outside Lean. -/
theorem v2Key28_bounds_below_ceiling :
    v2Key28.wholeL2MSIS.β < adps16Ceiling ∧
    v2Key28Ternary.wholeL2MSIS.β < adps16Ceiling := by decide

end ProtogaLattice.Params

namespace ProtogaLattice.Exec.Compress.Lane

open Finset ProtogaLattice.Math ProtogaLattice.Protocols
open ProtogaLattice.Compression.Verifier
open ProtogaLattice.Params (v1Modulus)

variable {q : ℕ} [Fact q.Prime] {E : Type} [Field E] [Fintype E] [Algebra (ZMod q) E]
  {κ ℓ₀ ℓ₁ ℓz s n : ℕ} (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q (2 ^ ℓ₀)))
  (L : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : Fin n → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
  (bound : Fin n → ℕ) (table : Fin n → Bool) (lookups rowVars : ℕ) (layout : Layout n)

theorem error_le_key28 (vf : VerifierData (params (E := E) A L cs bound table lookups rowVars layout))
    (hq : q = v1Modulus) (card_E : Fintype.card E = q ^ 2) (hℓ₀ : ℓ₀ = 6) (hκ : κ = 16)
    (hs : s = 4) (hL : lookups = 4) (columns : vf.columnVars = 2)
    (cells : ∀ c, (layout.witness c).vars ≤ 24) (bounds : ∀ c, bound c ≤ 24576) {N S : ℕ}
    (claims : n ≤ N) (span : layout.spanVars ≤ S) :
    error vf ≤ N * (((2 ^ 24 + 49153 : ℕ) : ℝ) / v1Modulus) ^ 4 +
      ((((N - 1 + (21 + 63)) : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ) +
        ((2 + S : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ)) +
      3 / (v1Modulus ^ 2 : ℕ) + 2 / (v1Modulus ^ 2 : ℕ) + 2 / (v1Modulus ^ 2 : ℕ) := by
  subst hq hℓ₀ hκ hs hL
  have q_pos : (0 : ℝ) < v1Modulus := by norm_num [v1Modulus]
  have K_pos : (0 : ℝ) < (v1Modulus ^ 2 : ℕ) := by norm_num [v1Modulus]
  rw [error_params, card_E, columns]
  have tau : ∑ c, (if table c then (((2 ^ (layout.witness c).vars + (2 * bound c + 1) : ℕ) : ℝ) /
      v1Modulus) ^ 4 else 0) ≤ N * (((2 ^ 24 + 49153 : ℕ) : ℝ) / v1Modulus) ^ 4 := by
    have each : ∀ c, (if table c then (((2 ^ (layout.witness c).vars + (2 * bound c + 1) : ℕ) : ℝ) /
        v1Modulus) ^ 4 else 0) ≤ (((2 ^ 24 + 49153 : ℕ) : ℝ) / v1Modulus) ^ 4 := fun c => by
      split_ifs
      swap
      · positivity
      refine pow_le_pow_left₀ (by positivity) (div_le_div_of_nonneg_right ?_ q_pos.le) 4
      have := Nat.pow_le_pow_right two_pos (cells c)
      have := bounds c
      exact_mod_cast (by omega : 2 ^ (layout.witness c).vars + (2 * bound c + 1) ≤ 2 ^ 24 + 49153)
    refine (sum_le_sum fun c _ => each c).trans ?_
    rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    exact mul_le_mul_of_nonneg_right (by exact_mod_cast claims) (by positivity)
  have rings : (((n - 1 + (16 + 1 + 4 + (2 ^ 6 - 1))) : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ) ≤
      ((((N - 1 + (21 + 63)) : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ)) :=
    div_le_div_of_nonneg_right (by exact_mod_cast (by omega :
      n - 1 + (16 + 1 + 4 + (2 ^ 6 - 1)) ≤ N - 1 + (21 + 63))) K_pos.le
  have spanned : ((2 + layout.spanVars : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ) ≤
      ((2 + S : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ) :=
    div_le_div_of_nonneg_right (by exact_mod_cast (by omega : 2 + layout.spanVars ≤ 2 + S))
      K_pos.le
  push_cast at tau rings spanned ⊢
  linarith

theorem v2Key28_compress_error_128 (vf : VerifierData (params (E := E) A L cs bound table lookups rowVars layout))
    (hq : q = v1Modulus) (card_E : Fintype.card E = q ^ 2) (hℓ₀ : ℓ₀ = 6) (hκ : κ = 16)
    (hs : s = 4) (hL : lookups = 4) (columns : vf.columnVars = 2)
    (cells : ∀ c, (layout.witness c).vars ≤ 24) (bounds : ∀ c, bound c ≤ 24576)
    (claims : n ≤ 128) (span : layout.spanVars ≤ 31) : error vf ≤ 1 / 2 ^ 120 := by
  refine (error_le_key28 A L cs bound table lookups rowVars layout vf hq card_E hℓ₀ hκ hs hL
    columns cells bounds claims span).trans ?_
  norm_num [v1Modulus]

end ProtogaLattice.Exec.Compress.Lane
