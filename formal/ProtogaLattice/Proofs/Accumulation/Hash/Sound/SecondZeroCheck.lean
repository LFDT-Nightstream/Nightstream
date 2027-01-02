import ProtogaLattice.Proofs.Accumulation.Hash.Step
import ProtogaLattice.Proofs.Accumulation.Hash.Sound.ZeroCheck

/-!
# The zero-check of the second sum-check

Paper: ePrint 2025/753, Lemma 8.4, the bound `ε_zc ≤ log r / |F|` for one candidate word. The
second sum-check batches the `r = 2^ρ` evaluation claims `û(ζ_i) = ν_i` with `eq(i, ξ)`. If one of
them is false, its claimed sum `σ⁽²⁾ = ∑_i eq(i, ξ) ν_i` is its true sum on a share at most
`ρ / |K|` of the `ξ`.

* `second_zerocheck_iff`: the claim is true at `ξ` exactly when the fold by `ξ` of the family
  `i ↦ û(ζ_i) − ν_i` is zero.
* `evalGap_ne_zero`: a false evaluation claim makes that family non-zero.
* One coordinate of `ξ` at a time: `card_foldHead_eq_zero_le` or `card_prefixFold_eq_zero_le`
  (`Sound.ZeroCheck`) at that family.
* `second_zerocheck_density`, `density_evalGap_le`: all `ρ` at once, for the sum-check's claim and
  for the batched differences.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset ProtogaLattice.RoK ProtogaLattice.Compression.Lib

section Algebra

variable {K : Type*} [Field K] {ν ρ : ℕ} (u : (Fin ν → Bool) → K)
  (ζs : (Fin ρ → Bool) → Fin ν → K) (νs : (Fin ρ → Bool) → K)

/-- The second sum-check's claim is true at `ξ` exactly when the differences `û(ζ_i) − ν_i` fold
to zero by `ξ`. -/
theorem second_zerocheck_iff (ξ : Fin ρ → K) :
    ∑ a, secondSummand ξ ζs u (cube a) = secondTarget ξ νs ↔
      mlFold ξ (fun i => mleVal u (ζs i) - νs i) = 0 := by
  rw [sum_secondSummand, ← sub_eq_zero]
  simp only [secondTarget, mlFold, smul_eq_mul, mul_sub, sum_sub_distrib]

variable {u ζs νs}

theorem evalGap_ne_zero (hfalse : ∃ i, mleVal u (ζs i) ≠ νs i) :
    (fun i => mleVal u (ζs i) - νs i) ≠ 0 := by
  obtain ⟨i, hi⟩ := hfalse
  exact fun h => hi (sub_eq_zero.mp (congrFun h i))

end Algebra

variable {K : Type} [Field K] [Fintype K] [DecidableEq K] {ν ρ : ℕ} {u : (Fin ν → Bool) → K}
  {ζs : (Fin ρ → Bool) → Fin ν → K} {νs : (Fin ρ → Bool) → K}

/-- The batched differences of the evaluation claims, one of them non-zero, vanish on a share at
most `ρ / |K|` of the `ξ`. -/
theorem density_evalGap_le (hfalse : ∃ i, mleVal u (ζs i) ≠ νs i) :
    density (univ.filter fun ξ : Fin ρ → K =>
      ∑ i, eqVal (cube i) ξ * (mleVal u (ζs i) - νs i) = 0) ≤ (ρ : ℝ) / Fintype.card K :=
  density_mlFold_eq_zero_le (K := K) ρ (evalGap_ne_zero hfalse)

/-- **The zero-check of the second sum-check** (ePrint 2025/753, Lemma 8.4, for one candidate
word). If some evaluation claim is false, the claimed sum `σ⁽²⁾` is the true sum on a share at
most `ρ / |K|` of the `ξ`. -/
theorem second_zerocheck_density (hfalse : ∃ i, mleVal u (ζs i) ≠ νs i) :
    density (univ.filter fun ξ : Fin ρ → K =>
      ∑ a, secondSummand ξ ζs u (cube a) = secondTarget ξ νs) ≤ (ρ : ℝ) / Fintype.card K := by
  refine (density_mono fun ξ hξ => ?_).trans
    (density_mlFold_eq_zero_le (K := K) ρ (evalGap_ne_zero hfalse))
  rw [mem_filter] at hξ ⊢
  exact ⟨mem_univ ξ, (second_zerocheck_iff u ζs νs ξ).mp hξ.2⟩

end ProtogaLattice.Protocols.HashAccumulation
