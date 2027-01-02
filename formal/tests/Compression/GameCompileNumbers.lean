import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.Sound
import tests.Meta.AxiomAudit

/-!
# The compiled bound at `2^64` queries, runs of six draws and density `2^-119`

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

The right side of `Game.compiled_le_density_closed`
(`Proofs.Transcript.Duplex.GameCompile.Sound`) at the numbers of the direct close: runs of at
most six draws (`DirectCloseCoin.game_runsLe`), bad sets of density at most `1/2^119`
(`DirectCloseCoin.Fits`, `tests.V1R.TwoSlotRDirectCloseCoin`), a field of `2^64 − 59` elements,
rate 12 and capacity 4, and at most `2^10` roots.

* `collisions_at_two_pow_64`: the capacity collisions alone are at most `1/2^119`.
* `six_runs_at_two_pow_64`: for `N ≤ 2^64 + 2^32` queries and calls the bound is at most
  `1/2^52`. The term `6 · N/2^119` is at most `0.76/2^52`, and the capacity collisions
  `(N² + ρ · N)/(|F|^4 − 1)` are at most `1/2^119`.
-/

namespace ProtogaLattice.Tests.GameCompileNumbers

open ProtogaLattice.RoK

/-- **The capacity collisions at the direct close's numbers are at most `1/2^119`.** -/
theorem collisions_at_two_pow_64 (N ρ : ℕ) (hN : N ≤ 2 ^ 64 + 2 ^ 32) (hρ : ρ ≤ 2 ^ 10) :
    ((Duplex.spongeError ρ 0 ((2 ^ 64 - 59) ^ 12) ((2 ^ 64 - 59) ^ 4) N : ℚ) : ℝ) ≤
      1 / 2 ^ 119 := by
  have hNr : (N : ℝ) ≤ 2 ^ 64 + 2 ^ 32 := by exact_mod_cast hN
  have hN0 : (0 : ℝ) ≤ N := Nat.cast_nonneg N
  have square : (N : ℝ) ^ 2 ≤ 2 ^ 130 := by
    calc (N : ℝ) ^ 2 ≤ (2 ^ 64 + 2 ^ 32) ^ 2 := pow_le_pow_left₀ hN0 hNr 2
      _ ≤ 2 ^ 130 := by norm_num
  have same : ((Duplex.spongeError ρ 0 ((2 ^ 64 - 59) ^ 12) ((2 ^ 64 - 59) ^ 4) N : ℚ) : ℝ) =
      ((N : ℝ) ^ 2 + ρ * N) / ((((2 ^ 64 - 59) ^ 4 - 1 : ℕ) : ℕ) : ℝ) := by
    simp [Duplex.spongeError]
  have under : (2 : ℝ) ^ 250 ≤ ((((2 ^ 64 - 59) ^ 4 - 1 : ℕ) : ℕ) : ℝ) := by
    exact_mod_cast (by norm_num : 2 ^ 250 ≤ (2 ^ 64 - 59) ^ 4 - 1)
  have hρr : (ρ : ℝ) ≤ 2 ^ 10 := by exact_mod_cast hρ
  have top : (N : ℝ) ^ 2 + ρ * N ≤ 2 ^ 131 := by
    have cross : (ρ : ℝ) * N ≤ 2 ^ 10 * (2 ^ 64 + 2 ^ 32) :=
      mul_le_mul hρr hNr hN0 (by norm_num)
    calc (N : ℝ) ^ 2 + ρ * N ≤ 2 ^ 130 + 2 ^ 10 * (2 ^ 64 + 2 ^ 32) := add_le_add square cross
      _ ≤ 2 ^ 131 := by norm_num
  rw [same]
  calc ((N : ℝ) ^ 2 + ρ * N) / ((((2 ^ 64 - 59) ^ 4 - 1 : ℕ) : ℕ) : ℝ)
      ≤ 2 ^ 131 / 2 ^ 250 :=
        div_le_div₀ (by positivity) top (by positivity) under
    _ = 1 / 2 ^ 119 := by norm_num

/-- **The compiled bound at the direct close's numbers is at most `1/2^52`.** -/
theorem six_runs_at_two_pow_64 (N ρ : ℕ) (hN : N ≤ 2 ^ 64 + 2 ^ 32) (hρ : ρ ≤ 2 ^ 10) :
    ((6 * N : ℕ) : ℝ) * (1 / 2 ^ 119) /
          (1 - ((N : ℕ) : ℝ) ^ 2 / (((2 ^ 64 - 59) ^ 16 : ℕ) : ℝ)) +
        ((Duplex.spongeError ρ 0 ((2 ^ 64 - 59) ^ 12) ((2 ^ 64 - 59) ^ 4) N : ℚ) : ℝ) ≤
      1 / 2 ^ 52 := by
  have hNr : (N : ℝ) ≤ 2 ^ 64 + 2 ^ 32 := by exact_mod_cast hN
  have hN0 : (0 : ℝ) ≤ N := Nat.cast_nonneg N
  have big : (2 : ℝ) ^ 134 ≤ (((2 ^ 64 - 59) ^ 16 : ℕ) : ℝ) := by
    exact_mod_cast (by norm_num : 2 ^ 134 ≤ (2 ^ 64 - 59) ^ 16)
  have square : (N : ℝ) ^ 2 ≤ 2 ^ 130 := by
    calc (N : ℝ) ^ 2 ≤ (2 ^ 64 + 2 ^ 32) ^ 2 := pow_le_pow_left₀ hN0 hNr 2
      _ ≤ 2 ^ 130 := by norm_num
  have frac : (N : ℝ) ^ 2 / (((2 ^ 64 - 59) ^ 16 : ℕ) : ℝ) ≤ 1 / 16 := by
    rw [div_le_iff₀ (lt_of_lt_of_le (by positivity) big)]
    calc (N : ℝ) ^ 2 ≤ 2 ^ 130 := square
      _ = 1 / 16 * 2 ^ 134 := by norm_num
      _ ≤ _ := mul_le_mul_of_nonneg_left big (by norm_num)
  have first : ((6 * N : ℕ) : ℝ) * (1 / 2 ^ 119) /
      (1 - (N : ℝ) ^ 2 / (((2 ^ 64 - 59) ^ 16 : ℕ) : ℝ)) ≤
      6 * (2 ^ 64 + 2 ^ 32) * (1 / 2 ^ 119) / (15 / 16) := by
    have top : ((6 * N : ℕ) : ℝ) * (1 / 2 ^ 119) ≤ 6 * (2 ^ 64 + 2 ^ 32) * (1 / 2 ^ 119) := by
      have cast : ((6 * N : ℕ) : ℝ) = 6 * (N : ℝ) := by push_cast; ring
      rw [cast]
      exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hNr (by norm_num))
        (by positivity)
    exact div_le_div₀ (by positivity) top (by norm_num) (by linarith)
  have collisions := collisions_at_two_pow_64 N ρ hN hρ
  calc _ ≤ 6 * (2 ^ 64 + 2 ^ 32) * (1 / 2 ^ 119) / (15 / 16) + 1 / 2 ^ 119 :=
        add_le_add first collisions
    _ ≤ 1 / 2 ^ 52 := by norm_num

end ProtogaLattice.Tests.GameCompileNumbers

#audit_axioms ProtogaLattice.Tests.GameCompileNumbers.collisions_at_two_pow_64
#audit_axioms ProtogaLattice.Tests.GameCompileNumbers.six_runs_at_two_pow_64
