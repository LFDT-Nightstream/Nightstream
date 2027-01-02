import ProtogaLattice.Spec.Accumulation.Hash.ClaimGap
import ProtogaLattice.Proofs.Accumulation.Hash.Sound.ZeroCheck

/-!
# The zero-check of the first sum-check

Paper: ePrint 2025/753, Lemma 6.6, the bound `ε_zc ≤ (log ℓ + 1) / |F|` for one candidate. If a
claim of the family is false of its word and message, the first sum-check's claimed sum
`σ⁽¹⁾ = ∑_i eq(τ, i) (µ_i + ω η_i)` is its true sum on a share at most `(λ + 1) / |K|` of the
`(τ, ω)`.

The true sum less the claimed one is `A + ω B`, with `(A, B) = ∑_i eq(τ, i) g_i` the fold by `τ`
of the family of pairs `g = claimGap S cs Ws` (`sum_firstSummand_sub_firstTarget`,
`first_zerocheck_iff`). So the round is a zero-check of a family in `K × K` and then one line.

* `claimGap_ne_zero`: a false claim of a codeword with its message makes the family non-zero.
* One draw at a time. The coordinates of `τ`: `card_foldHead_eq_zero_le` or
  `card_prefixFold_eq_zero_le` (`Sound.ZeroCheck`) at the family `claimGap S cs Ws`. Then `ω`:
  `density_first_omega_le`, with density at most `1 / |K|` when the fold by `τ` is not zero.
* `first_zerocheck_density_of_gap`, `first_zerocheck_density`: all `λ + 1` at once.

## The hypothesis that each word encodes its message

`Claim.Holds` speaks of the word alone, and the summand reads the word and the message apart. A
word that is no codeword has no claim that holds, and its summand can still have the claimed
value. So `first_zerocheck_density` asks that each word encodes its message (`hW`), as each
candidate of Lemma 6.6's proof does. `first_zerocheck_density_of_gap` needs no code.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset ProtogaLattice.RoK ProtogaLattice.Compression.Lib

section Algebra

variable {F K : Type*} [Field F] [Field K] [Algebra F K] {m κ k ν lam : ℕ}
  (S : EquationSystem F m κ k) (cs : (Fin lam → Bool) → Claim K m κ ν)
  (Ws : (Fin lam → Bool) → AccWitness K k ν)

/-- The first summand at a point of the cube, for any family: `eq(τ, i)` times
`û_i(α_i) + ω P̂(β_i, w_i)`. -/
theorem firstSummand_cube_eq (τ : Fin lam → K) (ω : K) (i : Fin lam → Bool) :
    firstSummand S τ ω cs Ws (cube i) =
      eqVal τ (cube i) *
        (mleVal (Ws i).word (cs i).α + ω * S.bundle (cs i).τ (cs i).x (Ws i).msg) := by
  simp only [firstSummand, gVal, mlFold_cube]

/-- The true sum of the first sum-check less its claimed sum is `A + ω B`, with `(A, B)` the fold
by `τ` of the claims' differences. -/
theorem sum_firstSummand_sub_firstTarget (τ : Fin lam → K) (ω : K) :
    ∑ i, firstSummand S τ ω cs Ws (cube i) - firstTarget τ ω cs =
      (mlFold τ (claimGap S cs Ws)).1 + ω * (mlFold τ (claimGap S cs Ws)).2 := by
  simp only [firstSummand_cube_eq, firstTarget, mlFold, claimGap, Prod.fst_sum, Prod.snd_sum,
    Prod.smul_fst, Prod.smul_snd, smul_eq_mul, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [eqVal_comm τ (cube i)]
  ring

/-- The first sum-check's claim is true at `(τ, ω)` exactly when `A + ω B = 0`. -/
theorem first_zerocheck_iff (τ : Fin lam → K) (ω : K) :
    ∑ i, firstSummand S τ ω cs Ws (cube i) = firstTarget τ ω cs ↔
      (mlFold τ (claimGap S cs Ws)).1 + ω * (mlFold τ (claimGap S cs Ws)).2 = 0 := by
  rw [← sum_firstSummand_sub_firstTarget, sub_eq_zero]

theorem claimGap_eq_zero_iff (i : Fin lam → Bool) :
    claimGap S cs Ws i = 0 ↔
      mleVal (Ws i).word (cs i).α = (cs i).μ ∧
        S.bundle (cs i).τ (cs i).x (Ws i).msg = (cs i).η := by
  rw [claimGap, Prod.mk_eq_zero, sub_eq_zero, sub_eq_zero]

variable {cs Ws}

/-- A family of codewords with their messages in which some claim does not hold has a non-zero
family of differences. -/
theorem claimGap_ne_zero (C : LinearCode K k ν) (hW : ∀ i, C.encode (Ws i).msg = (Ws i).word)
    (hfalse : ∃ i, ¬ (cs i).Holds C S (Ws i).word) : claimGap S cs Ws ≠ 0 := by
  obtain ⟨i, hi⟩ := hfalse
  refine fun h => hi ?_
  have hz := (claimGap_eq_zero_iff S cs Ws i).mp (congrFun h i)
  rw [← hW i, Claim.holds_encode_iff, hW i]
  exact hz

end Algebra

variable {F : Type*} {K : Type} [Field F] [Field K] [Algebra F K] [Fintype K] [DecidableEq K]
  {m κ k ν lam : ℕ} (S : EquationSystem F m κ k) {cs : (Fin lam → Bool) → Claim K m κ ν}
  {Ws : (Fin lam → Bool) → AccWitness K k ν}

/-- **The draw of `ω`.** If the fold by `τ` of the claims' differences is not zero, the first
sum-check's claim is true at no more than one `ω`. -/
theorem card_first_omega_le {τ : Fin lam → K} (hτ : mlFold τ (claimGap S cs Ws) ≠ 0) :
    #(univ.filter fun ω : K =>
      ∑ i, firstSummand S τ ω cs Ws (cube i) = firstTarget τ ω cs) ≤ 1 := by
  have hpair : (mlFold τ (claimGap S cs Ws)).1 ≠ 0 ∨ (mlFold τ (claimGap S cs Ws)).2 ≠ 0 := by
    by_contra hboth
    push Not at hboth
    exact hτ (Prod.ext hboth.1 hboth.2)
  refine (card_le_card fun ω hω => ?_).trans (card_line_eq_zero_le (K := K) hpair)
  rw [mem_filter] at hω ⊢
  exact ⟨mem_univ ω, (first_zerocheck_iff S cs Ws τ ω).mp hω.2⟩

/-- The bad set of the draw of `ω`, given `τ`, has density at most `1 / |K|`. -/
theorem density_first_omega_le {τ : Fin lam → K} (hτ : mlFold τ (claimGap S cs Ws) ≠ 0) :
    density (univ.filter fun ω : K =>
      ∑ i, firstSummand S τ ω cs Ws (cube i) = firstTarget τ ω cs) ≤ 1 / Fintype.card K :=
  div_le_div_of_nonneg_right (by exact_mod_cast card_first_omega_le S hτ) (by positivity)

/-- The zero-check of the first sum-check for a non-zero family of differences: the claimed sum
is the true one on a share at most `(λ + 1) / |K|` of the `(τ, ω)`. -/
theorem first_zerocheck_density_of_gap (hgap : claimGap S cs Ws ≠ 0) :
    density (univ.filter fun p : (Fin lam → K) × K =>
      ∑ i, firstSummand S p.1 p.2 cs Ws (cube i) = firstTarget p.1 p.2 cs) ≤
        ((lam + 1 : ℕ) : ℝ) / Fintype.card K := by
  have hstep : (1 : ℝ) / Fintype.card K + (lam : ℝ) / Fintype.card K =
      ((lam + 1 : ℕ) : ℝ) / Fintype.card K := by
    push_cast
    ring
  refine (density_prod_le' _ (univ.filter fun τ : Fin lam → K => mlFold τ (claimGap S cs Ws) = 0)
    ((1 : ℝ) / Fintype.card K) (by positivity) fun τ hτ => ?_).trans ?_
  · have hne : mlFold τ (claimGap S cs Ws) ≠ 0 := fun h => hτ (mem_filter.mpr ⟨mem_univ τ, h⟩)
    refine le_trans (density_mono fun ω hω => ?_) (density_first_omega_le S hne)
    simpa using hω
  · have hall := density_mlFold_eq_zero_le (K := K) lam hgap
    rw [← hstep]
    linarith

/-- **The zero-check of the first sum-check** (ePrint 2025/753, Lemma 6.6, for one candidate
family of codewords). If some claim does not hold, the claimed sum `σ⁽¹⁾` is the true sum on a
share at most `(λ + 1) / |K|` of the `(τ, ω)`. -/
theorem first_zerocheck_density (C : LinearCode K k ν)
    (hW : ∀ i, C.encode (Ws i).msg = (Ws i).word)
    (hfalse : ∃ i, ¬ (cs i).Holds C S (Ws i).word) :
    density (univ.filter fun p : (Fin lam → K) × K =>
      ∑ i, firstSummand S p.1 p.2 cs Ws (cube i) = firstTarget p.1 p.2 cs) ≤
        ((lam + 1 : ℕ) : ℝ) / Fintype.card K :=
  first_zerocheck_density_of_gap S (claimGap_ne_zero S C hW hfalse)

end ProtogaLattice.Protocols.HashAccumulation
