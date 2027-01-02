import ProtogaLattice.Proofs.Compression.Opening.StageOne
import ProtogaLattice.Foundations.Field.Fq2.Field
import Mathlib.Algebra.Polynomial.Roots

/-!
# The bad challenges of a Stage 1 round

Decision record: `paper/decisions/DR-053-opening-argument-objects.md`, section 12.

The claim after a round of `OpeningStageOne.advance` is a polynomial in the round's
challenge: a constant and the round's coefficients above it. Two different round messages
of the same degree agree at no more challenges than the degree, the count of the roots of
their difference.

* `abovePolynomial`, `agree_card_le`: the count over any field.
* `eval_abovePolynomial`, `advance_agree_card_le`: **the bad challenges of a round of the
  pinned verifier's Stage 1 are at most the round's degree**, over the opening field.
-/

namespace ProtogaLattice.Exec.IVC.Lane.OpeningStageOne

open ProtogaLattice.Exec CompressedArgument CompressedPrefix Polynomial

section Polynomials

variable {K : Type} [Field K]

/-- The polynomial with the coefficients `coefficients` above a zero constant. -/
noncomputable def abovePolynomial (coefficients : List K) : K[X] :=
  coefficients.foldr (fun c rest => X * (C c + rest)) 0

theorem abovePolynomial_coeff_zero (cs : List K) : (abovePolynomial cs).coeff 0 = 0 := by
  cases cs with
  | nil => simp [abovePolynomial]
  | cons c rest => simp [abovePolynomial]

theorem abovePolynomial_coeff_succ :
    ∀ (cs : List K) (i : ℕ), (abovePolynomial cs).coeff (i + 1) = cs.getD i 0
  | [], i => by simp [abovePolynomial]
  | c :: rest, 0 => by
    have := abovePolynomial_coeff_zero rest
    simp only [abovePolynomial, List.foldr_cons] at this ⊢
    simp [this]
  | c :: rest, i + 1 => by
    have := abovePolynomial_coeff_succ rest i
    simp only [abovePolynomial, List.foldr_cons] at this ⊢
    simp [this]

/-- **Two different round messages agree at no more challenges than the round's degree.** -/
theorem agree_card_le [DecidableEq K] (a b : K) (cs ds : List K) (same : cs.length = ds.length)
    (differ : a ≠ b ∨ cs ≠ ds) (points : Finset K)
    (agree : ∀ r ∈ points, a + (abovePolynomial cs).eval r = b + (abovePolynomial ds).eval r) :
    points.card ≤ cs.length := by
  set p : K[X] := C a + abovePolynomial cs - (C b + abovePolynomial ds) with hp
  have coeffZero : p.coeff 0 = a - b := by
    simp [hp, abovePolynomial_coeff_zero]
  have coeffSucc : ∀ i, p.coeff (i + 1) = cs.getD i 0 - ds.getD i 0 := fun i => by
    simp [hp, abovePolynomial_coeff_succ]
  have nonzero : p ≠ 0 := by
    intro zero
    rcases differ with ne | ne
    · exact ne (sub_eq_zero.mp (by rw [← coeffZero, zero, coeff_zero]))
    · refine ne (List.ext_getElem same fun i hc hd => ?_)
      have := coeffSucc i
      rw [zero, coeff_zero, List.getD_eq_getElem _ _ hc, List.getD_eq_getElem _ _ hd] at this
      exact sub_eq_zero.mp this.symm
  have degree : p.natDegree ≤ cs.length := by
    refine natDegree_le_iff_coeff_eq_zero.mpr fun N large => ?_
    obtain ⟨i, rfl⟩ : ∃ i, N = i + 1 := ⟨N - 1, by omega⟩
    rw [coeffSucc, List.getD_eq_default _ _ (by omega), List.getD_eq_default _ _ (by omega), sub_zero]
  have roots : points ⊆ p.roots.toFinset := fun r mem => by
    rw [Multiset.mem_toFinset, mem_roots nonzero, IsRoot.def]
    simp [hp, agree r mem]
  calc points.card ≤ p.roots.toFinset.card := Finset.card_le_card roots
    _ ≤ p.roots.card := Multiset.toFinset_card_le _
    _ ≤ p.natDegree := card_roots' p
    _ ≤ cs.length := degree

end Polynomials

local instance : Fact (NonSquare Params.v1Modulus 2) := ⟨nonSquare_v1⟩

theorem eval_abovePolynomial (cs : List E) (r : E) :
    (abovePolynomial cs).eval r = valueAbove cs r := by
  induction cs with
  | nil => simp [abovePolynomial, valueAbove]
  | cons c rest ih =>
    simp only [abovePolynomial, valueAbove, List.foldr_cons] at ih ⊢
    simp [ih]

/-- **The bad challenges of a Stage 1 round**: two different round messages, each a claim
and coefficients, of the same degree give the same next claim at no more challenges than
the degree. -/
theorem advance_agree_card_le (claim claim' tau tau' : E) (cs ds : List E)
    (same : cs.length = ds.length)
    (differ : claim - tau * cs.sum ≠ claim' - tau' * ds.sum ∨ cs ≠ ds) (points : Finset E)
    (agree : ∀ r ∈ points, advance claim tau cs r = advance claim' tau' ds r) :
    points.card ≤ cs.length :=
  agree_card_le _ _ cs ds same differ points fun r mem => by
    rw [eval_abovePolynomial, eval_abovePolynomial]
    exact agree r mem

end ProtogaLattice.Exec.IVC.Lane.OpeningStageOne
