import tests.Meta.AxiomAudit
import ProtogaLattice.Foundations.Polynomials.Lemma4
import Mathlib.RingTheory.Ideal.Span

/-!
# Notation shared by the test files

The targets state the paper's claims with Mathlib notions only. These are the few abbreviations
they share: the variables `Y_j` of Section 5.2 with `Y_j = 1` for `j ≥ k`, the corrected
Definition 9 ideal, and the two lemmas that identify the library's `yVar` and `lagrange` with
them, so that proofs can move between the literal targets and the library.
-/

namespace ProtogaLattice.Tests.Notation
open MvPolynomial ProtogaLattice.Algebra

universe u

/-- `Y_j`, with `Y_j = 1` for `j ≥ k`. -/
noncomputable abbrev Yv (R : Type u) [CommRing R] (k j : ℕ) : MvPolynomial (Fin k) R :=
  if h : j < k then X ⟨j, h⟩ else 1

/-- The corrected Definition 9 ideal. -/
noncomputable abbrev Iv (R : Type u) [CommRing R] (k : ℕ) : Ideal (MvPolynomial (Fin k) R) :=
  Ideal.span {p | ∃ i j : Fin k, ((i : ℕ) = j ∨ (i : ℕ) + 1 = j) ∧ p = X i * (X j - 1)}

theorem yVar_eq_Yv {R : Type u} [CommRing R] {k : ℕ} (j : Fin (k + 1)) :
    yVar R k j = Yv R k j :=
  yVar_eq j

theorem lagrange_eq {R : Type u} [CommRing R] {k : ℕ} (j : Fin (k + 1)) :
    lagrange R k j = if (j : ℕ) = 0 then Yv R k 0 else Yv R k j - Yv R k (j - 1) := by
  induction j using Fin.cases with
  | zero => rw [lagrange_zero, yVar_eq_Yv]; simp
  | succ i => rw [lagrange_succ, ite_eq_right (by simp), yVar_eq_Yv, yVar_eq_Yv]; simp

end ProtogaLattice.Tests.Notation

#audit_axioms ProtogaLattice.Tests.Notation.lagrange_eq

#audit_axioms ProtogaLattice.Tests.Notation.yVar_eq_Yv
