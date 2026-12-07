import ProtogaLattice.Foundations.Norms.Norm
import PGLToMathlib.Algebra.MvPolynomial.SchwartzZippel
import tests.Meta.AxiomAudit

/-!
# Lemma 1: Schwartz–Zippel over a sampling set

Each `def … : Prop` states a form of Lemma 1 (line 203) with Mathlib notions only, and each
`theorem` proves it from `ProtogaLattice.Math.SchwartzZippel`. Paper line numbers refer to
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

Sampling set (Definition 2, line 195). `S` is a finite subset of a commutative ring `R`, and the
difference of two distinct elements of `S` is not a zero divisor:
`∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R`. A difference of distinct elements is
nonzero, and a nonzero `x` is a zero divisor exactly when `y * x = 0` for some `y ≠ 0`, so the
hypothesis says what Definition 2 says. A strong sampling set, whose differences are units, is one
(`IsUnit.mem_nonZeroDivisors`). `R` need not be a domain; `R_q` is not one. The hypothesis cannot
be dropped: `grid_needs_sampling_set` in `tests/Paper/Counterexamples.lean` gives a nonzero `2X` over
`ZMod 4` with two roots in `{0, 2}`, more than its degree `1`.

Zeros and probability. The points of `S^k` are `Fintype.piFinset fun _ => S`, and the zeros of `f`
are the points where `MvPolynomial.eval` gives `0`. For `r` uniform on `S^k`,
`Pr[f(r) = 0] = #zeros / |S|^k`, which is the left side of `Lemma1`.
-/

namespace ProtogaLattice.Tests.SchwartzZippel
open MvPolynomial ProtogaLattice.Math

universe u

/-- Lemma 1 for one variable: a nonzero polynomial of degree at most `d` has at most `d` roots in a
sampling set. -/
def SZRootCount : Prop :=
  ∀ (R : Type u) [CommRing R] [DecidableEq R] (S : Finset R),
    (∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R) →
    ∀ (d : ℕ) (p : Polynomial R), p ≠ 0 → p.natDegree ≤ d →
      (S.filter fun a => p.eval a = 0).card ≤ d

theorem szRootCount : SZRootCount.{u} := fun _ _ _ _ hS _ _ hp hd =>
  (Polynomial.card_roots_le_natDegree hS hp).trans hd

/-- Lemma 1 (line 203) in counting form: a nonzero `k`-variate `f` of degree at most `d` in each
variable has at most `d·k·|S|^(k−1)` zeros in `S^k`, for a sampling set `S`. -/
def Lemma1Count : Prop :=
  ∀ (R : Type u) [CommRing R] [DecidableEq R] (S : Finset R),
    (∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R) →
    ∀ (k d : ℕ) (f : MvPolynomial (Fin k) R), f ≠ 0 → (∀ i, f.degreeOf i ≤ d) →
      ((Fintype.piFinset fun _ : Fin k => S).filter fun r => eval r f = 0).card ≤
        d * k * S.card ^ (k - 1)

theorem lemma1Count : Lemma1Count.{u} := fun _ _ _ _ hS _ _ _ hf hd =>
  MvPolynomial.card_zeros_le_of_degreeOf_le hS hf hd

/-- Schwartz–Zippel over a sampling set, total-degree form: a nonzero `k`-variate `f` has at most
`totalDegree f · |S|^(k−1)` zeros in `S^k`. Sharper than `Lemma1Count`, since
`totalDegree f ≤ d·k`. -/
def SZTotalDegree : Prop :=
  ∀ (R : Type u) [CommRing R] [DecidableEq R] (S : Finset R),
    (∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R) →
    ∀ (k : ℕ) (f : MvPolynomial (Fin k) R), f ≠ 0 →
      ((Fintype.piFinset fun _ : Fin k => S).filter fun r => eval r f = 0).card ≤
        f.totalDegree * S.card ^ (k - 1)

theorem szTotalDegree : SZTotalDegree.{u} := fun _ _ _ _ hS _ _ hf =>
  MvPolynomial.card_zeros_le_totalDegree_mul hS hf

/-- Lemma 1 (line 203) as printed. Let `f` be a nonzero `k`-variate polynomial over a commutative
ring `R` with per-variable degree at most `d`, and `C ⊆ R` a finite sampling set. Then
`Pr_{r ← C^k}[f(r) = 0] ≤ d·k / |C|`, with the probability written as the fraction of `C^k` on
which `f` vanishes. -/
def Lemma1 : Prop :=
  ∀ (R : Type u) [CommRing R] [DecidableEq R] (C : Finset R),
    (∀ a ∈ C, ∀ b ∈ C, a ≠ b → a - b ∈ nonZeroDivisors R) →
    ∀ (k d : ℕ) (f : MvPolynomial (Fin k) R), f ≠ 0 → (∀ i, f.degreeOf i ≤ d) →
      (((Fintype.piFinset fun _ : Fin k => C).filter fun r => eval r f = 0).card : ℚ) /
          (C.card : ℚ) ^ k ≤ (d * k : ℚ) / C.card

theorem lemma1 : Lemma1.{u} := fun _ _ _ _ hC _ _ _ hf hd =>
  MvPolynomial.card_zeros_div_le hC hf hd

/-! ## Axiom audit: targets and every exported library theorem of `Math.SchwartzZippel` -/

#audit_axioms ProtogaLattice.Tests.SchwartzZippel.szRootCount
#audit_axioms ProtogaLattice.Tests.SchwartzZippel.lemma1Count
#audit_axioms ProtogaLattice.Tests.SchwartzZippel.szTotalDegree
#audit_axioms ProtogaLattice.Tests.SchwartzZippel.lemma1

#audit_axioms MvPolynomial.totalDegree_le_of_degreeOf_le
#audit_axioms Nat.le_mul_pow_pred_of_div_le
#audit_axioms Polynomial.card_roots_le_natDegree
#audit_axioms MvPolynomial.card_zeros_div_le_sup_sum
#audit_axioms MvPolynomial.card_zeros_div_le_totalDegree
#audit_axioms MvPolynomial.card_zeros_le_totalDegree_mul
#audit_axioms MvPolynomial.card_zeros_le_of_degreeOf_le
#audit_axioms MvPolynomial.card_zeros_div_le

end ProtogaLattice.Tests.SchwartzZippel