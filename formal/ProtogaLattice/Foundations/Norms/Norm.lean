import Mathlib.Algebra.Group.Action.Pi
import Mathlib.Algebra.Order.Ring.Nat
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

/-!
# The norm model of Sections 2.1, 2.4 and 2.7

Paper: Section 2.1 (`‖·‖ = ‖·‖_∞`), Section 2.3 (the ring `R_q`), Section 2.4 (sampling sets and
the expansion factor, equation (1)) and Section 2.7 (the bound `T`), lines 159–238 of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

`NormModel R` bundles the paper's norm `‖·‖` on ring elements (the ℓ∞ norm of the centred
coefficient vector) and the operator norm `‖·‖_op` of equation (1), with the laws the protocol
proofs use. A vector's norm is the largest norm of its coordinates (`NormModel.vecNorm`).
`ChallengeSet N` is a strong sampling set (Definition 2) whose elements have operator norm at most
`T`. The laws are structure fields, so they are hypotheses of every theorem that uses them. A
concrete `R_q` proves them once.
-/

namespace ProtogaLattice.Math

/-- The paper's norm `‖·‖` (Section 2.1) and operator norm `‖·‖_op` (equation (1)) on a ring, with
the laws of Sections 2.3, 2.4 and 2.7. -/
structure NormModel (R : Type*) [Ring R] where
  norm : R → ℕ
  opNorm : R → ℕ
  norm_zero : norm 0 = 0
  norm_neg (x : R) : norm (-x) = norm x
  norm_add_le (x y : R) : norm (x + y) ≤ norm x + norm y
  norm_mul_le (c x : R) : norm (c * x) ≤ opNorm c * norm x
  opNorm_one_le : opNorm 1 ≤ 1
  opNorm_add_le (a b : R) : opNorm (a + b) ≤ opNorm a + opNorm b
  opNorm_neg (a : R) : opNorm (-a) = opNorm a
  opNorm_mul_le (a b : R) : opNorm (a * b) ≤ opNorm a * opNorm b

/-- A strong sampling set (Definition 2) with expansion factor at most `T` (Sections 2.4 and 2.7):
the difference of two distinct challenges is a unit, and every challenge has operator norm at
most `T`. -/
structure ChallengeSet {R : Type*} [Ring R] (N : NormModel R) where
  C : Finset R
  T : ℕ
  opNorm_le : ∀ c ∈ C, N.opNorm c ≤ T
  isUnit_sub : ∀ c ∈ C, ∀ c' ∈ C, c ≠ c' → IsUnit (c - c')

namespace NormModel

variable {R : Type*} [Ring R] (N : NormModel R) {ι : Type*} [Fintype ι]

/-- `‖v‖ = max_i ‖v_i‖`, the ℓ∞ norm of a vector (Section 2.1). -/
def vecNorm (v : ι → R) : ℕ :=
  Finset.univ.sup fun i => N.norm (v i)

theorem vecNorm_le_iff {v : ι → R} {B : ℕ} : N.vecNorm v ≤ B ↔ ∀ i, N.norm (v i) ≤ B := by
  simp [vecNorm, Finset.sup_le_iff]

theorem norm_le_vecNorm (v : ι → R) (i : ι) : N.norm (v i) ≤ N.vecNorm v :=
  Finset.le_sup (f := fun i => N.norm (v i)) (Finset.mem_univ i)

theorem norm_sub_le (x y : R) : N.norm (x - y) ≤ N.norm x + N.norm y := by
  rw [sub_eq_add_neg, ← N.norm_neg y]
  exact N.norm_add_le x (-y)

theorem opNorm_sub_le (a b : R) : N.opNorm (a - b) ≤ N.opNorm a + N.opNorm b := by
  rw [sub_eq_add_neg, ← N.opNorm_neg b]
  exact N.opNorm_add_le a (-b)

theorem vecNorm_sub_le (u v : ι → R) : N.vecNorm (u - v) ≤ N.vecNorm u + N.vecNorm v :=
  N.vecNorm_le_iff.mpr fun i =>
    (N.norm_sub_le (u i) (v i)).trans (add_le_add (N.norm_le_vecNorm u i) (N.norm_le_vecNorm v i))

theorem vecNorm_smul_le (c : R) (v : ι → R) : N.vecNorm (c • v) ≤ N.opNorm c * N.vecNorm v :=
  N.vecNorm_le_iff.mpr fun i =>
    (N.norm_mul_le c (v i)).trans (Nat.mul_le_mul_left _ (N.norm_le_vecNorm v i))

theorem norm_sum_le {α : Type*} (s : Finset α) (x : α → R) :
    N.norm (∑ a ∈ s, x a) ≤ ∑ a ∈ s, N.norm (x a) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [N.norm_zero]
  | insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.sum_insert ha]
    exact (N.norm_add_le _ _).trans (Nat.add_le_add_left ih _)

end NormModel

/-- A difference of two challenges has operator norm at most `2T` (Section 2.7's `Δ ∈ C − C`). -/
theorem ChallengeSet.opNorm_sub_le {R : Type*} [Ring R] {N : NormModel R} (Ch : ChallengeSet N)
    {c c' : R} (hc : c ∈ Ch.C) (hc' : c' ∈ Ch.C) : N.opNorm (c - c') ≤ 2 * Ch.T :=
  (N.opNorm_sub_le c c').trans (by have := Ch.opNorm_le c hc; have := Ch.opNorm_le c' hc'; omega)

end ProtogaLattice.Math
