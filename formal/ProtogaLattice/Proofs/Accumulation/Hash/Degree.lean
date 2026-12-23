import ProtogaLattice.Spec.Accumulation.Hash.CCS
import Mathlib.Algebra.MvPolynomial.Degrees

/-!
# The degree of a CCS's system of polynomial equations

Paper: ePrint 2025/753, Remark 5.4: a CCS whose multisets have at most `d` matrices "is a
degree-`d` PESAT". Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 2.

* `totalDegree_colVar_le`, `totalDegree_linPoly_le`: what a row reads at a column, and a row of a
  matrix as a linear form, have total degree at most `1`.
* `totalDegree_rowPoly_le`: `p̂_i` has total degree at most the CCS's degree, the largest number
  of matrices in a term.
* `toSystem_degree_le`: the system `FqCCS.toSystem` has degree (`EquationSystem.degree`,
  Definition 5.1's `d`) at most the CCS's degree.

The bound is not an equality in general: a term's product can cancel, or a matrix can have an
empty row.
-/

namespace ProtogaLattice.Exec.FqCCS

open MvPolynomial ProtogaLattice.Protocols.HashAccumulation

variable {q : ℕ} {n M s : ℕ} (C : FqCCS q n M s)

theorem totalDegree_colVar_le (c : Fin M) : (C.colVar c).totalDegree ≤ 1 := by
  have hX : ∀ v : Fin (C.w + C.w) ⊕ Fin M,
      (X v : MvPolynomial (Fin (C.w + C.w) ⊕ Fin M) (ZMod q)).totalDegree ≤ 1 := fun v =>
    (totalDegree_monomial_le (Finsupp.single v 1) (1 : ZMod q)).trans
      (by simp)
  unfold colVar
  split_ifs
  · rw [totalDegree_one]
    exact Nat.zero_le 1
  · exact hX _
  · exact hX _

theorem totalDegree_linPoly_le (l : Fin s) (i : Fin n) : (C.linPoly l i).totalDegree ≤ 1 := by
  unfold linPoly
  induction (C.mats l).filter fun c => c.row = i with
  | nil => simp only [List.foldr_nil, totalDegree_zero, Nat.zero_le]
  | cons c L ih =>
    rw [List.foldr_cons]
    refine (totalDegree_add _ _).trans (max_le ((totalDegree_mul _ _).trans ?_) ih)
    rw [totalDegree_C, zero_add]
    exact C.totalDegree_colVar_le c.col

theorem totalDegree_prod_linPoly_le (i : Fin n) (L : List (Fin s)) :
    (L.map fun l => C.linPoly l i).prod.totalDegree ≤ L.length := by
  induction L with
  | nil => simp only [List.map_nil, List.prod_nil, totalDegree_one, List.length_nil, le_refl]
  | cons l L ih =>
    rw [List.map_cons, List.prod_cons, List.length_cons]
    have hl := C.totalDegree_linPoly_le l i
    exact (totalDegree_mul _ _).trans (by omega)

/-- Remark 5.4's `p̂_i` has total degree at most the CCS's degree. -/
theorem totalDegree_rowPoly_le (i : Fin n) : (C.rowPoly i).totalDegree ≤ C.degree := by
  unfold rowPoly degree
  induction C.terms with
  | nil => simp only [List.map_nil, List.sum_nil, totalDegree_zero, List.foldr_nil, le_refl]
  | cons T L ih =>
    rw [List.map_cons, List.sum_cons, List.map_cons, List.foldr_cons]
    refine (totalDegree_add _ _).trans (max_le_max ((totalDegree_mul _ _).trans ?_) ih)
    rw [totalDegree_C, zero_add]
    exact C.totalDegree_prod_linPoly_le i T.2

/-- **A CCS of degree `d` is a system of polynomial equations of degree at most `d`**
(ePrint 2025/753, Remark 5.4). -/
theorem toSystem_degree_le [NeZero q] [Fact q.Prime] {m : ℕ} (C : FqCCS q (2 ^ m) M s) : C.toSystem.degree ≤ C.degree :=
  Finset.sup_le fun i _ => C.totalDegree_rowPoly_le (binEquiv m i)

end ProtogaLattice.Exec.FqCCS
