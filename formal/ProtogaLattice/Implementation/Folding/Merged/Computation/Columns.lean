import ProtogaLattice.Implementation.Folding.Merged.Computation.Prover

/-!
# DR-015's claims at a point, summed by column

Decision record: `paper/decisions/DR-029-starstream-prover.md`, "What a fold costs, and why". The
claim of matrix `l` at the point `r`, `X_{2(l+1)+a} = ∑_j coord_a(eq(r, j)) (M^priv_l w′)_j`, adds
a cell `(j, b, v)` at a time. Grouped by column, it is `∑_b μ_{l,a}(b) · w′_b`, with the public
weight `μ_{l,a}(b) = ∑ coord_a(eq(r, j)) · v` over the cells `(j, b, v)` of matrix `l` in column
`b` (`colWeightC`). So each column's value is scaled once per matrix and coordinate, not once
per cell.

* `toZ_foldr_col`: a column's weight over `ℤ_q` is `∑_j coord_a(eq(r, j))` times the cells'
  values at row `j` of that column.
* `claimsOfVec_mulVecRing`: for any CCS of `2^{ℓn}` rows and `2^{ℓz}` columns and any column
  values `w′`, the claim of matrix `l` at `r` is `∑_b μ_{l,a}(b) · w′_b`; DR-030's lane cube
  (`Implementation.Folding.Lane.Computation.Claims`) reads it with `w′` the columns' ring values.
* `claimsOfVec_claimLC_succ`: the claim of matrix `l` is `∑_b μ_{l,a}(b) · w′_b`, with
  `w′_0 = u` and `w′_b = w_b`.
-/

namespace ProtogaLattice.Exec

open Finset ProtogaLattice.Math ProtogaLattice.RoK ProtogaLattice.Protocols

variable {q r μ : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] {ℓ₁ ℓn ℓz s : ℕ}

/-- Column `b`'s weight in the claim `(l + 1, a)` at `rc`: `∑ coord_a(eq(rc, j)) · v` over the
cells `(j, b, v)` of matrix `l` of the private CCS in column `b`, in the list's order. -/
def colWeightC (cs : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (rc : Fin ℓn → Fq2 q r) (l : Fin s)
    (a : Fin 2) (b : Fin (2 ^ ℓz)) : Fin q :=
  (((privCCS cs).mats l).filter fun c => c.col = b).foldr
    (fun c acc => (eqVal (cube ((binEquiv ℓn).symm c.row)) rc).coord a * c.val + acc) 0

/-- A column's weight over `ℤ_q`: `∑_j coord_a(eq(rc, j))` times the sum of the cells' values at
row `j` of column `b`. -/
theorem toZ_foldr_col (L : List (FqCell q (2 ^ ℓn) (2 ^ ℓz))) (rc : Fin ℓn → Fq2 q r)
    (a : Fin 2) (b : Fin ℓz → Bool) :
    toZ ((L.filter fun c => c.col = binEquiv ℓz b).foldr
        (fun c acc => (eqVal (cube ((binEquiv ℓn).symm c.row)) rc).coord a * c.val + acc) 0) =
      ∑ j, Fq2.basis.repr (eqVal (cube j) rc) a *
        ((L.filter fun c => c.row = binEquiv ℓn j ∧ c.col = binEquiv ℓz b).map
          fun c => toZ c.val).sum := by
  induction L with
  | nil => simp [toZ_zero]
  | cons c L ih =>
    by_cases hc : c.col = binEquiv ℓz b
    · have hj : ∀ j, (decide (c.row = binEquiv ℓn j ∧ c.col = binEquiv ℓz b) = true) ↔
          j = (binEquiv ℓn).symm c.row := fun j => by
        rw [decide_eq_true_iff, Equiv.eq_symm_apply]
        exact ⟨fun h => h.1.symm, fun h => ⟨h.symm, hc⟩⟩
      have hsplit : ∀ j, ((List.filter (fun c' => decide (c'.row = binEquiv ℓn j ∧
          c'.col = binEquiv ℓz b)) (c :: L)).map fun c => toZ c.val).sum =
          (if j = (binEquiv ℓn).symm c.row then toZ c.val else 0) +
            ((L.filter fun c' => c'.row = binEquiv ℓn j ∧ c'.col = binEquiv ℓz b).map
              fun c => toZ c.val).sum := fun j => by
        rw [List.filter_cons]
        by_cases h : j = (binEquiv ℓn).symm c.row
        · rw [ite_eq_left ((hj j).mpr h), List.map_cons, List.sum_cons, ite_eq_left h]
        · rw [ite_eq_right (fun h' => h ((hj j).mp h')), ite_eq_right h, zero_add]
      rw [List.filter_cons_of_pos (by simpa using hc), List.foldr_cons, toZ_add, toZ_mul, ih]
      simp only [hsplit, mul_add, sum_add_distrib, mul_ite, mul_zero, sum_ite_eq', mem_univ,
        ite_true, Fq2.basis_repr]
    · rw [List.filter_cons_of_neg (by simpa using hc), ih]
      refine sum_congr rfl fun j _ => ?_
      rw [List.filter_cons_of_neg (by simp [hc])]

/-- The claim of matrix `l` of the private CCS at `rc`, `∑_j coord_a(eq(rc, j)) (M_l w′)_j`, summed by
column: `∑_b μ_{l,a}(b) · w′_b`, for a CCS of `2^{ℓn}` rows and `2^{ℓz}` columns and any column
values `w′`. -/
theorem claimsOfVec_mulVecRing [NeZero μ] (cs : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s)
    (w' : Fin (2 ^ ℓz) → RqC q μ) (rc : Fin ℓn → Fq2 q r) (l : Fin s) (a : Fin 2) :
    claimsOfVec (Vector.ofFn (mulVecRing (privCCS cs) l w')) rc a =
      sumCube ℓz fun b => RqC.scale (colWeightC cs rc l a (binEquiv ℓz b)) (w' (binEquiv ℓz b)) := by
  apply RqC.toRq_injective
  rw [toRq_claimsOfVec, map_sumCube RqC.toRq RqC.toRq_add]
  show ∑ j, _ * RqC.toRq (mulVecRing (privCCS cs) l w' (binEquiv ℓn j)) = _
  simp only [mulVecRing, toRq_foldr_cells, RqC.toRq_scale, colWeightC, toZ_foldr_col, map_sum,
    _root_.map_mul, mul_sum, sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/-- The claim of matrix `l` at `rc`, summed by column: `∑_b μ_{l,a}(b) · w′_b` with `w′_0 = u`
and `w′_b = w_b`, the cells of each column weighted by `coord_a(eq(rc, j))` at their row `j`. -/
theorem claimsOfVec_claimLC_succ [NeZero μ] (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s) (u : RqC q μ)
    (w : Fin (2 ^ ℓ₁) → RqC q μ) (rc : Fin ℓ₁ → Fq2 q r) (l : Fin s) (a : Fin 2) :
    claimsOfVec (Vector.ofFn (claimLC cs u w l.succ)) rc a =
      sumCube ℓ₁ fun b =>
        RqC.scale (colWeightC cs rc l a (binEquiv ℓ₁ b)) (ringValUC u w (binEquiv ℓ₁ b)) :=
  claimsOfVec_mulVecRing cs (ringValUC u w) rc l a

end ProtogaLattice.Exec

