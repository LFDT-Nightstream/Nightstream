import ProtogaLattice.Spec.Accumulation.Hash.CCS
import ProtogaLattice.Proofs.Accumulation.Hash.EquationSystem
import ProtogaLattice.Proofs.IVC.Scheme.Knowledge

/-!
# A CCS holds exactly when its system of polynomial equations does

Paper: ePrint 2025/753, Remark 5.4 and Definition 5.2. Decision record:
`paper/decisions/DR-041-refresh-certificate.md`, section 1.

* `eval_colVar`, `eval_linPoly`, `eval_rowPoly`: the system's polynomials at a public input and a
  witness are the CCS's rows at `assign x w`.
* `toSystem_sat_iff`: `x` and `w` satisfy the system exactly when `assign x w` satisfies the CCS.
* `assign_zero`, `pubOf_assign`: `assign x w` holds `1` in column `0` and `x` on its public
  columns.
* `assign_pubOf`, `satC_iff_toSystem`: an assignment with `1` in column `0` is `assign` of its own
  public values and itself, so it satisfies the CCS exactly when its public values and itself
  satisfy the system.
* `pubZC_eq_assign`, `satC_pubZC_iff`: a lane witness's decoding with its public columns set to
  `x` (`pubZC`) is `assign x` of the decoding, so `opens`' fresh condition on the CCS is the
  system at the public input `x` and the decoding as witness.

`toZ : Fin q → ZMod q` is a bijection (`toZ_ofZ`, `ofZ_toZ`), so the statements cover every public
input and witness over `ZMod q`.
-/

namespace ProtogaLattice.Exec.FqCCS

open MvPolynomial ProtogaLattice.Protocols.HashAccumulation

variable {q : ℕ} [NeZero q] {n M s : ℕ} (C : FqCCS q n M s)

theorem eval_colVar (x : Fin (C.w + C.w) → Fin q) (w : Fin M → Fin q) (c : Fin M) :
    eval (Sum.elim (fun j => toZ (x j)) fun j => toZ (w j)) (C.colVar c) =
      toZ (C.assign x w c) := by
  unfold colVar assign
  by_cases h0 : c.val = 0
  · rw [ite_eq_left h0, ite_eq_left h0, map_one, toZ_one]
  · rw [ite_eq_right h0, ite_eq_right h0]
    by_cases hp : 0 < c.val ∧ c.val ≤ C.w + C.w
    · have hpub : C.isPub c = true := by rw [isPub, decide_eq_true_eq]; exact hp
      rw [dite_eq_left hp, ite_eq_left hpub, eval_X, pubAt, dite_eq_left hp]
      rfl
    · have hpub : ¬ C.isPub c = true := by rw [isPub, decide_eq_true_eq]; exact hp
      rw [dite_eq_right hp, ite_eq_right hpub, eval_X]
      rfl

theorem eval_linPoly (x : Fin (C.w + C.w) → Fin q) (w : Fin M → Fin q) (l : Fin s) (i : Fin n) :
    eval (Sum.elim (fun j => toZ (x j)) fun j => toZ (w j)) (C.linPoly l i) =
      toZ (C.mulVecC l (C.assign x w) i) := by
  unfold linPoly mulVecC
  induction (C.mats l).filter fun c => c.row = i with
  | nil => simp only [List.foldr_nil, map_zero, toZ_zero]
  | cons c L ih =>
    rw [List.foldr_cons, List.foldr_cons, map_add, map_mul, eval_C, eval_colVar, ih, toZ_add,
      toZ_mul]

theorem eval_rowPoly (x : Fin (C.w + C.w) → Fin q) (w : Fin M → Fin q) (i : Fin n) :
    eval (Sum.elim (fun j => toZ (x j)) fun j => toZ (w j)) (C.rowPoly i) =
      toZ (C.rowValC (C.assign x w) i) := by
  simp only [rowPoly, rowValC, map_list_sum, toZ_list_sum, List.map_map]
  congr 1
  refine List.map_congr_left fun T _ => ?_
  simp only [Function.comp_apply, map_mul, eval_C, map_list_prod, toZ_mul, toZ_list_prod,
    List.map_map]
  congr 2
  refine List.map_congr_left fun l _ => ?_
  exact C.eval_linPoly x w l i

/-- An assignment with `1` in column `0` is `assign` of its own public values and itself. -/
theorem assign_pubOf {z : Fin M → Fin q} (h0 : ∀ j : Fin M, j.val = 0 → z j = 1) :
    C.assign (C.pubOf z) z = z := by
  funext c
  unfold assign
  by_cases hc : c.val = 0
  · rw [ite_eq_left hc, h0 c hc]
  · rw [ite_eq_right hc]
    split_ifs with hp
    · exact C.pubAt_pubOf z hp
    · rfl

theorem assign_zero (x : Fin (C.w + C.w) → Fin q) (w : Fin M → Fin q) {j : Fin M}
    (hj : j.val = 0) : C.assign x w j = 1 :=
  ite_eq_left hj

/-- With a column for every state coordinate, `assign x w` holds `x` on its public columns. -/
theorem pubOf_assign (h : C.w + C.w < M) (x : Fin (C.w + C.w) → Fin q) (w : Fin M → Fin q) :
    C.pubOf (C.assign x w) = x := by
  funext i
  have hi : i.val + 1 < M := by omega
  have hc : 0 < (⟨i.val + 1, hi⟩ : Fin M).val ∧ (⟨i.val + 1, hi⟩ : Fin M).val ≤ C.w + C.w :=
    ⟨by simp, by simp only; omega⟩
  have hp : C.isPub ⟨i.val + 1, hi⟩ = true := by rw [isPub, decide_eq_true_eq]; exact hc
  rw [pubOf, dite_eq_left hi, assign, ite_eq_right (by simp), ite_eq_left hp, pubAt,
    dite_eq_left hc]
  exact congrArg x (Fin.ext (by simp))

variable [Fact q.Prime] {m : ℕ}

/-- A public input `x` and a witness `w` satisfy the CCS's system of equations exactly when the
column assignment `assign x w` satisfies the CCS. -/
theorem toSystem_sat_iff (C : FqCCS q (2 ^ m) M s) (x : Fin (C.w + C.w) → Fin q)
    (w : Fin M → Fin q) :
    C.toSystem.Sat (fun j => toZ (x j)) (fun j => toZ (w j)) ↔ C.satC (C.assign x w) = true := by
  have hrow : ∀ i : Fin m → Bool, C.toSystem.rowVal (fun j => toZ (x j)) (fun j => toZ (w j)) i =
      toZ (C.rowValC (C.assign x w) (binEquiv m i)) := fun i =>
    C.eval_rowPoly x w (binEquiv m i)
  simp only [EquationSystem.Sat, hrow, satC, List.all_eq_true, List.mem_finRange, true_implies,
    decide_eq_true_eq]
  constructor
  · intro h i
    have := h ((binEquiv m).symm i)
    rw [Equiv.apply_symm_apply, ← toZ_zero] at this
    exact toZ_injective this
  · intro h i
    rw [h, toZ_zero]

/-- An assignment with `1` in column `0` satisfies the CCS exactly when its public values and
itself, as public input and witness, satisfy the CCS's system of equations. -/
theorem satC_iff_toSystem (C : FqCCS q (2 ^ m) M s) {z : Fin M → Fin q}
    (h0 : ∀ j : Fin M, j.val = 0 → z j = 1) :
    C.satC z = true ↔ C.toSystem.Sat (fun j => toZ (C.pubOf z j)) (fun j => toZ (z j)) := by
  rw [toSystem_sat_iff, C.assign_pubOf h0]

end ProtogaLattice.Exec.FqCCS

namespace ProtogaLattice.Exec

open ProtogaLattice.Protocols.HashAccumulation

variable {q N ℓ₀ ℓ₁ ℓz s : ℕ} [NeZero q] [Fact q.Prime]

/-- A lane witness's decoding with its public columns set to `x` is `assign x` of the decoding. -/
theorem pubZC_eq_assign (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (x : Fin (cs.w + cs.w) → Fin q) (w : Fin (2 ^ ℓ₁) → RqC q N) :
    pubZC L cs x w = cs.assign x (L.decodeLaneC w) := by
  funext c
  unfold FqCCS.assign
  by_cases hc : c.val = 0
  · rw [ite_eq_left hc]
    have hp : cs.isPub c = false := by
      simp only [FqCCS.isPub, decide_eq_false_iff_not, not_and, not_le]
      omega
    have hz : (binEquiv ℓz).symm c = fun _ => false :=
      (binEquiv_eq_zero_iff ℓz _).mp (by rw [Equiv.apply_symm_apply]; exact hc)
    simp only [pubZC, hp, Bool.false_eq_true, ↓reduceIte, LaneLayoutC.decodeLaneC,
      LaneLayoutC.decodeAt, hz]
  · rw [ite_eq_right hc]
    rfl

/-- A lane witness's decoding with its public columns set to `x` satisfies the CCS exactly when
`x` and the decoding, as public input and witness, satisfy the CCS's system of equations. -/
theorem satC_pubZC_iff (L : LaneLayoutC ℓz (2 ^ ℓ₁) N)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (x : Fin (cs.w + cs.w) → Fin q)
    (w : Fin (2 ^ ℓ₁) → RqC q N) :
    cs.satC (pubZC L cs x w) = true ↔
      cs.toSystem.Sat (fun j => toZ (x j)) (fun j => toZ (L.decodeLaneC w j)) := by
  rw [pubZC_eq_assign, FqCCS.toSystem_sat_iff]

end ProtogaLattice.Exec
