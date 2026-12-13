import W24CreateFreshValue
import W24CompactRows

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

open Exec Math Compression.Lib
open Exec.Memory (F fieldModulus)
open Exec.IVC.DirectFresh Exec.IVC.DirectFresh.ThreeRunCreate
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 fieldModulus 2

/-- Column zero contributes directly. Columns one through eight multiply the first
eight state words, with missing entries read as zero. -/
def publicContribution (cols : Fin 9 → E) (state : List F) : E :=
  cols 0 + (List.ofFn fun i : Fin 8 => cols i.succ * Fq2.ofBase (state.getD i.val 0)).sum

private theorem contribution_add (a b : Fin 9 → E) (s : List F) :
    publicContribution (fun j => a j + b j) s =
      publicContribution a s + publicContribution b s := by
  simp only [publicContribution, List.sum_ofFn, add_mul, Finset.sum_add_distrib]
  exact add_add_add_comm ..

private def publicWord (s : List F) (k : ℕ) : E :=
  if k = 0 then 1 else if k ≤ 8 then Fq2.ofBase (s.getD (k - 1) 0) else 0

private theorem contribution_single (s : List F) (k : ℕ) (v : E) :
    publicContribution (fun j => if k = j.val then v else 0) s = v * publicWord s k := by
  simp only [publicContribution, List.sum_ofFn, Fin.val_zero, Fin.val_succ, publicWord]
  by_cases h : k = 0
  · simp [h]
  rw [ite_eq_right h, ite_eq_right h, zero_add]
  split
  · rename_i lt
    let i : Fin 8 := ⟨k - 1, by omega⟩
    rw [Finset.sum_eq_single i]
    · simp [i, Nat.sub_add_cancel (show 1 ≤ k by omega)]
    · intro j _ ne
      have no : k ≠ j.val + 1 := fun e => ne (Fin.ext (by simp [i, e]))
      rw [ite_eq_right no, zero_mul]
    · simp
  · rename_i gt
    rw [mul_zero]
    exact Finset.sum_eq_zero fun i _ => by rw [ite_eq_right (by omega), zero_mul]

variable {n k : ℕ}

private def weightedCell (ρ : List E) (x : FqCell fieldModulus n k) : E :=
  if x.row.val < 2 ^ ρ.length then Fq2.ofBase x.val * eqAt ρ x.row.val else 0

def cellColumns (ρ : List E) (cells : List (FqCell fieldModulus n k)) (j : Fin 9) : E :=
  (cells.map fun x => if x.col.val = j.val then weightedCell ρ x else 0).sum

theorem cellColumns_eq (ρ : List E) (cells : List (FqCell fieldModulus n k)) (j : Fin 9) :
    cellColumns ρ cells j =
      (cells.map fun x => if x.col.val = j.val ∧ x.row.val < 2 ^ ρ.length then
        Fq2.ofBase x.val * eqAt ρ x.row.val else 0).sum := by
  simp only [cellColumns, weightedCell, ite_and]

private def matrixRow (z : Fin k → F) (cells : List (FqCell fieldModulus n k)) (i : ℕ) : E :=
  if h : i < n then
    Fq2.ofBase ((cells.filter fun x => x.row = ⟨i, h⟩).foldr
      (fun x acc => x.val * z x.col + acc) 0)
  else 0

private theorem lift_word (v : F) :
    Fq2.ofBase v = algebraMap (ZMod fieldModulus) E (Exec.toZ v) := by
  rw [Fq2.algebraMap_eq, ofZ_toZ]

private theorem matrixRow_cons (z : Fin k → F) (x : FqCell fieldModulus n k)
    (xs : List (FqCell fieldModulus n k)) (i : ℕ) :
    matrixRow z (x :: xs) i =
      (if x.row.val = i then Fq2.ofBase x.val * Fq2.ofBase (z x.col) else 0) +
        matrixRow z xs i := by
  by_cases h : x.row.val = i
  · subst i
    simp [matrixRow, x.row.isLt, lift_word, toZ_add, toZ_mul]
  · simp only [matrixRow, ite_eq_right h, zero_add]
    split
    · rename_i lt
      have ne : x.row ≠ ⟨i, lt⟩ := fun eq => h (congrArg Fin.val eq)
      simp [ne]
    · rfl

private theorem cell_mle (ρ : List E) (x : FqCell fieldModulus n k) (v : E) :
    mle ρ (fun i => if x.row.val = i then Fq2.ofBase x.val * v else 0) = weightedCell ρ x * v := by
  simp only [mle_eq_cubeSum, cubeSum_eq_sum_range, mul_ite, mul_zero, Finset.sum_ite_eq,
    Finset.mem_range, weightedCell, ite_mul, zero_mul]
  split
  · ring
  · rfl

private theorem matrix_mle (ρ : List E) (cells : List (FqCell fieldModulus n k))
    (s : List F) (z : Fin k → F) (hz : ∀ i, Fq2.ofBase (z i) = publicWord s i.val) :
    mle ρ (matrixRow z cells) = publicContribution (cellColumns ρ cells) s := by
  induction cells with
  | nil =>
    have h : ∀ i, matrixRow (n := n) z [] i = 0 := by
      intro i
      unfold matrixRow
      split <;> rfl
    simp [mle_eq_cubeSum, cubeSum_eq_sum_range, h, publicContribution, cellColumns]
  | cons x xs ih =>
    rw [show matrixRow z (x :: xs) = _ from funext (matrixRow_cons z x xs), mle_add,
      cell_mle, hz, ih, ← contribution_single, ← contribution_add]
    apply congrArg (fun cols => publicContribution cols s)
    funext j
    simp only [cellColumns, List.map_cons, List.sum_cons]

section
variable {groups : ℕ} (frame : RowFrameN k) (profile : DirectProfile (lanes frame))
  {link : HeaderLink frame}
  (header : ∀ c, DirectProfile.DirectHeader (lanes frame c) (link c))

private theorem word_at (c : Fin k)
    (hw : (lanes frame c).dk.cs.w = 4) (i : Fin (2 ^ frame.cols c)) :
    Fq2.ofBase (profile.directZ (fun _ => 0) c (header c).state i) =
      publicWord (List.ofFn (header c).state) i.val := by
  have zero : (binEquiv _).symm i = (fun _ => false) ↔ i.val = 0 := by
    rw [← binEquiv_eq_zero_iff, Equiv.apply_symm_apply]
  simp only [DirectProfile.directZ, zero, FqCCS.pubSet, Finset.mem_filter, Finset.mem_univ,
    true_and, FqCCS.isPub, decide_eq_true_eq, Equiv.apply_symm_apply, publicWord]
  by_cases h : i.val = 0
  · rw [ite_eq_left h, ite_eq_left h]
    rfl
  rw [ite_eq_right h, ite_eq_right h]
  by_cases b : i.val ≤ 8
  · have pub : 0 < i.val ∧ i.val ≤ (lanes frame c).dk.cs.w + (lanes frame c).dk.cs.w := by omega
    rw [ite_eq_left pub, FqCCS.pubAt, dite_eq_left pub, ite_eq_left b,
      List.getD_eq_getElem _ _ (by rw [List.length_ofFn]; omega), List.getElem_ofFn]
  · simp [hw, b]
    rfl

variable (S : GroupingN k groups)

private theorem matrix_known (g : Fin groups)
    (j : Fin (S.m g)) (m : Fin 4) :
    let c := S.run g j
    (batch frame profile header { S with hasLane := fun _ => true } g).known (j, some m.succ) =
      matrixRow (profile.directZ (fun _ => 0) c (header c).state)
        ((lanes frame c).dk.cs.mats m) := by
  intro c
  funext i
  let z := profile.directZ (fun _ => 0) c (header c).state
  let cs := (lanes frame c).dk.cs
  let liftQ := algebraMap (ZMod fieldModulus) E
  change (∑ col : Fin (frame.cols c) → Bool,
    (if h : i < 2 ^ (6 + 19) then liftQ (cs.toSpec.M m ((binEquiv _).symm ⟨i, h⟩) col) else 0) *
      liftQ (Exec.toZ (z (binEquiv _ col)))) = matrixRow z (cs.mats m) i
  by_cases h : i < 2 ^ (6 + 19)
  · have mul := FqCCS.toZ_mulVecC cs m z ((binEquiv _).symm ⟨i, h⟩)
    rw [Equiv.apply_symm_apply] at mul
    simp only [matrixRow, dite_eq_left h, lift_word]
    change _ = liftQ (Exec.toZ (cs.mulVecC m z ⟨i, h⟩))
    rw [mul]
    simp only [Protocols.FieldCCS.mulVec, map_sum, map_mul]
  · simp only [matrixRow, dite_eq_right h, zero_mul, Finset.sum_const_zero]

theorem matrix_public (ρ : List E) (c : Fin k) (m : Fin 4)
    (hw : (lanes frame c).dk.cs.w = 4) :
    mle ρ ((batch frame profile header { S with hasLane := fun _ => true } (S.group c)).known
      (S.localIndex c, some m.succ)) =
      publicContribution (cellColumns ρ ((lanes frame c).dk.cs.mats m))
        (List.ofFn (header c).state) := by
  rw [matrix_known frame profile header S (S.group c) (S.localIndex c) m, S.covers]
  exact matrix_mle _ _ _ _ (word_at frame profile header c hw)

end

noncomputable def publicColumns (st : Compact.Statement) (d : DirectBytes.Draws)
    (c : Fin 3) (m : Fin 4) : Fin 9 → E :=
  cellColumns (List.ofFn (d.fresh (small512.group c))) ((lanes st.rows.frame c).dk.cs.mats m)

theorem freshKnown_public (st : Compact.Statement) (d : DirectBytes.Draws) (c : Fin 3) (m : Fin 4) :
    freshKnown st.rows d c (some m.succ) =
      publicContribution (publicColumns st d c m) (List.ofFn (st.rows.header c).state) := by
  exact matrix_public st.rows.frame st.rows.profile st.rows.header small512
    (List.ofFn (d.fresh (small512.group c))) c m rfl

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.cellColumns_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.matrix_public
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.freshKnown_public
