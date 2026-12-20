import W24CircuitEvidenceSizingBits

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 2000000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template

open Exec.Memory Exec.Memory.MemoryApp Protocols.Memory

private theorem linear_sum (l : List Expr) (h : ∀ e ∈ l, linear e = true) :
    linear (Expr.sum l) = true := by
  induction l with
  | nil => rfl
  | cons e l ih =>
    change (linear e && linear (Expr.sum l)) = true
    rw [h e List.mem_cons_self, ih (fun x hx => h x (List.mem_cons_of_mem e hx))]
    rfl

private theorem padding (t : Template) (j : ℕ) :
    RowCounts (Rows.paddingRows (Sym.pad t.geometry j) (Sym.opLane t.geometry j).tail) 1 0 := by
  have len : (Sym.opLane t.geometry j).tail.length < fieldModulus := by
    simp only [List.length_tail, Sym.opLane, List.length_append, List.length_ofFn,
      List.length_cons, List.length_nil]
    cases t <;> decide
  have lin : linear (Expr.sum (Sym.opLane t.geometry j).tail) = true := by
    apply linear_sum
    intro e he
    obtain ⟨_, rfl⟩ := opWord _ _ (List.mem_of_mem_tail he)
    rfl
  rw [Rows.paddingRows, ite_eq_left len]
  refine ⟨rfl, ?_⟩
  generalize Expr.sum (Sym.opLane t.geometry j).tail = x at lin ⊢
  change zeroCols (.mul (.var _) x) + 0 = 0
  cases x with
  | const _ | var _ => rfl
  | add a b | mul a b =>
    rw [zeroCols, bilinearForm_mul _ _ (by intro v eq; cases eq) (by intro v eq; cases eq),
      lin, linear]
    rfl

private theorem join_append (a b : Checks) :
    joinChecks (a ++ b) = joinChecks a ++ joinChecks b := by
  have add (init : List Expr) :
      b.foldl (fun rows check => rows ++ check.2) init = init ++ joinChecks b := by
    induction b generalizing init with
    | nil => simp [joinChecks]
    | cons x b ih =>
      unfold joinChecks
      rw [List.foldl_cons, List.foldl_cons, ih, ih, List.nil_append, List.append_assoc]
  rw [joinChecks, List.foldl_append, add]; rfl

def slotCount (t : Template) : ℕ := 12 + (t.geometry.addrWidth - t.geometry.r) +
  (t.geometry.addrWidth - t.geometry.μ)

theorem slotCounts (t : Template) (j : Fin t.geometry.bOps) :
    RowCounts (Rows.slotRows t.geometry j) t.slotCount 0 := by
  have le : j.val - 1 < t.geometry.bOps := (Nat.sub_le _ _).trans_lt j.isLt
  have pad := padding t j.val
  rw [Rows.slotRows, Rows.slotChecks, join_append]
  simp only [RowCounts, List.length_append, List.map_append, List.sum_append,
    joinChecks, List.foldl_cons, List.foldl_nil, List.nil_append, pad.1, pad.2]
  by_cases first : j.val = 0
  · simp only [Sym.cntBefore, Sym.opsProductAfter,
      first, ite_true, Nat.zero_add, Nat.reduceSub, Nat.reduceEqDiff, ite_false]
    cases t <;> exact ⟨rfl, rfl⟩
  · simp only [Sym.cntBefore, Sym.opsProductAfter,
      first, Nat.succ_ne_zero, Nat.add_sub_cancel, le, j.isLt, ite_true, ite_false]
    cases t <;> exact ⟨rfl, rfl⟩

theorem scanCounts (t : Template) (j : Fin t.geometry.bScan) :
    RowCounts (Rows.scanRows t.geometry j) 6 0 := by
  have le : j.val - 1 < t.geometry.bScan := (Nat.sub_le _ _).trans_lt j.isLt
  by_cases first : j.val = 0
  · simp only [Rows.scanRows, Rows.scanChecks, Sym.scanProductAfter,
      first, ite_true, Nat.zero_add, Nat.reduceSub, Nat.reduceEqDiff, ite_false]
    cases t <;> exact ⟨rfl, rfl⟩
  · simp only [Rows.scanRows, Rows.scanChecks, Sym.scanProductAfter,
      first, Nat.succ_ne_zero, Nat.add_sub_cancel, le, j.isLt, ite_true, ite_false]
    cases t <;> exact ⟨rfl, rfl⟩

theorem armCounts (t : Template) :
    RowCounts (Rows.armRows t.geometry) 39 0 := by
  unfold RowCounts
  cases t <;> decide +kernel

theorem closeCounts (t : Template) :
    RowCounts (Rows.closeRows t.geometry) 37 9 := by
  unfold RowCounts
  cases t <;> decide +kernel

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template.slotCounts
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template.scanCounts
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template.armCounts
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template.closeCounts
