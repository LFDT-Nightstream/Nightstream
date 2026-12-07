import ProtogaLattice.Proofs.History.Recovery.Reporter.Repack

/-!
# Execution and cost of the shared-tape framing machine
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.CompactReporter.Repack

open Turing Protocols.IVC

variable (M : TM2ComputableAux (Option Bool) Bool) (head : List Bool)

theorem save_bit (k : ℕ) (b : Bool) (xs : List (Option Bool)) (ys : List Bool) (v : Reg M) :
    (machine M head k).tm.step (cfg M head k false v (some b::xs) ys) =
      some (cfg M head k false (.inr (some b)) xs (b::ys)) := by
  change some (TM2.stepAux (capture M k) v _) = _
  simp only [capture,popIn,pushSave,TM2.stepAux,in_mem,List.map_cons,List.head?_cons,List.tail_cons,
    Option.bind_some,Equiv.apply_symm_apply,value,Sum.elim_inr,Function.comp_apply]
  rw [change_in,out_mem,←List.map_cons,change_out]
  rfl

def afterCoins (bits : List Bool) : Reg M := bits.getLast?.elim (.inr none) (fun b => .inr (some b))

theorem capture_coins (bits : List Bool) (xs : List (Option Bool)) (ys : List Bool) (v : Reg M) :
    (machine M head bits.length).tm.step (cfg M head bits.length false v (none::(bits.map some++xs)) ys) =
      some (cfg M head bits.length true (afterCoins M bits) (none::xs) (bits.reverse++ys)) := by
  change some (TM2.stepAux (capture M _) v _) = _
  simp only [capture,popIn,TM2.stepAux,in_mem,List.map_cons,List.head?_cons,List.tail_cons,Option.bind_some,
    Equiv.apply_symm_apply,value,Sum.elim_inr,Function.comp_apply]
  rw [change_in,copied]
  simp only [TM2.stepAux,in_mem,←List.map_cons,change_in]
  rfl

theorem saved (bits x : List Bool) (xs : List (Option Bool)) (ys : List Bool) (v : Reg M) :
    (flip bind (machine M head bits.length).tm.step)^[x.length+1]
      (some (cfg M head bits.length false v (x.map some++(none::(bits.map some++xs))) ys)) =
        some (cfg M head bits.length true (afterCoins M bits) (none::xs) (bits.reverse++x.reverse++ys)) := by
  induction x generalizing ys v with
  | nil => simpa only [List.length_nil,List.reverse_nil,List.map_nil,List.nil_append,List.append_nil,zero_add,Function.iterate_one,Function.flip_def,Option.bind_eq_bind,Option.bind_some] using capture_coins M head bits xs ys v
  | cons b bs ih =>
    rw [List.length_cons,Function.iterate_succ_apply]
    simp only [Function.flip_def,Option.bind_eq_bind,Option.bind_some,List.map_cons,List.cons_append]
    rw [save_bit]
    simpa only [Function.flip_def,Option.bind_eq_bind,List.reverse_cons,List.append_assoc,List.singleton_append] using ih (b::ys) (.inr (some b))

theorem put_bit (k : ℕ) (b : Bool) (xs : List (Option Bool)) (ys : List Bool) (v : Reg M) :
    (machine M head k).tm.step (cfg M head k true v xs (b::ys)) =
      some (cfg M head k true (.inr (some b)) (some b::xs) ys) := by
  change some (TM2.stepAux (restore M head) v _) = _
  simp only [restore,TM2.stepAux,out_mem,List.map_cons,List.head?_cons,List.tail_cons,Option.map_some,
    Equiv.apply_symm_apply,value,Sum.elim_inr,Function.comp_apply]
  rw [change_out,in_mem,←List.map_cons,change_in]
  rfl

theorem enter (k : ℕ) (xs : List (Option Bool)) (v : Reg M) :
    (machine M head k).tm.step (cfg M head k true v xs []) =
      some (lifted M head k (initList M.tm (((head.map some)++xs).map M.inputAlphabet.symm))) := by
  change some (TM2.stepAux (restore M head) v _) = _
  simp only [restore,TM2.stepAux,out_mem,List.map_nil,List.head?_nil,List.tail_nil,Option.map_none,
    value,Sum.elim_inr,Function.comp_apply]
  rw [show ([] : List (M.tm.Γ M.tm.k₁)) = ([] : List Bool).map M.outputAlphabet.symm from rfl,change_out,pushed]
  simp only [TM2.stepAux,init_mem]; rfl

theorem restored (k : ℕ) (ys : List Bool) (xs : List (Option Bool)) (v : Reg M) :
    (flip bind (machine M head k).tm.step)^[ys.length+1] (some (cfg M head k true v xs ys)) =
      some (lifted M head k (initList M.tm (((head.map some)++ys.reverse.map some++xs).map M.inputAlphabet.symm))) := by
  induction ys generalizing xs v with
  | nil => simpa only [List.length_nil,List.reverse_nil,List.map_nil,List.append_nil,zero_add,Function.iterate_one,Function.flip_def,Option.bind_eq_bind,Option.bind_some] using enter M head k xs v
  | cons b bs ih =>
    rw [List.length_cons,Function.iterate_succ_apply]
    simp only [Function.flip_def,Option.bind_eq_bind,Option.bind_some]
    rw [put_bit M head k b xs bs v]
    simpa only [Function.flip_def,Option.bind_eq_bind,List.reverse_cons,List.map_append,List.map_cons,List.map_nil,List.append_assoc,List.singleton_append] using
      ih (some b::xs) (.inr (some b))

def overhead (n k : ℕ) := n+n+k+2

theorem prepared (x bits r : List Bool) :
    (flip bind (machine M head bits.length).tm.step)^[overhead x.length bits.length]
      (some (initList (machine M head bits.length).tm ((machineInput x (bits++r)).map M.inputAlphabet.symm))) =
      some (lifted M head bits.length (initList M.tm ((machineInput (head++x++bits) r).map M.inputAlphabet.symm))) := by
  let ys := bits.reverse++x.reverse
  have count : overhead x.length bits.length = (ys.length+1)+(x.length+1) := by
    simp only [overhead,ys,List.length_append,List.length_reverse]; omega
  rw [count,Function.iterate_add_apply]
  let tail := r.map some
  have start : initList (machine M head bits.length).tm ((machineInput x (bits++r)).map M.inputAlphabet.symm) =
      cfg M head bits.length false (.inl M.tm.initialState) (x.map some++none::(bits.map some++tail)) [] := by
    have wire : machineInput x (bits++r) = x.map some++none::(bits.map some++tail) := by
      simp [machineInput,tail]
    rw [wire]; unfold cfg; rw [init_mem]; rfl
  rw [start,saved,List.append_nil,restored]
  simp only [ys,List.reverse_append,List.reverse_reverse,List.map_append,machineInput,tail,List.append_assoc,List.singleton_append]

theorem outputs (x bits r out : List Bool) {t : ℕ} (run : TM2OutputsInTime M.tm
    ((machineInput (head++x++bits) r).map M.inputAlphabet.symm) (some (out.map M.outputAlphabet.symm)) t) :
    Nonempty (TM2OutputsInTime (machine M head bits.length).tm ((machineInput x (bits++r)).map M.inputAlphabet.symm)
      (some (out.map M.outputAlphabet.symm)) (t+overhead x.length bits.length)) := by
  refine ⟨{steps:=run.steps+overhead x.length bits.length,steps_le_m:=Nat.add_le_add_right run.steps_le_m _,evals_in_steps:=?_}⟩
  rw [Function.iterate_add_apply,prepared]
  exact simulate M head bits.length _ _ _ run.evals_in_steps

theorem embed_size (k : ℕ) (q : M.tm.Stmt) :
    statementSize (machine M head k).tm (embed M q) = statementSize M.tm q := by
  induction q <;> simp only [embed,statementSize, *]

theorem copies_size (k j : ℕ) (q : Code M) : statementSize (machine M head k).tm (copyCoins M j q) =
    2*j + statementSize (machine M head k).tm q := by
  induction j with
  | zero => simp [copyCoins]
  | succ j ih =>
    change 1+(1+statementSize (machine M head k).tm (copyCoins M j q)) = _
    rw [ih]; omega

theorem pushes_size (k : ℕ) (xs : List Bool) (q : Code M) : statementSize (machine M head k).tm (pushHead M xs q) =
    xs.length + statementSize (machine M head k).tm q := by
  induction xs generalizing q with
  | nil => simp [pushHead]
  | cons b bs ih =>
    rw [pushHead,List.foldl_cons,←pushHead,ih,List.length_cons]
    change _+(1+_) = _; omega

theorem control (k : ℕ) : controlSize (machine M head k).tm = controlSize M.tm + 2*k + head.length + 17 := by
  let _ := M.tm.ΛFin
  let _ := M.tm.kFin
  let _ := M.tm.σFin
  unfold controlSize
  change Nat.card (Reg M) + Nat.card (Label M) + Nat.card M.tm.K + (∑ j, Nat.card (M.tm.Γ j)) +
    (∑ l : Label M, statementSize (machine M head k).tm ((machine M head k).tm.m l)) = _
  have original (l : M.tm.Λ) : statementSize (machine M head k).tm ((machine M head k).tm.m (.inl l)) =
      statementSize M.tm (M.tm.m l) := embed_size M head k _
  have first : statementSize (machine M head k).tm ((machine M head k).tm.m (.inr false)) = 2*k+6 := by
    change 1+(1+(1+1)+statementSize (machine M head k).tm (copyCoins M k _)) = _
    rw [copies_size]; change 1+(1+(1+1)+(2*k+(1+1))) = _; omega
  have second : statementSize (machine M head k).tm ((machine M head k).tm.m (.inr true)) = head.length+6 := by
    change 1+(1+(1+1)+statementSize (machine M head k).tm (pushHead M head _)) = _
    rw [pushes_size]; change 1+(1+(1+1)+(head.length+(1+1))) = _; omega
  simp only [Reg,Label,Nat.card_sum,Nat.card_eq_fintype_card (α:=Option Bool),Fintype.card_option,
    Nat.card_eq_fintype_card (α:=Bool),Fintype.card_bool,Fintype.sum_sum_type,original,Fintype.sum_bool,first,second]
  omega

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.CompactReporter.Repack
