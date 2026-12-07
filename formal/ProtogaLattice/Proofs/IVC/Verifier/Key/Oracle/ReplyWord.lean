import ProtogaLattice.Implementation.Machines.Tapes.PhysicalTapeSequence
import ProtogaLattice.Implementation.Machines.Bytecode.MachineOutput
import ProtogaLattice.Implementation.Machines.Bits.Filter
import ProtogaLattice.Implementation.Machines.Bytecode.ByteBlockMap
import ProtogaLattice.Spec.Security.ModuleSIS.Reply

/-! # A finite machine that frames arbitrary solver output for a Paper 2 oracle reply -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyWord

open Turing Protocols.IVC AdaptiveFoldGame Params.ModuleSISWire
open PhysicalBitFilter (Stack Γ mem updateIn updateSaved updateOut)
open BytePipeline.BlockMap (Runs runs_step runs_join)

private abbrev Cursor (w : ℕ) := Option (Fin (w+1) × Fin (w+2))

private def start (w : ℕ) : Cursor w := some (Fin.last w,⟨1,by omega⟩)

private def next {w : ℕ} (q : Cursor w) (b : Bool) : Cursor w :=
  match q with
  | none => none
  | some (left,slots) =>
    if left.val = 0 ∨ slots.val = 0 then none else
      some (⟨left.val-1,by omega⟩,⟨if b then min (slots.val+1) (w+1) else slots.val-1,by split <;> omega⟩)

private def finish {w : ℕ} (q : Cursor w) : Bool × Fin (w+1) :=
  match q with
  | some (left,slots) => if slots.val = 0 then (true,left) else (false,Fin.last w)
  | none => (false,Fin.last w)

private theorem rejected (w : ℕ) (xs : List Bool) : xs.foldl next (none : Cursor w) = none := by
  induction xs with
  | nil => rfl
  | cons b xs ih => exact ih

private theorem finish_spec {w : ℕ} (xs : List Bool) (left : Fin (w+1)) (slots : Fin (w+2))
    (safe : left.val+slots.val ≤ w+1) :
    finish (xs.foldl next (some (left,slots))) =
      if xs.length ≤ left.val ∧ openSlots slots.val xs = some 0 then
        (true,⟨left.val-xs.length,by omega⟩) else (false,Fin.last w) := by
  induction xs generalizing left slots with
  | nil => simp [finish,openSlots]
  | cons b xs ih =>
    by_cases fail : left.val = 0 ∨ slots.val = 0
    · simp only [List.foldl_cons,next,fail,ite_true,rejected,finish]
      rcases fail with h | h
      · simp [h]
      · simp [h,openSlots]
    · have space : (xs.length+1 ≤ left.val) = (xs.length ≤ left.val-1) := propext (by omega)
      have diff : left.val - 1 - xs.length = left.val - (xs.length+1) := by omega
      obtain ⟨k,hk⟩ := Nat.exists_eq_succ_of_ne_zero (show slots.val ≠ 0 by omega)
      cases b <;> simp only [List.foldl_cons,next,fail,ite_false,Bool.false_eq_true,ite_true,List.length_cons]
      · rw [ih _ _ (by dsimp; omega)]
        simp only [hk,openSlots,Nat.succ_sub_one,space,diff]
      · rw [ih _ _ (by dsimp; omega)]
        simp only [hk,min_eq_left (show k.succ+1 ≤ w+1 by omega),openSlots,space,diff]

private abbrev Label (w : ℕ) := Unit ⊕ ((Bool × Fin (w+1)) ⊕ Bool)
private abbrev Reg (w : ℕ) := Cursor w × Option Bool
private abbrev Code (w : ℕ) := TM2.Stmt Γ (Label w) (Reg w)

private def padCount {w : ℕ} (padded : Bool) (n : Fin (w+1)) : Fin (w+1) :=
  if padded then n else 0

abbrev paddingWidth (padded : Bool) (w : ℕ) := bif padded then w else 0

def reply (padded : Bool) (w : ℕ) (xs : List Bool) :=
  bif padded then replyBits w xs else replyString w xs

private def code (w : ℕ) (padded : Bool) : Label w → Code w
  | .inl () => .pop .input (fun v x => (v.1,x.join)) <|
      .branch (fun v => v.2.isSome)
        (.push .saved (fun v => v.2.getD false) (.load (fun v => (next v.1 (v.2.getD false),none)) (.goto fun _ => .inl ())))
        (.goto fun v => .inr (.inl ((finish v.1).1,padCount padded (finish v.1).2)))
  | .inr (.inl (ok,n)) => Fin.cases (.goto fun _ => .inr (.inr ok))
      (fun i => .push .out (fun _ => !ok) (.goto fun _ => .inr (.inl (ok,i.castSucc)))) n
  | .inr (.inr ok) => .pop .saved (fun v x => (v.1,x)) <|
      .branch (fun v => v.2.isSome)
        (if ok then .push .out (fun v => v.2.getD false) (.goto fun _ => .inr (.inr ok))
         else .goto fun _ => .inr (.inr ok))
        (.load (fun _ => (start w,none)) .halt)

abbrev machine (w : ℕ) (padded : Bool := true) : TM2ComputableAux (Option Bool) Bool where
  tm := { K := Stack, k₀ := .input, k₁ := .out, Γ := Γ, Γk₀Fin := inferInstanceAs (Fintype (Option Bool)),
          Λ := Label w, main := .inl (), σ := Reg w, initialState := (start w,none), m := code w padded }
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _

private def point (padded : Bool) {w : ℕ} (l : Label w) (q : Cursor w) (prev : Option Bool)
    (xs : List (Option Bool)) (saved out : List Bool) : (machine w padded).tm.Cfg :=
  ⟨some l,(q,prev),mem xs saved out⟩

private theorem scan (padded : Bool) {w : ℕ} (q : Cursor w) (xs saved : List Bool) :
    let last := xs.foldl next q
    Runs (machine w padded).tm (point padded (.inl ()) q none (machineInput xs []) saved [])
      (point padded (.inr (.inl ((finish last).1,padCount padded (finish last).2))) last none [] (xs.reverse ++ saved) []) (xs.length+1) := by
  induction xs generalizing q saved with
  | nil =>
    apply runs_step
    simp [FinTM2.step,TM2.step,point,machine,code,TM2.stepAux,machineInput,mem,updateIn]
    rfl
  | cons b bs ih =>
    have h : Runs (machine w padded).tm (point padded (.inl ()) q none (machineInput (b::bs) []) saved [])
        (point padded (.inl ()) (next q b) none (machineInput bs []) (b::saved) []) 1 := by
      apply runs_step
      simp [FinTM2.step,TM2.step,point,machine,code,TM2.stepAux,machineInput,mem,updateIn,updateSaved]
      rfl
    simpa only [List.length_cons,List.foldl_cons,List.reverse_cons,List.append_assoc,List.singleton_append,
      Nat.add_comm 1 (bs.length+1)] using runs_join h (ih (next q b) (b::saved))

private theorem padding (padded : Bool) {w : ℕ} (ok : Bool) (q : Cursor w) (saved out : List Bool) (n : Fin (w+1)) :
    Runs (machine w padded).tm (point padded (.inr (.inl (ok,n))) q none [] saved out)
      (point padded (.inr (.inr ok)) q none [] saved (List.replicate n.val (!ok) ++ out)) (n.val+1) := by
  obtain ⟨n,hn⟩ := n
  induction n generalizing out with
  | zero => rfl
  | succ n ih =>
    let i : Fin w := ⟨n,by omega⟩
    have h : Runs (machine w padded).tm (point padded (.inr (.inl (ok,i.succ))) q none [] saved out)
        (point padded (.inr (.inl (ok,i.castSucc))) q none [] saved ((!ok)::out)) 1 := by
      apply runs_step
      change some (TM2.stepAux (code w padded (.inr (.inl (ok,i.succ)))) _ _) = _
      simp [code,TM2.stepAux,point,mem,updateOut]
      rfl
    have eqn : i.succ = (⟨n+1,hn⟩ : Fin (w+1)) := Fin.ext rfl
    rw [eqn] at h
    have tail := ih ((!ok)::out) (by omega)
    simpa only [Fin.val_mk,List.replicate_succ',List.append_assoc,List.singleton_append,Nat.add_comm 1 (n+1)]
      using runs_join h tail

private theorem drain (padded : Bool) {w : ℕ} (ok : Bool) (q : Cursor w) (prev : Option Bool) (saved out : List Bool) :
    Runs (machine w padded).tm (point padded (.inr (.inr ok)) q prev [] saved out)
      (haltList (machine w padded).tm ((if ok then saved.reverse else []) ++ out)) (saved.length+1) := by
  induction saved generalizing prev out with
  | nil =>
    apply runs_step
    have st : (haltList (machine w padded).tm out).stk = mem [] [] out := by funext k; cases k <;> rfl
    change some (TM2.stepAux (code w padded (.inr (.inr ok))) _ _) = _
    simp only [code,TM2.stepAux,mem,List.head?_nil,List.tail_nil,Option.isSome_none,updateSaved,
      List.reverse_nil,ite_self,List.nil_append]
    exact congrArg some (congrArg (TM2.Cfg.mk none (start w,none)) st.symm)
  | cons b bs ih =>
    have h : Runs (machine w padded).tm (point padded (.inr (.inr ok)) q prev [] (b::bs) out)
        (point padded (.inr (.inr ok)) q (some b) [] bs (if ok then b::out else out)) 1 := by
      apply runs_step
      cases ok <;> simp [FinTM2.step,TM2.step,point,machine,code,TM2.stepAux,mem,updateSaved,updateOut] <;> rfl
    have run := runs_join h (ih (some b) _)
    cases ok <;> simpa only [Bool.false_eq_true,ite_false,ite_true,List.reverse_cons,List.append_assoc,
      List.singleton_append,List.length_cons,Nat.add_comm 1 (bs.length+1)] using run

theorem output (w : ℕ) (xs : List Bool) (padded : Bool := true) :
    Nonempty (TM2OutputsInTime (machine w padded).tm (machineInput xs []) (some (reply padded w xs)) (2*xs.length+paddingWidth padded w+3)) := by
  let last := xs.foldl next (start w)
  let ok := (finish last).1
  let pad := padCount padded (finish last).2
  have head := scan padded (start w) xs []
  simp only [List.append_nil] at head
  have run := runs_join (runs_join head (padding padded ok last xs.reverse [] pad))
    (drain padded ok last none xs.reverse (List.replicate pad.val (!ok) ++ []))
  have init : initList (machine w padded).tm (machineInput xs []) = point padded (.inl ()) (start w) none (machineInput xs []) [] [] := by
    apply congrArg (TM2.Cfg.mk (some (machine w padded).tm.main) (start w,none))
    funext k; cases k <;> rfl
  have final := finish_spec xs (Fin.last w) (⟨1,by omega⟩ : Fin (w+2)) (by simp)
  change finish last = _ at final
  have value : (if ok then xs.reverse.reverse else []) ++ (List.replicate pad.val (!ok) ++ []) = reply padded w xs := by
    cases padded <;> simp only [ok, pad, padCount, final, Fin.val_last, reply, replyBits, replyString,
      List.append_nil, List.reverse_reverse, Bool.false_eq_true, ite_false, ite_true]
    all_goals split <;> simp
  rw [value,← init] at run
  refine ⟨{ steps := _, evals_in_steps := run, steps_le_m := ?_ }⟩
  rw [List.length_reverse]
  cases padded
  · change _ + (0+1) + _ ≤ _
    omega
  · have limit := pad.isLt
    change _ ≤ 2*xs.length+w+3
    omega

def controlBound (w : ℕ) := 3*(1+(w+1)*(w+2)) + 7*(3+2*(w+1)) + 10

theorem control (w : ℕ) (padded : Bool := true) : controlSize (machine w padded).tm ≤ controlBound w := by
  let tm := (machine w padded).tm
  have size (l : Label w) : statementSize tm (code w padded l) ≤ 6 := by
    rcases l with u | (⟨ok,n⟩ | ok)
    · cases u; change 6 ≤ 6; decide
    · induction n using Fin.cases with
      | zero => change 1 ≤ 6; decide
      | succ i => change 2 ≤ 6; decide
    · cases ok
      · change 5 ≤ 6; decide
      · change 6 ≤ 6; decide
  have total := Finset.sum_le_sum (s := Finset.univ) (fun l _ => size l)
  have alph (k : Stack) : Nat.card (Γ k) = if k = .input then 3 else 2 := by
    cases k <;> simp [Γ,Nat.card_eq_fintype_card]
  have cells : (∑ k : Stack, Nat.card (Γ k)) = 7 := by simp only [alph]; decide
  have labels : Nat.card (Label w) = 3+2*(w+1) := by
    simp [Label,Nat.card_eq_fintype_card]; omega
  have regs : Nat.card (Reg w) = 3*(1+(w+1)*(w+2)) := by
    simp [Reg,Cursor,Nat.card_eq_fintype_card]; ring
  change Nat.card (Reg w) + Nat.card (Label w) + Nat.card Stack + (∑ k, Nat.card (Γ k)) +
    (∑ l, statementSize tm (code w padded l)) ≤ _
  rw [regs,labels,cells,show Nat.card Stack = 3 by rw [Nat.card_eq_fintype_card]; decide]
  simp only [Finset.sum_const,Finset.card_univ,smul_eq_mul,← Nat.card_eq_fintype_card,labels] at total
  unfold controlBound
  omega

theorem resources (w : ℕ) : controlSize (machine w).tm ≤ controlBound w ∧ ∀ xs : List Bool,
    Nonempty (TM2OutputsInTime (machine w).tm (machineInput xs []) (some (replyBits w xs)) (2*xs.length+w+3)) :=
  ⟨control w,output w⟩

abbrev afterSolver (p : TM2ComputableAux (Option Bool) Bool) (w : ℕ) (padded : Bool := true) :=
  PhysicalTapeSequence.machine p (machine w padded)

theorem solver_cost_for (p : TM2ComputableAux (Option Bool) Bool) (w : ℕ) (padded : Bool := true) :
    controlSize (afterSolver p w padded).tm ≤ controlSize p.tm + controlBound w + 43 ∧
    ∀ (input : List (Option Bool)) (xs : List Bool) (t : ℕ),
      TM2OutputsInTime p.tm (input.map p.inputAlphabet.symm) (some (xs.map p.outputAlphabet.symm)) t →
      let cost := t+4*xs.length+paddingWidth padded w+7
      cost ≤ t+4*(input.length+t*controlSize p.tm)+paddingWidth padded w+7 ∧
      Nonempty (TM2OutputsInTime (afterSolver p w padded).tm (input.map (afterSolver p w padded).inputAlphabet.symm)
        (some ((reply padded w xs).map (afterSolver p w padded).outputAlphabet.symm)) cost) := by
  refine ⟨?_,?_⟩
  · rw [afterSolver,PhysicalTapeSequence.control]
    have h := control w padded
    omega
  intro input xs t ran cost
  have length := outputs_length_le _ ran
  simp only [List.length_map] at length
  refine ⟨by dsimp [cost]; omega,?_⟩
  obtain ⟨right⟩ := output w xs padded
  have mapped : TM2OutputsInTime (machine w padded).tm ((machineInput xs []).map (machine w padded).inputAlphabet.symm)
      (some ((reply padded w xs).map (machine w padded).outputAlphabet.symm)) (2*xs.length+paddingWidth padded w+3) := by
    change TM2OutputsInTime (machine w padded).tm ((machineInput xs []).map id) (some ((reply padded w xs).map id)) _
    simpa only [List.map_id] using right
  have run := PhysicalTapeSequence.outputs p (machine w padded) ran mapped
  rw [show cost = t+(2*xs.length+paddingWidth padded w+3)+2*xs.length+4 by dsimp [cost]; omega]
  exact run

theorem solver_cost (p : TM2ComputableAux (Option Bool) Bool) (w : ℕ) :
    controlSize (afterSolver p w).tm ≤ controlSize p.tm + controlBound w + 43 ∧
    ∀ (input : List (Option Bool)) (xs : List Bool) (t : ℕ),
      TM2OutputsInTime p.tm (input.map p.inputAlphabet.symm) (some (xs.map p.outputAlphabet.symm)) t →
      let cost := t+4*xs.length+w+7
      cost ≤ t+4*(input.length+t*controlSize p.tm)+w+7 ∧
      Nonempty (TM2OutputsInTime (afterSolver p w).tm (input.map (afterSolver p w).inputAlphabet.symm)
        (some ((replyBits w xs).map (afterSolver p w).outputAlphabet.symm)) cost) :=
  solver_cost_for p w true

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyWord
