import ProtogaLattice.Implementation.Machines.Cost.TM2Trace
import ProtogaLattice.Implementation.Machines.Bytecode.TabulatedControl

/-! # Copying the public binary input on a zero-bit random tape -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PublicCopy

open Protocols.IVC TabulatedControl Turing

def machine : FinTM2 where
  K := Option Bool
  k₀ := none
  k₁ := some true
  Γ k := match k with | none => Option Bool | some _ => Bool
  Γk₀Fin := (inferInstance : Fintype (Option Bool))
  Λ := Bool
  main := false
  σ := Option Bool
  initialState := none
  m phase := bif phase then
    .pop (some false) (fun _ bit => bit) (.branch Option.isSome
      (.push (some true) (fun b => b.getD false) (.goto fun _ => true)) .halt)
    else
    .pop none (fun _ bit => bit.join) (.branch Option.isSome
      (.push (some false) (fun b => b.getD false) (.goto fun _ => false)) (.goto fun _ => true))

private def state (phase : Bool) (v : Option Bool) (input stack output : List Bool) : machine.Cfg :=
  ⟨some phase, v, fun k => match k with
    | none => bif phase then [] else input.map some ++ [none]
    | some false => stack
    | some true => output⟩

private theorem read (input stack : List Bool) (v : Option Bool) :
    (flip bind machine.step)^[input.length + 1] (some (state false v input stack [])) =
      some (state true none [] (input.reverse ++ stack) []) := by
  induction input generalizing stack v with
  | nil =>
    change machine.step (state false v [] stack []) = _
    simp [state, machine, FinTM2.step, TM2.step, TM2.stepAux]
    congr 2
    funext k
    rcases k with _|(_|_) <;> rfl
  | cons b bs ih =>
    have step : machine.step (state false v (b::bs) stack []) =
        some (state false (some b) bs (b::stack) []) := by
      simp [state, machine, FinTM2.step, TM2.step, TM2.stepAux]
      congr 2
      funext k
      rcases k with _|(_|_) <;> rfl
    rw [List.length_cons, Function.iterate_succ_apply]
    change (flip bind machine.step)^[bs.length+1] (machine.step (state false v (b::bs) stack [])) = _
    rw [step, ih]
    simp

private theorem write (stack output : List Bool) (v : Option Bool) :
    (flip bind machine.step)^[stack.length + 1] (some (state true v [] stack output)) =
      some (haltList machine (stack.reverse ++ output)) := by
  induction stack generalizing output v with
  | nil =>
    change machine.step (state true v [] [] output) = _
    simp [state, machine, FinTM2.step, TM2.step, TM2.stepAux, haltList]
    congr 2
    funext k
    rcases k with _|(_|_) <;> rfl
  | cons b bs ih =>
    have step : machine.step (state true v [] (b::bs) output) =
        some (state true (some b) [] bs (b::output)) := by
      simp [state, machine, FinTM2.step, TM2.step, TM2.stepAux]
      congr 2
      funext k
      rcases k with _|(_|_) <;> rfl
    rw [List.length_cons, Function.iterate_succ_apply]
    change (flip bind machine.step)^[bs.length+1] (machine.step (state true v [] (b::bs) output)) = _
    rw [step, ih]
    simp

noncomputable def cert : ExpectedTime (2 * Polynomial.X + 2) (fun _ => 0) (fun x _ => x) where
  machine := ⟨machine, Equiv.refl _, Equiv.refl _⟩
  finiteAlphabet := by
    intro k
    cases k
    · exact (inferInstance : Finite (Option Bool))
    · exact (inferInstance : Finite Bool)
  steps := fun x _ => 2 * x.length + 2
  computes := by
    intro x r
    have start : initList machine (machineInput x (List.ofFn r)) = state false none x [] [] := by
      rw [List.ofFn_zero, machineInput, List.map_nil, List.append_nil]
      unfold initList state
      congr 1
      funext k
      rcases k with _|(_|_) <;> rfl
    refine ⟨TM2TraceGolf.fromIterate (k := (x.reverse.length+1) + (x.length+1)) ?_
      (by rw [List.length_reverse]; omega)⟩
    change (flip bind machine.step)^[_] (some (initList machine ((machineInput x (List.ofFn r)).map id))) =
      some (haltList machine (x.map id))
    erw [List.map_id, List.map_id, start, Function.iterate_add_apply, read, List.append_nil,
      write, List.reverse_reverse, List.append_nil]
  expected := by
    intro x
    simp [Polynomial.eval_add, Polynomial.eval_mul]

theorem size_eq : TabulatedControl.size cert.machine.tm = 96 := by
  change TabulatedControl.size machine = 96
  change Nat.card (Option Bool) + Nat.card Bool + Nat.card (Option Bool) +
    (∑ k : Option Bool, Nat.card (machine.Γ k)) + (∑ l : Bool, statementSize machine (machine.m l)) +
    (∑ l : Bool, statementBits machine (machine.m l)) + 8 = 96
  rw [Fintype.sum_option, Fintype.sum_bool, Fintype.sum_bool, Fintype.sum_bool]
  simp [machine, statementBits, statementSize]
  decide

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PublicCopy
