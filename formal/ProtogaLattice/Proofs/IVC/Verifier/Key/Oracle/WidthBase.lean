import ProtogaLattice.Spec.Security.ModuleSIS.Width
import ProtogaLattice.Implementation.Machines.Bytecode.ByteBlockMap
import ProtogaLattice.Implementation.Machines.Cost.RandomizedTime

/-! # Computing the Paper 2 width base on the public input stack -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthBase

open Turing Protocols.IVC Params.ModuleSISWire
open BytePipeline.BlockMap (Runs runs_join runs_step)

inductive Stack | input | saved | base deriving DecidableEq
instance : Fintype Stack := ⟨{.input,.saved,.base}, by intro k; cases k <;> decide⟩

private abbrev Code := TM2.Stmt (fun _ : Stack => Bool) (Fin 4) (Option Bool)
private def jump (phase : Fin 4) : Code := .load (fun _ => none) (.goto fun _ => phase)
private def tick (s : Code) : Code := .push .base (fun _ => false) s
private def save (b : Bool) (s : Code) : Code := .push .saved (fun _ => b) s

private def readGroup : ℕ → Code
  | 0 => jump 2
  | n+1 => .pop .input (fun _ x => x) (.branch Option.isSome
      (.push .saved (fun v => v.getD false) (readGroup n)) (jump 2))

private def groupCode (n : ℕ) : Code :=
  .peek .input (fun _ x => x) (.branch Option.isSome (tick (readGroup n)) (jump 3))

private def code : Fin 4 → Code := ![
  .pop .input (fun _ _ => none) (save true (tick (tick (jump 1)))),
  .pop .input (fun _ x => x) (.branch (fun v => v.getD false)
    (.pop .input (fun _ _ => none) (save true (save false (tick (jump 1)))))
    (save false (jump 2))),
  groupCode 64,
  .pop .saved (fun _ x => x) (.branch Option.isSome
    (.push .input (fun v => v.getD false) (jump 3)) .halt)]

abbrev machine : FinTM2 where
  K := Stack
  k₀ := .input
  k₁ := .base
  Γ := fun _ => Bool
  Γk₀Fin := inferInstance
  Λ := Fin 4
  main := 0
  σ := Option Bool
  initialState := none
  m := code

private theorem groupSize (n : ℕ) : statementSize machine (readGroup n) = 5*n+2 := by
  induction n with
  | zero => rfl
  | succ n ih => change 1+(1+(1+statementSize machine (readGroup n))+2) = _; omega

theorem control : controlSize machine = 366 := by
  have stackCount : Nat.card Stack = 3 := by rw [Nat.card_eq_fintype_card]; decide
  simp [controlSize, machine, Nat.card_eq_fintype_card] at stackCount ⊢
  have price := groupSize 64
  simp [machine, code, groupCode, tick, save, jump] at price
  simp [Fin.sum_univ_succ, code, groupCode, tick, save, jump, statementSize, stackCount]
  omega

private def memory (input saved : List Bool) (base : ℕ) : Stack → List Bool
  | .input => input | .saved => saved | .base => List.replicate base false

private def state (l : Option (Fin 4)) (input saved : List Bool) (base : ℕ) : machine.Cfg :=
  ⟨l,none,memory input saved base⟩

private theorem putInput (i s n xs) : Function.update (memory i s n) .input xs = memory xs s n := by
  funext k; cases k <;> rfl

private theorem putSaved (i s n xs) : Function.update (memory i s n) .saved xs = memory i xs n := by
  funext k; cases k <;> rfl

private theorem addTick (i s n) :
    Function.update (memory i s n) .base (false :: List.replicate n false) = memory i s (n+1) := by
  funext k; cases k <;> rfl

private theorem unary (u : ℕ) (payload saved : List Bool) (base : ℕ) :
    Runs machine (state (some 1) (unaryArgument u payload) saved base)
      (state (some 2) payload ((unaryArgument u []).reverse ++ saved) (base+u)) (u+1) := by
  induction u generalizing saved base with
  | zero =>
    apply runs_step
    change some (TM2.stepAux (code 1) _ _) = _
    simp [code, save, jump, TM2.stepAux, unaryArgument, state, memory, putInput, putSaved]
    rfl
  | succ n ih =>
    have step : Runs machine (state (some 1) (unaryArgument (n+1) payload) saved base)
        (state (some 1) (unaryArgument n payload) (false :: true :: saved) (base+1)) 1 := by
      apply runs_step
      change some (TM2.stepAux (code 1) _ _) = _
      simp [code, tick, save, jump, TM2.stepAux, unaryArgument, state, memory, putInput, putSaved, addTick]
      rfl
    simpa [unaryArgument, List.append_assoc, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using
      runs_join step (ih (false :: true :: saved) (base+1))

private theorem group (n : ℕ) (xs saved : List Bool) (base : ℕ) (v : Option Bool) :
    TM2.stepAux (readGroup n) v (memory xs saved base) =
      state (some 2) (xs.drop n) ((xs.take n).reverse ++ saved) base := by
  induction n generalizing xs saved v with
  | zero => rfl
  | succ n ih =>
    cases xs with
    | nil =>
      simp [readGroup, jump, TM2.stepAux, state, memory, putInput]
    | cons b xs =>
      simpa [readGroup, TM2.stepAux, state, memory, putInput, putSaved, List.append_assoc] using
        ih xs (b::saved) (some b)

private theorem group_start (n : ℕ) (b : Bool) (bs saved : List Bool) (base : ℕ) :
    TM2.stepAux (groupCode n) none (memory (b::bs) saved base) =
      state (some 2) ((b::bs).drop n) (((b::bs).take n).reverse ++ saved) (base+1) := by
  simpa [groupCode, tick, TM2.stepAux, memory, addTick] using group n (b::bs) saved (base+1) (some b)

private theorem words (xs saved : List Bool) (base : ℕ) :
    Runs machine (state (some 2) xs saved base)
      (state (some 3) [] (xs.reverse ++ saved) (base+(xs.length+63)/64)) ((xs.length+63)/64+1) := by
  cases xs with
  | nil =>
    apply runs_step
    rfl
  | cons b bs =>
    let xs := b :: bs
    have step : Runs machine (state (some 2) xs saved base)
        (state (some 2) (xs.drop 64) ((xs.take 64).reverse ++ saved) (base+1)) 1 := by
      apply runs_step
      exact congrArg some (group_start 64 b bs saved base)
    have rest := words (xs.drop 64) ((xs.take 64).reverse ++ saved) (base+1)
    have rev : (xs.drop 64).reverse ++ (xs.take 64).reverse = xs.reverse := by rw [← List.reverse_append, List.take_append_drop]
    have count : ((xs.drop 64).length+63)/64 + 1 = (xs.length+63)/64 := by
      rw [List.length_drop]; have : 0 < xs.length := by simp [xs]
      omega
    have finish := runs_join step rest
    rw [← List.append_assoc, rev] at finish
    rw [show base + 1 + ((xs.drop 64).length+63)/64 = base + (xs.length+63)/64 by omega,
      show 1 + (((xs.drop 64).length+63)/64+1) = (xs.length+63)/64+1 by omega] at finish
    exact finish
termination_by xs.length
decreasing_by simp [List.length_drop]

private theorem restore (s input : List Bool) (base : ℕ) :
    Runs machine (state (some 3) input s base) (state none (s.reverse ++ input) [] base) (s.length+1) := by
  induction s generalizing input with
  | nil =>
    apply runs_step
    change some (TM2.stepAux (code 3) _ _) = _
    simp [code, TM2.stepAux, state, memory, putSaved]
    rfl
  | cons b s ih =>
    have step : Runs machine (state (some 3) input (b::s) base) (state (some 3) (b::input) s base) 1 := by
      apply runs_step
      change some (TM2.stepAux (code 3) _ _) = _
      simp [code, jump, TM2.stepAux, state, memory, putSaved, putInput]
      rfl
    simpa [List.append_assoc, Nat.add_comm 1] using runs_join step (ih (b::input))

def ready (input : List Bool) (base : ℕ) := state none input [] base

theorem load (u : ℕ) (payload : List Bool) :
    let input := reductionInput u payload
    Runs machine (initList machine input) (ready input (widthBase u payload))
      (input.length + u + (payload.length+63)/64 + 4) := by
  let input := reductionInput u payload
  have init : initList machine input = state (some 0) input [] 0 := by
    unfold initList state
    congr 1
    funext k; cases k <;> rfl
  have first : Runs machine (state (some 0) input [] 0)
      (state (some 1) (unaryArgument u payload) [true] 2) 1 := by
    apply runs_step
    change some (TM2.stepAux (code 0) _ _) = _
    simp [input, reductionInput, code, tick, save, jump, TM2.stepAux, state, memory, putInput, putSaved]
    congr 2
    funext k; cases k <;> rfl
  have append (n : ℕ) : unaryArgument n [] ++ payload = unaryArgument n payload := by
    induction n with
    | zero => rfl
    | succ n ih => simp [unaryArgument, ih]
  have rev : payload.reverse ++ ((unaryArgument u []).reverse ++ [true]) = input.reverse := by
    simp [input, reductionInput, ← append u, List.reverse_append, List.append_assoc]
  have w := words payload ((unaryArgument u []).reverse ++ [true]) (2+u)
  rw [rev] at w
  have last := restore input.reverse [] (2+u+(payload.length+63)/64)
  have all := runs_join (runs_join (runs_join first (unary u payload [true] 2)) w) last
  change Runs machine (initList machine input) _ _
  rw [init]
  simp only [List.reverse_reverse, List.append_nil, List.length_reverse] at all
  rw [show 2+u+(payload.length+63)/64 = widthBase u payload by unfold widthBase; omega,
    show 1+(u+1)+((payload.length+63)/64+1)+(input.length+1) = input.length+u+(payload.length+63)/64+4 by omega] at all
  exact all

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthBase
