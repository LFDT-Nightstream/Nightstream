import ProtogaLattice.Implementation.Transcript.Keccak.Machine.RoundMachine
import ProtogaLattice.Implementation.Machines.Bytecode.ByteSubroutine

/-!
# Finite byte machine for the SHAKE128 permutation

The machine runs the 24 round constants from `Keccak.roundConstants` in order.
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeccakMachine

open ByteProgram Protocols.IVC Turing

abbrev PermLabel := Fin 25

def roundConst (n : ℕ) := Keccak.roundConstants[23-n]!

def roundCall (l next : PermLabel) : ByteSubroutine.Call (StackId 200) Unit UInt8
    (StackId 200) PermLabel UInt8 where
  stack := id
  localStack := some
  local_iff := by simp
  label := fun _ => l
  resume := next
  state := id
  localState := id
  local_state := fun _ => rfl

def permutation : FinTM2 where
  K := StackId 200
  k₀ := io
  k₁ := io
  Γ _ := UInt8
  Λ := PermLabel
  main := 24
  σ := UInt8
  initialState := 0
  m l :=
    match h : l.val with
    | 0 => .halt
    | n+1 => (roundCall l ⟨n,by omega⟩).code ((machine (roundProgram (roundConst n))).m ())

def stage (l : PermLabel) (bytes : List UInt8) : permutation.Cfg :=
  ⟨some l,(0 : UInt8),(initList permutation bytes).stk⟩

theorem permutation_step (n : ℕ) (hn : n < 24) (a : Array UInt64) (tail : List UInt8) :
    permutation.step (stage ⟨n+1,by omega⟩ (Keccak.rateBytes 200 a ++ tail)) =
      some (stage ⟨n,by omega⟩ (Keccak.rateBytes 200 (Keccak.keccakRound a (roundConst n)) ++ tail)) := by
  let l : PermLabel := ⟨n+1,by omega⟩
  let next : PermLabel := ⟨n,by omega⟩
  let c := roundCall l next
  let es := roundProgram (roundConst n)
  let input := Keccak.rateBytes 200 a ++ tail
  let output := Keccak.rateBytes 200 (Keccak.keccakRound a (roundConst n)) ++ tail
  have bytes : es.map (eval (stateReg a)) = Keccak.rateBytes 200 (Keccak.keccakRound a (roundConst n)) := by
    dsimp only [es]
    rw [roundProgram,List.map_ofFn,← stateBytes]
    exact congrArg List.ofFn (funext (round_correct a _))
  have result := steps es (stateReg a) tail
  rw [stateBytes,bytes] at result
  have endAt : c.config (fun _ => []) (haltList (machine es) output) = stage next output := rfl
  have linked : permutation.m l = c.code ((machine es).m ()) := rfl
  change some (TM2.stepAux (permutation.m l) (0 : UInt8) _) = some (stage next output)
  rw [linked,← endAt]
  apply congrArg some
  change TM2.stepAux _ (c.state 0) (c.memory (fun _ => []) (initList (machine es) input).stk) = _
  apply Eq.trans (c.step_statement (fun _ => []) ((machine es).m ()) 0 (initList (machine es) input).stk)
  exact congrArg (c.config (fun _ => [])) (Option.some.inj result)

def remaining : ℕ → Array UInt64 → Array UInt64
  | 0, a => a
  | n+1, a => remaining n (Keccak.keccakRound a (roundConst n))

theorem remaining_fold (n : ℕ) (a : Array UInt64) :
    remaining n a = ((List.range n).reverse.map roundConst).foldl Keccak.keccakRound a := by
  induction n generalizing a with
  | zero => rfl
  | succ n ih => rw [remaining,ih,List.range_succ,List.reverse_append]; rfl

theorem remaining_full (a : Array UInt64) : remaining 24 a = Keccak.keccakF a := by
  have constants : (List.range 24).reverse.map roundConst = Keccak.roundConstants.toList := by decide
  rw [remaining_fold,constants,Array.foldl_toList,Keccak.keccakF]

theorem permutation_run (n : ℕ) (hn : n ≤ 24) (a : Array UInt64) (tail : List UInt8) :
    (flip bind permutation.step)^[n+1] (some (stage ⟨n,by omega⟩ (Keccak.rateBytes 200 a ++ tail))) =
      some (haltList permutation (Keccak.rateBytes 200 (remaining n a) ++ tail)) := by
  induction n generalizing a with
  | zero => rfl
  | succ n ih =>
    rw [Function.iterate_succ_apply]
    change (flip bind permutation.step)^[n+1]
      (permutation.step (stage ⟨n+1,by omega⟩ (Keccak.rateBytes 200 a ++ tail))) = _
    rw [permutation_step n (by omega)]
    exact ih (by omega) _

theorem call_nodes (l next : PermLabel) (rc : UInt64) (s : Code 200) :
    statementSize permutation ((roundCall l next).code s) = statementSize (machine (roundProgram rc)) s := by
  induction s with
  | pop _ _ _ ih | peek _ _ _ ih | push _ _ _ ih | load _ _ ih => exact congrArg (1 + ·) ih
  | branch _ _ _ left right =>
    change 1 + _ + _ = 1 + _ + _
    rw [left,right]
  | halt | goto => rfl

theorem round_code_bound (rc : UInt64) :
    statementSize (machine (roundProgram rc)) ((machine (roundProgram rc)).m ()) ≤ 110773 := by
  have bound := round_cost rc
  let m := machine (roundProgram rc)
  let count := statementSize m (m.m ())
  have total : (∑ _ : Unit, count) = count := by simp
  change Nat.card UInt8 + Nat.card Unit + Nat.card (StackId 200) +
    (∑ _ : StackId 200, Nat.card UInt8) + (∑ _ : Unit, count) ≤ 110773 at bound
  rw [total] at bound
  exact (Nat.le_add_left count _).trans bound

set_option maxRecDepth 20000 in
theorem permutation_cost : controlSize permutation ≤ 2821520 := by
  have per (l : PermLabel) : statementSize permutation (permutation.m l) ≤ 110773 := by
    change statementSize permutation (match h' : l.val with
      | 0 => .halt
      | i+1 => (roundCall l ⟨i,by omega⟩).code ((machine (roundProgram (roundConst i))).m ())) ≤ _
    split
    · exact (show 1 ≤ 110773 by decide)
    · rename_i i hi
      exact (call_nodes l ⟨i,by omega⟩ (roundConst i) _).le.trans (round_code_bound _)
  have sum := Finset.sum_le_sum (s := (Finset.univ : Finset PermLabel)) (fun l _ => per l)
  simp only [Finset.sum_const,Finset.card_univ,Fintype.card_fin] at sum
  change Nat.card UInt8 + Nat.card (Fin 25) + Nat.card (StackId 200) + (∑ _ : StackId 200, Nat.card UInt8) +
    (∑ l : PermLabel, statementSize permutation (permutation.m l)) ≤ _
  have card : Fintype.card UInt8 = 256 := by
    simpa using (Fintype.card_congr (Equiv.ofBijective UInt8.toFin ⟨fun _ _ => UInt8.toFin_inj.mp, fun v => ⟨UInt8.ofFin v,rfl⟩⟩))
  simp only [Nat.card_eq_fintype_card,StackId,Fintype.card_sum,Fintype.card_bool,Fintype.card_fin,
    Finset.sum_const,Finset.card_univ,card]
  exact Nat.add_le_add_left sum _

theorem permutation_time :
    computesWithin 2821520
      (fun p : Array UInt64 × List UInt8 => Keccak.rateBytes 200 p.1 ++ p.2)
      (fun p => Keccak.rateBytes 200 (Keccak.keccakF p.1) ++ p.2) (fun _ => 25) := by
  refine ⟨⟨permutation,Equiv.refl _,Equiv.refl _⟩,fun _ => (inferInstance : Finite UInt8),permutation_cost,fun ⟨a,t⟩ =>
    ⟨{steps := 25, evals_in_steps := ?_, steps_le_m := le_rfl}⟩⟩
  have h := permutation_run 24 (by omega) a t
  rw [remaining_full] at h
  change (flip bind permutation.step)^[25]
    (some (initList permutation ((Keccak.rateBytes 200 a ++ t).map (id : UInt8 → UInt8)))) =
    some (haltList permutation ((Keccak.rateBytes 200 (Keccak.keccakF a) ++ t).map (id : UInt8 → UInt8)))
  erw [List.map_id,List.map_id]
  exact h

end ProtogaLattice.Exec.IVC.LaneCost.KeccakMachine
