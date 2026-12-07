import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WidthBase
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WidthPower
import ProtogaLattice.Implementation.Machines.Bytecode.TypedControl

/-! # Initializing the reply-width stack from the Paper 2 reduction input -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthLoader

open Turing Protocols.IVC TypedSubroutine Params.ModuleSISWire
open BytePipeline.BlockMap (Runs runs_join runs_step)

inductive Stack | input | saved | base | width | product | exponent deriving DecidableEq
instance : Fintype Stack := ⟨{.input,.saved,.base,.width,.product,.exponent}, by intro k; cases k <;> decide⟩

private abbrev Label := Fin 4 ⊕ Option (Fin 6)
private abbrev Γ := fun _ : Stack => Bool
private def baseCall : Call KeyOracleWidthBase.Stack Γ (Fin 4) (Option Bool) Label (Option Bool) where
  stack | .input => .input | .saved => .saved | .base => .base
  label := .inl
  resume := .inr (some 0)
  state := id
  localState := id
  local_state _ := rfl

private def powerCall : Call KeyOracleWidthPower.Stack Γ (Fin 6) Bool Label (Option Bool) where
  stack | .base => .base | .saved => .saved | .width => .width | .product => .product | .exponent => .exponent
  label := .inr ∘ some
  resume := .inr none
  state b := if b then some true else none
  localState v := v.getD false
  local_state b := by cases b <;> rfl

private def code (e : ℕ) : Label → TM2.Stmt Γ Label (Option Bool)
  | .inl l => baseCall.code (KeyOracleWidthBase.machine.m l)
  | .inr (some l) => powerCall.code ((KeyOracleWidthPower.machine e).m l)
  | .inr none => .halt

abbrev machine (e : ℕ) : FinTM2 where
  K := Stack
  k₀ := .input
  k₁ := .width
  Γ := Γ
  Γk₀Fin := inferInstance
  Λ := Label
  main := .inl 0
  σ := Option Bool
  initialState := none
  m := code e

theorem control (e : ℕ) : controlSize (machine e) = e+483 := by
  let B := KeyOracleWidthBase.machine
  let P := KeyOracleWidthPower.machine e
  have left (l : Fin 4) : statementSize (machine e) (code e (.inl l)) = statementSize B (B.m l) :=
    (nodes_eq _ _).trans ((baseCall.nodes_code _).trans (nodes_eq B _).symm)
  have right (l : Fin 6) : statementSize (machine e) (code e (.inr (some l))) = statementSize P (P.m l) :=
    (nodes_eq _ _).trans ((powerCall.nodes_code _).trans (nodes_eq P _).symm)
  have bs : Fintype.card KeyOracleWidthBase.Stack = 3 := by decide
  have ps : Fintype.card KeyOracleWidthPower.Stack = 5 := by decide
  have ks : Fintype.card Stack = 6 := by decide
  have a : controlSize B = 366 := KeyOracleWidthBase.control
  have z : controlSize P = e+123 := KeyOracleWidthPower.control e
  have overhead : Nat.card (machine e).σ + Nat.card (machine e).Λ + Nat.card (machine e).K +
      (∑ k : (machine e).K, Nat.card ((machine e).Γ k)) = 32 := by
    simp [machine, Label, Γ, Nat.card_eq_fintype_card, ks]
  unfold controlSize
  rw [overhead]
  change 3+11+6+12 + (∑ l : Label, statementSize (machine e) (code e l)) = e+483
  rw [Fintype.sum_sum_type, Fintype.sum_option]
  simp only [left, right]
  have stop : statementSize (machine e) (code e (.inr none)) = 1 := rfl
  rw [stop]
  change _ + (∑ l : Fin 4, statementSize B (B.m l)) = 366 at a
  change _ + (∑ l : Fin 6, statementSize P (P.m l)) = e+123 at z
  have bc : 16 + (∑ l : Fin 4, statementSize B (B.m l)) = 366 := by
    simpa [B, controlSize, KeyOracleWidthBase.machine, Nat.card_eq_fintype_card, bs] using a
  have pc : 23 + (∑ l : Fin 6, statementSize P (P.m l)) = e+123 := by
    simpa [P, controlSize, KeyOracleWidthPower.machine, Nat.card_eq_fintype_card, ps] using z
  omega

private def baseMemory : baseCall.Memory where
  extend m
    | .input => m .input | .saved => m .saved | .base => m .base | _ => []
  stack_eq _ k := by cases k <;> rfl
  update_eq m k w := by funext j; cases k <;> cases j <;> rfl

private def powerMemory (input : List Bool) : powerCall.Memory where
  extend m
    | .input => input | .base => m .base | .saved => m .saved | .width => m .width
    | .product => m .product | .exponent => m .exponent
  stack_eq _ k := by cases k <;> rfl
  update_eq m k w := by funext j; cases k <;> cases j <;> rfl

def ready (e : ℕ) (input : List Bool) (b : ℕ) : (machine e).Cfg :=
  ⟨none, none, fun k => match k with
    | .input => input | .base => List.replicate b false
    | .width => List.replicate (64*b^e) false | _ => []⟩

def time (e u : ℕ) (payload : List Bool) :=
  (reductionInput u payload).length + u + (payload.length+63)/64 + 6 +
    KeyOracleWidthPower.loopTime (widthBase u payload) 64 e

theorem load (e u : ℕ) (payload : List Bool) :
    let input := reductionInput u payload
    Runs (machine e) (initList (machine e) input) (ready e input (widthBase u payload)) (time e u payload) := by
  let input := reductionInput u payload
  let b := widthBase u payload
  have a := baseCall.run baseMemory KeyOracleWidthBase.machine.m (code e) (fun _ => rfl)
    _ (KeyOracleWidthBase.load u payload)
  have z := powerCall.run (powerMemory input) (KeyOracleWidthPower.machine e).m (code e) (fun _ => rfl)
    _ (KeyOracleWidthPower.load e b)
  have start : baseCall.config baseMemory (initList KeyOracleWidthBase.machine input) = initList (machine e) input := by
    unfold Call.config initList
    congr 1
    funext k; cases k <;> rfl
  have middle : baseCall.config baseMemory (KeyOracleWidthBase.ready input b) =
      powerCall.config (powerMemory input) (initList (KeyOracleWidthPower.machine e) (List.replicate b false)) := by
    unfold Call.config initList
    congr 1
    funext k; cases k <;> rfl
  have stop : Runs (machine e) (powerCall.config (powerMemory input) (KeyOracleWidthPower.ready e b))
      (ready e input b) 1 := by
    apply runs_step
    change some (⟨none, none, _⟩ : (machine e).Cfg) = some (⟨none, none, _⟩ : (machine e).Cfg)
    congr 2
    funext k; cases k <;> rfl
  change Runs (machine e) _ _ _ at a z
  rw [start, middle] at a
  have all := runs_join (runs_join a z) stop
  convert all using 1
  dsimp [time, b, input]
  omega

theorem resources (e : ℕ) :
    controlSize (machine e) = e+483 ∧ ∀ (u : ℕ) (payload : List Bool),
      let input := reductionInput u payload
      let b := widthBase u payload
      Runs (machine e) (initList (machine e) input) (ready e input b) (time e u payload) ∧
      time e u payload ≤ input.length + u + (payload.length+63)/64 + 9*(64*b^e) + 3*e + 7 := by
  refine ⟨control e, fun u payload => ⟨load e u payload, ?_⟩⟩
  have base : 2 ≤ widthBase u payload := by unfold widthBase; omega
  have price := KeyOracleWidthPower.loopTime_bound _ 64 e base
  unfold time
  omega

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthLoader
