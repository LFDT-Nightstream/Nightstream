import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.PaperCall
import ProtogaLattice.Implementation.Machines.Bytecode.TypedControl

/-! # Preparing a Paper 2 solver invocation from its query tape and random pool -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleQueryDispatch

open Turing Protocols.IVC TypedSubroutine Params.ModuleSISWire KeyOraclePaperCall
open BytePipeline.BlockMap (Runs runs_join runs_step)

inductive Stack | right | pool | scratch | solver deriving DecidableEq
instance : Fintype Stack := ⟨{.right,.pool,.scratch,.solver}, by intro k; cases k <;> decide⟩

private abbrev Label (bits : ℕ) := (SolverCoins.machine bits).Λ ⊕ Option Bool
private abbrev Γ := fun _ : Stack => Option Bool
private def coins (bits : ℕ) : Call SolverCoins.Stack Γ (SolverCoins.machine bits).Λ (Option Bool) (Label bits) (Option Bool) where
  stack | .pool => .pool | .reversed => .scratch | .solver => .solver
  label := .inl
  resume := .inr (some false)
  state := id
  localState := id
  local_state _ := rfl

private def query (bits : ℕ) : Call QueryHandoff.Stack Γ Bool (Option Bool) (Label bits) (Option Bool) where
  stack | .right => .right | .reversed => .scratch | .solver => .solver
  label := .inr ∘ some
  resume := .inr none
  state := id
  localState := id
  local_state _ := rfl

private def code (bits : ℕ) : Label bits → TM2.Stmt Γ (Label bits) (Option Bool)
  | .inl l => (coins bits).code ((SolverCoins.machine bits).m l)
  | .inr (some l) => (query bits).code (QueryHandoff.machine.m l)
  | .inr none => .halt

abbrev machine (bits : ℕ) : FinTM2 where
  K := Stack
  k₀ := .right
  k₁ := .solver
  Γ := Γ
  Γk₀Fin := inferInstance
  Λ := Label bits
  main := .inl (SolverCoins.machine bits).main
  σ := Option Bool
  initialState := none
  m := code bits

theorem control (bits : ℕ) : controlSize (machine bits) = 4*bits+43 := by
  let A := SolverCoins.machine bits
  let B := QueryHandoff.machine
  have left (l : A.Λ) : statementSize (machine bits) (code bits (.inl l)) = statementSize A (A.m l) :=
    (nodes_eq _ _).trans (((coins bits).nodes_code _).trans (nodes_eq A _).symm)
  have right (l : Bool) : statementSize (machine bits) (code bits (.inr (some l))) = statementSize B (B.m l) :=
    (nodes_eq _ _).trans (((query bits).nodes_code _).trans (nodes_eq B _).symm)
  have ac : Fintype.card SolverCoins.Stack = 3 := by decide
  have bc : Fintype.card QueryHandoff.Stack = 3 := by decide
  have dc : Fintype.card Stack = 4 := by decide
  have a := SolverCoins.control bits
  have b := QueryHandoff.control
  change _ + (∑ l : A.Λ, statementSize A (A.m l)) = 4*bits+25 at a
  change _ + (∑ l : B.Λ, statementSize B (B.m l)) = 27 at b
  have ca : 3+Nat.card A.Λ+12 + (∑ l : A.Λ, statementSize A (A.m l)) = 4*bits+25 := by
    simpa [A,SolverCoins.machine,Nat.card_eq_fintype_card,ac,Nat.add_assoc] using a
  have cb : 17 + (∑ l : Bool, statementSize B (B.m l)) = 27 := by
    simpa [B,QueryHandoff.machine,Nat.card_eq_fintype_card,bc] using b
  have overhead : Nat.card (machine bits).σ + Nat.card (machine bits).Λ + Nat.card (machine bits).K +
      (∑ k : (machine bits).K, Nat.card ((machine bits).Γ k)) = 22+Nat.card A.Λ := by
    simp [machine,A,Label,Γ,Nat.card_eq_fintype_card,dc,Nat.add_assoc,Nat.add_comm,Nat.add_left_comm]
  unfold controlSize
  rw [overhead]
  change 22+Nat.card A.Λ + (∑ l : Label bits, statementSize (machine bits) (code bits l)) = _
  rw [Fintype.sum_sum_type,Fintype.sum_option]
  simp only [left,right]
  have halt : statementSize (machine bits) (code bits (.inr none)) = 1 := rfl
  rw [halt]
  clear a b overhead
  have small : (∑ l : Bool, statementSize B (B.m l)) = 10 := by omega
  rw [small]
  change 22+Nat.card A.Λ + ((∑ l : A.Λ, statementSize A (A.m l)) + (1+10)) = _
  calc
    _ = (3+Nat.card A.Λ+12 + ∑ l : A.Λ, statementSize A (A.m l)) + 18 := by omega
    _ = _ := by rw [ca]

private def coinMemory (bits : ℕ) (right : List (Option Bool)) : (coins bits).Memory where
  extend m | .right => right | .pool => m .pool | .scratch => m .reversed | .solver => m .solver
  stack_eq _ k := by cases k <;> rfl
  update_eq m k w := by funext j; cases k <;> cases j <;> rfl

private def queryMemory (bits : ℕ) (pool : List Bool) : (query bits).Memory where
  extend m | .right => m .right | .pool => pool.map some | .scratch => m .reversed | .solver => m .solver
  stack_eq _ k := by cases k <;> rfl
  update_eq m k w := by funext j; cases k <;> cases j <;> rfl

def start (bits : ℕ) (right : List (Option Bool)) (pool : List Bool) : (machine bits).Cfg :=
  (coins bits).config (coinMemory bits right) (SolverCoins.start bits pool)

def ready (bits : ℕ) (suffix : List (Option Bool)) (pool : List Bool) (input : List (Option Bool)) : (machine bits).Cfg :=
  ⟨none,none,fun k => match k with
    | .right => suffix | .pool => pool.map some | .scratch => [] | .solver => input⟩

theorem prepare (bits : ℕ) (right : List (Option Bool)) (pool : List Bool) (enough : bits ≤ pool.length) :
    let s := queryStackPrefix right
    let block := List.ofFn (solverCoinBlock bits pool)
    Runs (machine bits) (start bits right pool)
      (ready bits ((right.dropWhile Option.isSome).tail) (pool.drop bits) (machineInput s block))
      (2*bits+2+queryTransferSteps s+1) := by
  let block := List.ofFn (solverCoinBlock bits pool)
  have a := (coins bits).run (coinMemory bits right) (SolverCoins.machine bits).m (code bits) (fun _ => rfl)
    _ (SolverCoins.prepare_pool bits pool enough)
  have b := (query bits).run (queryMemory bits (pool.drop bits)) QueryHandoff.machine.m (code bits) (fun _ => rfl)
    _ (QueryHandoff.fromRight right block)
  have join : (coins bits).config (coinMemory bits right) (SolverCoins.ready bits (pool.drop bits) block) =
      (query bits).config (queryMemory bits (pool.drop bits)) (QueryHandoff.start right block) := by
    unfold Call.config
    congr 1
  have last : Runs (machine bits) ((query bits).config (queryMemory bits (pool.drop bits))
      (QueryHandoff.ready ((right.dropWhile Option.isSome).tail) (queryStackPrefix right) block))
      (ready bits ((right.dropWhile Option.isSome).tail) (pool.drop bits) (machineInput (queryStackPrefix right) block)) 1 := by
    apply runs_step
    change some (⟨none,none,_⟩ : (machine bits).Cfg) = some ⟨none,none,_⟩
    congr 2
    funext k; cases k <;> rfl
  change Runs (machine bits) _ _ _ at a b
  rw [join] at a
  exact runs_join (runs_join a b) last

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleQueryDispatch
