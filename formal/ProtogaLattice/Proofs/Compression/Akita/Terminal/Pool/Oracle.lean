import ProtogaLattice.Proofs.Compression.Akita.Terminal.Checkpoint.Search

/-!
# Checking the terminal challenge tuple through the same oracle as the prover
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPoolOracle

open AkitaTerminalPool AkitaTerminalPoolFields AkitaTerminalPoolOrbit AkitaTerminalPoolUniform AkitaTerminalPoolGrinding
  AkitaTerminalPoolReplay AkitaTerminalPoolSimulation AkitaTerminalCheckpointSearch RoK RoK.PermutationWalk

abbrev Claim := State × Vector AkitaTerminalCheck.Ring 5
abbrev Report := Option Claim

def readStates (rows : List State) : Report → Report
  | none => none
  | some (x,expected) =>
    let bytes := rows.flatMap fun s => List.ofFn s.1
    if checkBytes bytes.head? ((bytes.drop 8).take 5112) = some expected then some (x,expected) else none

def readClaim : Report → OracleRun Report
  | none => .pure none
  | some c => collect (fun states => .pure (readStates states (some c))) [] c.1 38

def checked {α : Type*} (a : OracleRun α) (report : α → Report) : OracleRun Report := a.bind fun file => readClaim (report file)

def key (r : Report) : Option State := r.map Prod.fst

theorem collect_budget {S α : Type*} (k : List S → OracleComp (PermQuery S) S α) (Q : ℕ)
    (limit : ∀ s, (k s).QueryBound Q) (past : List S) (x : S) (n : ℕ) :
    (collect k past x n).QueryBound (n+Q) := by
  induction n generalizing past x with
  | zero => simpa [collect] using limit past.reverse
  | succ n ih => rw [Nat.succ_add]; exact .query fun y => ih _ y

theorem budget {α : Type*} (a : OracleRun α) (report : α → Report) (Q : ℕ) (bounded : a.QueryBound Q) :
    (checked a report).QueryBound (Q+38) := by
  apply bounded.bind (OracleComp.Ensures.of_forall (fun _ => trivial) _)
  intro file _
  cases picked : report file with
  | none => exact .pure _ _
  | some c => exact collect_budget _ 0 (fun s => .pure _ _) _ _ 38

theorem want (c : Claim) (p : World) :
    (readClaim (some c)).run (PermQuery.answer p) =
      if reader p (fun s => List.ofFn s.1) c.1 = some c.2 then some c else none := by
  rw [← output_count,readClaim,collect_count]
  simp only [List.reverse_nil,List.nil_append,OracleComp.runCount,Prod.map_fst,id_eq]
  cases c; rfl

theorem authenticated {α : Type*} (a : OracleRun α) (report : α → Report) (p : World) (c : Claim) :
    (checked a report).run (PermQuery.answer p) = some c ↔ report (a.run (PermQuery.answer p)) = some c ∧
      reader p (fun s => List.ofFn s.1) c.1 = some c.2 := by
  rw [checked,OracleComp.run_bind]
  cases value : report (a.run (PermQuery.answer p)) with
  | none => exact ⟨(fun eqn => nomatch eqn),(fun h => nomatch h.1)⟩
  | some v =>
    rw [want]
    split
    next yes => simp only [Option.some.injEq]; exact ⟨fun eqn => ⟨eqn,eqn ▸ yes⟩,And.left⟩
    next no =>
      refine ⟨(fun eqn => nomatch eqn),?_⟩
      rintro ⟨eqn,coins⟩
      cases Option.some.inj eqn
      exact (no coins).elim

theorem touched {α : Type*} (a : OracleRun α) (report : α → Report) (p : World) (c : Claim)
    (valid : (checked a report).run (PermQuery.answer p) = some c) :
    (SelectedCheckpoint.First c.1 (checked a report) p).isSome = true := by
  have eqn := ((authenticated a report p c).mp valid).1
  rw [checked,SelectedCheckpoint.first_bind,eqn]
  have first : SelectedCheckpoint.First c.1 (readClaim (some c)) p = some true := by
    change (if c.1=c.1 then some true else _) = some true
    simp
  rw [first]
  cases SelectedCheckpoint.First c.1 a p <;> rfl

theorem good_reads (p : World) (x : State) (v : Vector AkitaTerminalCheck.Ring 5)
    (coins : reader p (fun s => List.ofFn s.1) x = some v) :
    workPasses (work (tape p x)) ∧ (group.decodePool AkitaTerminalPool.count (message (tape p x)).toList).isSome = true := by
  rw [ideal] at coins
  split at coins
  next pass => exact ⟨pass,Option.isSome_of_eq_some (Option.map_eq_some_iff.mp coins).choose_spec.1⟩
  next => exact nomatch coins

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPoolOracle
