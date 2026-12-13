import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaProgram

/-! # Index work in a selected log and the stopped sequence of edited gamma probes -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointPermutation
  CheckpointBlockExposure CheckpointBlockWork
open CheckpointBlockChosen (World Producer checkedProgram escape)
open CheckpointPairOracle (of_lowered lower_law)
open CheckpointInitialBlock (rawInput absorbedOps)
open RoK.PermQuery (answer)
open RoK.SelectedCheckpoint
open Lazy
open CheckpointFullOutput (Hist blockCodec)
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

open CheckpointGamma (E)
open CheckpointInitialWalk (path FreshProfile)
open RoK (OracleComp)
open scoped Classical

theorem replay_length {α : Type} (x : Block) (p : World) (g : E)
    (D : OracleComp Block Block α) :
    ((replay (path p x) g D).trace p).length = (D.trace (edit x p g)).length := by
  induction D with
  | pure => rfl
  | query t k ih => exact congrArg Nat.succ (ih (edit x p g t))

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
local notation "P" => forward (checkedProgram a seed A)
local notation "B" => CheckpointPairOracle.lower P
variable (p : World)
local notation "history" => RoK.OracleComp.trace B p

noncomputable def indexWork :=
  (indexed a seed ((CheckpointReplayCache.record B).run p)).2

theorem index_work :
    indexWork a seed A p ≤ 5388 * ((selection a seed A).trace p).length := by
  rw [selection,OracleComp.trace_map,indexWork,(CheckpointReplayCache.recorded p B).1,
    (CheckpointReplayCache.recorded p B).2]
  exact indexed_cost a seed _

theorem index_budget (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) :
    indexWork a seed A p ≤ 5388 * N :=
  (index_work a seed A p).trans (Nat.mul_le_mul_left _ (trace_bound p (selection_bound a seed A N budget)))

variable (k : VisitKey)
local notation "test" => probe a seed A k (path p (Prod.fst k))

theorem probe_index (g : E) :
    indexWork a seed A (edit k.1 p g) ≤ 5388 * (((test) g).trace p).length := by
  rw [probe,OracleComp.trace_map,replay_length]
  exact index_work a seed A _

noncomputable def scanWork : (n : ℕ) → Retry.Tape E n → ℕ
  | 0,_ => 0
  | n+1,(g,t) => indexWork a seed A (edit k.1 p g) +
    if ((test) g).run p then 0 else scanWork n t

theorem scan_index (n : ℕ) (t : Retry.Tape E n) :
    scanWork a seed A p k n t ≤ 5388 * ((scan (test) n t).trace p).length := by
  induction n with
  | zero => exact Nat.zero_le _
  | succ n ih =>
    obtain ⟨g,t⟩ := t
    rw [scanWork,scan,OracleComp.trace_bind,List.length_append,Nat.mul_add]
    apply Nat.add_le_add (probe_index a seed A p k g)
    split
    · exact Nat.zero_le _
    · rw [OracleComp.trace_map]
      exact ih t

variable (n : ℕ) (t : Retry.Tape E n)

noncomputable def programWork :=
  indexWork a seed A p +
    match (selection a seed A).run p with
    | none => 0
    | some j =>
      if FreshProfile j.2 j.1 (fun i => (path p j.1 i).2) then scanWork a seed A p j n t else 0

theorem program_index :
    programWork a seed A p n t ≤ 5388 * ((program a seed A n t).trace p).length := by
  rw [programWork,program,OracleComp.trace_bind,List.length_append,Nat.mul_add]
  apply Nat.add_le_add (index_work a seed A p)
  cases (selection a seed A).run p with
  | none => exact Nat.zero_le _
  | some j =>
    simp only [OracleComp.trace_bind,List.length_append,setup_run,resume,Nat.mul_add]
    split
    · rw [OracleComp.trace_map]
      exact (scan_index a seed A p j n t).trans (Nat.le_add_left _ _)
    · exact Nat.zero_le _

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
