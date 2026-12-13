import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RandomWitness
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReportSize

/-! # Recover the two verified rows from forward queries and give digest disagreement priority -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointPermutation CheckpointBlockExposure
  CheckpointBlockWork
open CheckpointBlockChosen (World Producer checkedProgram escape)
open CheckpointPairOracle (lower_law of_lowered)
open CheckpointReplayCache (record record_bound)
open CheckpointGamma (E)
open CheckpointInitialBlock (rawInput)
open RoK (OracleComp)
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
local notation "P" => forward (checkedProgram a seed A)
local notation "B" => CheckpointPairOracle.lower P

def prioritize (r z : Submission a seed) (e : ReturnProof a seed) : ReturnProof a seed :=
  if laneAccBytes r.1.running = laneAccBytes z.1.running then e else .inr (r.1,z.1)

noncomputable def observed :=
  (fun out => (out.1,selected a seed A (Lazy.extend out.2))) <$> record B

theorem observed_run (p : World) :
    (observed a seed A).run p = (result A (environment a seed p),selected a seed A p) := by
  rw [← selection_run,observed,selection,OracleComp.run_map,OracleComp.run_map,
    (CheckpointReplayCache.recorded p B).1]
  exact Prod.ext ((lower_law p (of_lowered _)).1.trans (forward_result a seed A p)) rfl

variable (g : E) (e : ReturnProof a seed)

noncomputable def confirm : OracleComp Block Block (Option (ReturnProof a seed)) :=
  (observed a seed A).bind fun
    | (some r,some k) => (setup k.1).bind fun cache =>
      (fun out => out.map fun z => prioritize a seed r z e) <$> replay cache g B
    | _ => .pure none

attribute [local irreducible] result observed prioritize

theorem confirm_run (p : World) (r z : Submission a seed)
    (hit : result A (environment a seed p) = some r) (clean : ¬escape a seed A p)
    (other : result A (environment a seed (edit (rawInput a seed r.1 p) p g)) = some z) :
    (confirm a seed A g e).run p = some (prioritize a seed r z e) := by
  have sel := (select_iff a seed A p _).mpr ⟨r,hit,clean,rfl⟩
  rw [confirm,OracleComp.run_bind,observed_run,hit,sel]
  let x := rawInput a seed r.1 p
  have eq : (B).run (edit x p g) = some z :=
    (lower_law _ (of_lowered _)).1.trans ((forward_result a seed A _).trans other)
  simp only [visitKey,OracleComp.run_bind,setup_run,OracleComp.run_map,replay_run]
  rw [eq]
  rfl

theorem confirm_queries (p : World) (N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) :
    ((confirm a seed A g e).trace p).length ≤ N + (6 + N) := by
  have bound : (B).QueryBound N := (mixed_bound a seed _ N budget).mapQuery (Sum.elim id id)
  have obs : (observed a seed A).QueryBound N := by
    rw [observed]
    exact (record_bound bound).map
  rw [confirm,OracleComp.trace_bind,List.length_append]
  refine Nat.add_le_add (trace_bound p obs) ?_
  rcases (observed a seed A).run p with ⟨_|r,_|k⟩ <;> try exact Nat.zero_le _
  simp only [OracleComp.trace_bind,List.length_append,OracleComp.trace_map]
  exact Nat.add_le_add (trace_bound p (setup_bound _)) (trace_bound p (replay_bound _ _ bound))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
