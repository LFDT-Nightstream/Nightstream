import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaScan
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaSelection

/-! # Forward permutation program for the stopped gamma retry -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer escape)
open CheckpointGamma (E)
open CheckpointPermutation (Block trace_bound)
open CheckpointInitialWalk (FreshProfile profile)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

open CheckpointInitialWalk (path)
open CheckpointInitialUniform (pack)
variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (n : ℕ) (t : Retry.Tape E n)
local notation "pick" => selected a seed A

noncomputable def probe (k : VisitKey) (cache : Fin 6 → Block) (g : E) :
    RoK.OracleComp Block Block Bool :=
  (fun out => decide (out = some k)) <$> replay cache g (selection a seed A)

noncomputable def resume (k : VisitKey) (cache : Fin 6 → Block) :
    RoK.OracleComp Block Block (Option E × ℕ) :=
  if FreshProfile k.2 k.1 (fun i => (cache i).2) then
    distinctReturn (pack (fun i => (cache i).1)).2.2.1 <$> scan (probe a seed A k cache) n t
  else .pure (none,0)

noncomputable def program : RoK.OracleComp Block Block (Option E × ℕ) :=
  (selection a seed A).bind fun
    | none => .pure (none,0)
    | some k => (setup k.1).bind (resume a seed A n t k)

variable (p : World)

theorem probe_run (k : VisitKey) :
    (fun g => (probe a seed A k (path p k.1) g).run p) =
      trial (fun q => reached pick q k) k.1 p := by
  funext g
  rw [probe,RoK.OracleComp.run_map,replay_run,selection_run]
  rfl

theorem program_run : (program a seed A n t).run p = attempt a seed A n p t := by
  rw [program,RoK.OracleComp.run_bind,selection_run,attempt]
  cases pick p with
  | none => rfl
  | some k =>
    change ((setup k.1).bind (resume a seed A n t k)).run p = retryAt a seed A n p t k
    rw [RoK.OracleComp.run_bind,setup_run,resume,retryAt]
    unfold profile
    split
    · rw [RoK.OracleComp.run_map,scan_run,probe_run]
      rfl
    · rfl

variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)

include budget in
theorem program_cost :
    ((program a seed A n t).trace p).length ≤ N + 6 + (attempt a seed A n p t).2 * N := by
  rw [program,RoK.OracleComp.trace_bind,List.length_append,selection_run,attempt,Nat.add_assoc]
  refine Nat.add_le_add (trace_bound p (selection_bound a seed A N budget)) ?_
  cases pick p with
  | none => exact Nat.zero_le _
  | some k =>
    change (((setup k.1).bind (resume a seed A n t k)).trace p).length ≤ 6 + (retryAt a seed A n p t k).2 * N
    rw [RoK.OracleComp.trace_bind,List.length_append,setup_run]
    refine Nat.add_le_add (trace_bound p (setup_bound k.1)) ?_
    rw [resume,retryAt]
    unfold profile
    split
    · rw [RoK.OracleComp.trace_map,← probe_run]
      exact scan_cost _ n t p N (fun g => (replay_bound _ g (selection_bound a seed A N budget)).map)
    · exact Nat.zero_le _

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
