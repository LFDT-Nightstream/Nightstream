import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LoggedTape
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Reuse

/-! # Reconstructing a predecessor output from a capped forward log -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointBlockWork CheckpointFullOutput CheckpointPairFuel
open CheckpointBlockChosen (World Producer record_value record_calls)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] singleTape publicPlan
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N k : ℕ)
  {cap : ℕ} (t : Word cap)

local notation "P" => publicPlan a seed A slack m t
local notation "R" => singleTape a seed A slack m n N k

noncomputable def evidencePlan : RoK.OracleComp Block Block (Option (ReturnProof a seed)) :=
  (fun e => (R (extend e.2) cap t).join) <$> CheckpointBlockChosen.record P

theorem evidence_value (p : World) :
    (evidencePlan a seed A slack m n N k t).run p = (R p cap t).join := by
  have agrees : RoK.Agrees (extend ((P).trace p)) ((P).trace p) :=
    extend_agrees (p := p) fun _ h => (RoK.OracleComp.eq_of_mem_trace h).symm
  rw [evidencePlan,RoK.OracleComp.run_map,record_value]
  exact congrArg Option.join (trace_determines a seed A slack m n N k t p _ agrees).2

variable (h : List (Block × Block))

noncomputable def freshPlan :=
  RoK.OracleComp.dedup h (evidencePlan a seed A slack m n N k t)

theorem fresh_value (p : World) (agree : ∀ e ∈ h, p e.1 = e.2) :
    (freshPlan a seed A slack m n N k t h).run p = (R p cap t).join := by
  refine Eq.trans ?_ (evidence_value a seed A slack m n N k t p)
  exact (CheckpointReplayCache.dedup_suffix p _ h [] _ agree (by simp) (List.nil_append _).symm).1

theorem fresh_bound (p : World) (agree : ∀ e ∈ h, p e.1 = e.2) :
    ((freshPlan a seed A slack m n N k t h).trace p).length ≤ ((P).trace p).length := by
  have le := (CheckpointReplayCache.dedup_suffix p (evidencePlan a seed A slack m n N k t)
    h [] _ agree (by simp) (List.nil_append _).symm).2
  rw [evidencePlan,RoK.OracleComp.trace_map,record_calls] at le
  exact le

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
