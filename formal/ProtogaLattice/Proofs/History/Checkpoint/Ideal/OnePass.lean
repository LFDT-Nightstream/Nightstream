import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ChainMargin

/-! # One checkpoint transcript determines every challenge used by the row verifier -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryCheckpointBytes
  CheckpointPermutation CheckpointBlockLeaf CheckpointVerifierBudget CheckpointBlockPrior CheckpointRoundCausal
attribute [local instance] Circuit.fact_nonSquare_v1

variable (a : Application) (seed : List UInt8) (row : Submission a seed)

noncomputable def onePass : RoK.OracleComp Block Block Unit :=
  (fun _ => ()) <$> RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf (tag a seed))
    ((HistoryAdaptiveFork.checkpoint a seed row.1).map Duplex.opOf)

theorem onePass_bound : (onePass a seed row).QueryBound (rowCost a seed) :=
  (RoK.Duplex.queryBound_run _ _).map.mono
    ((callBound_words (HistoryAdaptiveFork.checkpoint a seed row.1) 0).trans (checkpoint_words a seed row.1))

theorem onePass_agrees (p q : Equiv.Perm Block) (agree : RoK.Agrees q ((onePass a seed row).trace p)) :
    checkedUnder a seed (LaneReplyFork.withOracle (a.lane seed).xof (leafOracle a seed p)) row.1 row.2 ↔
    checkedUnder a seed (LaneReplyFork.withOracle (a.lane seed).xof (leafOracle a seed q)) row.1 row.2 := by
  rw [onePass,RoK.OracleComp.trace_map] at agree
  have same := challenge_congr a seed row.1 (leafOracle a seed q) (leafOracle a seed p)
    (fun tr n mem => earlier_reply (tag a seed) tr _ (scheduled_prefix a seed row.1 tr n mem) p q agree n)
  rw [← HistoryJointOracle.decision_iff,← HistoryJointOracle.decision_iff]
  unfold ch at same
  rw [same]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive
