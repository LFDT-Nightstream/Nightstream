import ProtogaLattice.Proofs.History.Checkpoint.Recovery.Reached.Pair
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Cost.VerifierBudget

/-! # Query budgets after decoding and checking the next pending fold -/

namespace ProtogaLattice.Exec.IVC.CheckpointReachedBudget
open AdaptiveFoldGame LaneCost CheckpointReachedPair CheckpointBlockWork CheckpointVerifierBudget

variable (setup : KeyInput)
local notation "seed" => List.ofFn setup.seed

theorem submitted (stage : Stage setup) (S : ℕ) (budget : MixedBound stage S) :
    MixedBound (submit setup stage) S := by
  unfold submit CheckpointPhysicalPacket.producer packet
  rw [mapBudget,mapBudget]
  exact budget

theorem checked (stage : Stage setup) (S : ℕ) (budget : MixedBound stage S) :
    MixedBound
      (CheckpointPermutation.guard setup.app seed
        (CheckpointBlockExposure.verified setup.app seed (submit setup stage)))
      (S + 35 * rowCost setup.app seed) :=
  guarded_verified_budget setup.app seed (submit setup stage) S (submitted setup stage S budget)

end ProtogaLattice.Exec.IVC.CheckpointReachedBudget
