import ProtogaLattice.Proofs.History.Checkpoint.Ideal.WitnessMass
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ShortBudget

/-! # Joint loss when the extraction goal is a pair of openings -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointPermutation CheckpointBlockExposure CheckpointFullOutput

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N k cap : ℕ)
attribute [local irreducible] witnessMass kernelMass digestMass acceptedMass tapeMiss

theorem witness_bound
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < Q^5) :
    acceptedMass a seed A ≤ witnessMass a seed A slack m n N k cap +
      (returnBound N m n slack + samplingFee N m k slack +
        workBound N m slack (bitPrice slack k) / ((cap:ℝ)+1) +
        kernelMass a seed A slack m n N k cap + digestMass a seed A slack m n N k cap) := by
  rw [partition a seed A slack m n N k cap]
  exact add_le_add le_rfl (add_le_add (add_le_add
    (tape_bound a seed A slack m n N k budget room cap) le_rfl) le_rfl)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
