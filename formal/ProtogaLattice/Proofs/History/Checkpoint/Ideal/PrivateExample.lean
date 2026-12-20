import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PrivateBound

/-! # The concrete margin after replacing private permutations with finite replay -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointFullOutput CheckpointPairFuel

set_option maxRecDepth 4096
theorem example_margin {x : ℝ} (small : x < 1/(2:ℝ)^154) :
    returnBound (2^20) (2^142) (2^142) 16 + x +
      1/(2:ℝ)^104 < 1/(2:ℝ)^100 := by
  norm_num [returnBound,replayLoss,siteFee,inflation,replayAtom,predictionFee,frontFee,remainingFee,
    blockFee,ringFee,CheckpointBlockChosen.capacityLoss,CheckpointInitialAverage.capLoss,Params.v1Modulus_eq] at small ⊢
  linarith only [small]

theorem add_margin {x y z a b : ℝ} (bound : x ≤ y + z) (room : y + z + a < b) :
    x + a < b := (add_le_add bound le_rfl).trans_lt room

attribute [local irreducible] failure returnBound samplingFee gap packetLoss in
theorem example_loss (a : Application) (seed : List UInt8) (A : Producer a seed)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) (2^20)) :
    failure a seed A 16 (2^142) (2^142) (2^20) 4 + 1/(2:ℝ)^104 < 1/(2:ℝ)^100 :=
  add_margin (private_failure a seed A 16 (2^142) (2^142) (2^20) 4 budget
    (by decide +kernel)) (example_margin sampling_margin)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
