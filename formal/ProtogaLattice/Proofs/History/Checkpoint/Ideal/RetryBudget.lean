import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RetryWork

/-! # A numerical replay budget and the remaining read allowance -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockVisit CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus

theorem replay_example :
    replayLoss (2^20) (2^142) 16 < 1/(2:ℝ)^121 ∧
    replayDraws (2^20) (2^142) 16 < 1048593 ∧
    replayCalls (2^20) (2^142) 16 < (2:ℝ)^41 + 2^26 ∧
    1 < CheckpointPairPresence.retryCharge (2^20) (2^142) 16 := by
  norm_num [replayLoss,siteFee,inflation,replayAtom,replayDraws,replayCalls,
    CheckpointPairPresence.retryCharge,CheckpointBlockVisit.loss,
    CheckpointBlockChosen.capacityLoss,Params.v1Modulus_eq]

theorem read_margin :
    replayLoss (2^20) (2^142) 16 + readFee (2^20) + 1/(2:ℝ)^104 < 1/(2:ℝ)^100 := by
  norm_num [replayLoss,siteFee,inflation,replayAtom,readFee,frontLoss,frontFee,
    remainingFee,blockFee,ringFee,CheckpointBlockChosen.capacityLoss,
    CheckpointInitialAverage.capLoss,Params.v1Modulus_eq]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
