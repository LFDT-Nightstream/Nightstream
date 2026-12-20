import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LocalJoint
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.BatchMargin

/-! # Private sampling and shared replay losses at the two v1 profiles -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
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
open CheckpointReachedPair CheckpointVerifierBudget AdaptiveChildStage LaneCost
open CheckpointFullOutput
open CheckpointPairFuel (limit)
set_option maxRecDepth 4096

def short : Profile := ⟨2^32,2^83⟩
def long : Profile := ⟨2^142,2^184⟩

set_option exponentiation.threshold 1024 in
theorem margins :
    batchCeiling (2^32) (2^83) + 64 * samplingCost short < 47/500 ∧
    batchCeiling (2^142) (2^184) + 64 * samplingCost long < 1/2^100 := by
  norm_num [short,long,samplingCost,Profile.fuel,packetLoss,gap,budget,limit,
    batchCeiling,replayLoss,siteFee,inflation,replayAtom,predictionFee,frontFee,remainingFee,
    blockFee,ringFee,CheckpointBlockChosen.capacityLoss,CheckpointInitialAverage.capLoss,Params.v1Modulus_eq,
    workBound,bitPrice,replayCalls,replayDraws]

theorem ceiling (c : Profile) (size : c.retries ≤ 2^142) :
    total c ≤ batchCeiling c.retries c.bits + 64 * samplingCost c := by
  unfold total
  rw [show budget = 2^20 by decide +kernel]
  exact add_le_add (shared_ceiling _ _ size) le_rfl

attribute [local irreducible] samplingCost total batchCeiling

theorem short_total : total short < 47/500 :=
  (ceiling short (by decide +kernel)).trans_lt margins.1

theorem long_total : total long < 1/2^100 :=
  (ceiling long le_rfl).trans_lt margins.2

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
