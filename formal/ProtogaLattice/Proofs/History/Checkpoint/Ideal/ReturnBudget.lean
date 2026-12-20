import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PredictedLoss
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReturnCost

/-! # Joint evidence and pair-trace budgets in the ideal forward permutation experiment -/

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

theorem return_margin :
    returnBound (2^20) (2^142) (2^142) 16 + 1/(2:ℝ)^104 < 1/(2:ℝ)^100 ∧
      ((2:ℝ)^20+1) * replayCalls (2^20) (2^142) 16 < (2:ℝ)^62 := by
  norm_num [returnBound,replayLoss,siteFee,inflation,replayAtom,predictionFee,frontFee,remainingFee,
    blockFee,ringFee,CheckpointBlockChosen.capacityLoss,CheckpointInitialAverage.capLoss,
    replayCalls,replayDraws,Params.v1Modulus_eq]

variable (a : Application) (seed : List UInt8) (A : Producer a seed)

noncomputable def jointMiss (slack m n : ℕ) := 𝔼 i, returnFailure a seed A slack m n i

noncomputable def jointCalls (slack m n : ℕ) :=
  jointPrice a seed A slack m n (pairCalls a seed A slack m)

theorem margin_mono {x y u v a b c : ℝ} (first : x ≤ u) (second : y ≤ v)
    (small : u + a < b ∧ v < c) : x + a < b ∧ y < c :=
  ⟨(add_le_add first le_rfl).trans_lt small.1,second.trans_lt small.2⟩

attribute [local irreducible] jointMiss jointCalls returnBound replayCalls in
theorem example_bound (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) (2^20)) :
    jointMiss a seed A 16 (2^142) (2^142) + 1/(2:ℝ)^104 < 1/(2:ℝ)^100 ∧
    jointCalls a seed A 16 (2^142) (2^142) < (2:ℝ)^62 :=
  by
    have room : 2^20 < Q^5 := by decide +kernel
    have first := joint_failure a seed A 16 (2^142) (2^142) _ budget room
    have second := reached_calls a seed A 16 (2^142) (2^142) _ budget room
    rw [Nat.cast_pow,Nat.cast_ofNat] at second
    have h := margin_mono first second return_margin
    unfold jointMiss jointCalls
    exact h

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
