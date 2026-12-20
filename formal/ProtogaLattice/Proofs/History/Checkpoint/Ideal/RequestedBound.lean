import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RequestedEvidence

/-! # Joint evidence loss for the source that enforces a hard limit on requested bits -/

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
attribute [local irreducible] Good candidate joinForks retained visitKey
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N k : ℕ)
local notation "S" => route a seed A slack m
local notation "R" => retained a seed A slack m
local notation "T" => Retry.Tape (Coins slack m N k) n
local notation "rate" => bitPrice slack k
local notation "rule" => select a seed A slack m
local notation "trial" => measuredDraw a seed A slack m N k rate
local notation "u" => 320+slack
local notation "v" => 1024*k

noncomputable def limitedMiss (cap : ℕ) :=
  𝔼 p, (limited a seed A slack m n N k p cap).law u v (fun x _ =>
    indicator ((result A (environment a seed p)).isSome = true ∧ x.join = none))

attribute [local irreducible] recover result limited

theorem limited_miss (cap : ℕ) :
    limitedMiss a seed A slack m n N k cap = overBudget a seed A slack m n N k rate cap := by
  unfold limitedMiss overBudget
  rw [← univ_product_univ,expect_product]
  apply expect_congr rfl
  intro p _
  rw [limited_law]
  apply expect_congr rfl
  intro r _
  apply expect_congr rfl
  intro t _
  dsimp only [initial]
  split
  next h => simp [Nat.not_lt.mpr h]
  next h => simp [Nat.lt_of_not_ge h]

theorem limited_bound (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Q^5) (cap : ℕ) :
    limitedMiss a seed A slack m n N k cap ≤ returnBound N m n slack + samplingFee N m k slack +
      workBound N m slack rate / ((cap:ℝ)+1) :=
  (limited_miss a seed A slack m n N k cap).trans_le
    (over_bound a seed A slack m n N k rate budget room cap)

set_option maxRecDepth 4096
attribute [local irreducible] limitedMiss overBudget

theorem limited_example
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) (2^20)) :
    limitedMiss a seed A 16 (2^142) (2^142) (2^20) 4 (2^178) < 1/(2:ℝ)^100 :=
  (limited_miss a seed A 16 (2^142) (2^142) (2^20) 4 (2^178)).trans_lt (example_over a seed A budget)

theorem small_cap_fee :
    1/(2:ℝ)^28 < workBound (2^20) (2^142) 16 (bitPrice 16 4) / ((↑(2^100:ℕ):ℝ)+1) := by
  norm_num [workBound,bitPrice,replayCalls,replayDraws,inflation,
    CheckpointBlockChosen.capacityLoss,Params.v1Modulus_eq]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
