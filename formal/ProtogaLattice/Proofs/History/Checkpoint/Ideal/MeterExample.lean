import ProtogaLattice.Proofs.History.Checkpoint.Ideal.MeterTail
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReplayPrefix

/-! # Example mean budgets and the price of an explicit tail event -/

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

def startPrice : Prices := ⟨1,0,0,0⟩
def queryPrice : Prices := ⟨0,1,0,0⟩
def bitPrice (slack k : ℕ) : Prices := ⟨0,0,1024*k,320+slack⟩

set_option maxRecDepth 4096
theorem example_prices :
    workBound (2^20) (2^142) 16 startPrice = (2:ℝ)^20+1 ∧
    workBound (2^20) (2^142) 16 queryPrice < (2:ℝ)^62 ∧
    workBound (2^20) (2^142) 16 probePrice < (2:ℝ)^41 ∧
    workBound (2^20) (2^142) 16 (bitPrice 16 4) < (2:ℝ)^74 := by
  norm_num [workBound,startPrice,queryPrice,probePrice,bitPrice,replayCalls,replayDraws,inflation,
    CheckpointBlockChosen.capacityLoss,Params.v1Modulus_eq]

theorem bit_tail {w : ℝ} (cost : w < 2^74) : w / ((↑(2^178:ℕ):ℝ)+1) < 1/(2:ℝ)^104 := by
  exact (div_lt_div_of_pos_right cost (by positivity : 0 < (↑(2^178:ℕ):ℝ)+1)).trans (by norm_num)

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) (2^20))
local notation "mean" => spent a seed A 16 (2^142) (2^142) (2^20) 4
include budget

attribute [local irreducible] spent workBound in
theorem example_spent :
    mean startPrice ≤ (2:ℝ)^20+1 ∧ mean queryPrice < (2:ℝ)^62 ∧
    mean probePrice < (2:ℝ)^41 ∧ mean (bitPrice 16 4) < (2:ℝ)^74 := by
  have h := fun r => spent_bound a seed A 16 (2^142) (2^142) (2^20) 4 r budget (by decide +kernel)
  exact ⟨(h _).trans_eq example_prices.1,(h _).trans_lt example_prices.2.1,
    (h _).trans_lt example_prices.2.2.1,(h _).trans_lt example_prices.2.2.2⟩

attribute [local irreducible] overBudget failure spent in
theorem example_over :
    overBudget a seed A 16 (2^142) (2^142) (2^20) 4 (bitPrice 16 4) (2^178) < 1/(2:ℝ)^100 := by
  have fee := bit_tail (example_spent a seed A budget).2.2.2
  have risk := example_loss a seed A budget
  exact (over_mean a seed A 16 (2^142) (2^142) (2^20) 4 (bitPrice 16 4) (2^178)).trans_lt
    ((add_lt_add_right fee _).trans risk)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
