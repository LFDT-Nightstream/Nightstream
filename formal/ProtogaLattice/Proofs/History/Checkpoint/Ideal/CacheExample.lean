import ProtogaLattice.Proofs.History.Checkpoint.Ideal.CacheBound

/-! # Example simultaneous path and random-bit limits for evidence recovery -/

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
theorem example_node_price : nodeBound (2^20) (2^142) 4 16 < (2:ℝ)^75 := by
  norm_num [nodeBound,loadBound,workBound,treePrice,replayCalls,replayDraws,inflation,
    CheckpointBlockChosen.capacityLoss,Params.v1Modulus_eq]

theorem two_tails {x y : ℝ} (nodes : x < 2^75) (coins : y < 2^74) :
    x / ((↑(2^180:ℕ):ℝ)+1) + y / ((↑(2^179:ℕ):ℝ)+1) < 1/(2:ℝ)^104 :=
  (add_lt_add (div_lt_div_of_pos_right nodes (by positivity : 0 < (↑(2^180:ℕ):ℝ)+1))
    (div_lt_div_of_pos_right coins (by positivity : 0 < (↑(2^179:ℕ):ℝ)+1))).trans (by norm_num)

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) (2^20))
include budget
attribute [local irreducible] jointOver nodeMean spent failure

theorem example_cache :
    nodeMean a seed A 16 (2^142) (2^142) (2^20) 4 < (2:ℝ)^75 ∧
    jointOver a seed A 16 (2^142) (2^142) (2^20) 4 (2^180) (2^179) < 1/(2:ℝ)^100 := by
  have nodes := (node_mean a seed A 16 (2^142) (2^142) (2^20) 4 budget
    (by decide +kernel)).trans_lt example_node_price
  have fee := two_tails nodes (example_spent a seed A budget).2.2.2
  have risk := example_loss a seed A budget
  have both := joint_mean a seed A 16 (2^142) (2^142) (2^20) 4 budget (2^180) (2^179)
  rw [add_assoc] at both
  exact ⟨nodes,both.trans_lt ((add_lt_add_right fee _).trans risk)⟩

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
