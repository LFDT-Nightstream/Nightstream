import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PrivatePair

/-! # Loss at a selected replay prefix under the actual mixed query bound -/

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

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m : ℕ)
local notation "V" => visited a seed A slack m
variable (i : Sample slack m) (key : VisitKey) (hit : route a seed A slack m i = some key)
include hit

theorem draw_bound (N k : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (pay : View a seed slack m → ℝ) (pos : ∀ v, 0 ≤ pay v) :
    (𝔼 c, withAbort pay (draw a seed A slack m N k key c)) ≤
    𝔼 j : pool V key, (pay (observe a seed A slack m j.val) +
      packetLoss N m k * (pairCalls a seed A slack m j.val:ℝ)) := by
  have size := saved_size a seed A slack m i key hit N budget
  let base : Completion key.2 := ⟨i.1,saved_base a seed A slack m i key hit⟩
  rw [pool_mean a seed A slack m i key hit (fun j => pay (observe a seed A slack m j) +
    packetLoss N m k * (pairCalls a seed A slack m j:ℝ))]
  unfold Coins
  rw [← univ_product_univ,expect_product]
  apply expect_le_expect
  intro b _
  let P := CheckpointPairProgram.run a seed A slack m b
  refine le_trans ?_ (test_bound blockCodec block_fits k P base (limit N m) (N+limit N m)
    (Nat.add_le_add_right size _) (fun p => CheckpointPairCalls.run_bound a seed A N p.val slack m b budget)
    (fun r => pay (b,r)) (fun r => pos (b,r)))
  apply expect_le_expect
  intro t _
  change withAbort pay ((run blockCodec k P key.2 (limit N m) t).map (Prod.mk b)) ≤ _
  cases run blockCodec k P key.2 (limit N m) t <;> exact le_rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
