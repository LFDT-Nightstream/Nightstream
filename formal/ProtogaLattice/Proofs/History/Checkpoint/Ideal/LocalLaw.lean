import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LocalDraw

/-! # Averaging private packets over the observed permutation -/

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

variable (key : KeyInput) (c : Profile) (stage : Stage key) (i : Fin 64)

theorem per_row (bound : MixedBound stage 978961) :
    (𝔼 w, 𝔼 p, indicator (Miss c key stage i p w)) ≤
      tapeMiss key.app (List.ofFn key.seed) (atFold key stage i) 16 c.retries c.retries budget 4 c.bits +
        samplingCost c := by
  let cost := fun y : Word c.bits × Packets c => 𝔼 p : World, indicator
    (missing key stage i p (replay c key stage i ((observation key stage i).trace p) y.1 y.2))
  refine (Fintype.expect_equiv (unpack c) _ cost (fun _ => rfl)).le.trans ?_
  unfold tapeMiss
  rw [← univ_product_univ, expect_product, expect_comm (ι := World) (κ := Word c.bits),
    ← Fintype.expect_const (ι := Word c.bits) (samplingCost c), ← expect_add_distrib]
  apply expect_le_expect
  intro u _
  unfold cost
  rw [expect_comm]
  exact resampled c key stage i bound u

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
