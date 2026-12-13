import ProtogaLattice.Proofs.History.Checkpoint.Ideal.FalseTransfer

/-! # False submissions and the scope of a uniform transfer assumption -/

namespace ProtogaLattice.Claims.Security

open Exec Exec.IVC AdaptiveFoldGame LaneCost Exec.IVC.InteractiveGame
  Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive
  CheckpointBlockWork CheckpointBlockChosen
open scoped BigOperators Classical
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet Private.drive Private.total idealRate pinnedRate

set_option maxRecDepth 4096
variable (key : KeyInput) (B : Submit) (δ : ℝ)

theorem permutation_false_bound (bound : MixedBound B 853654)
    (transfer : pinnedRate (Private.FalseLoss key Private.long B) ≤
      idealRate (Private.FalseLoss key Private.long B) + δ) :
    Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.indicator
      (Private.FalseSubmission key (input key B CheckpointDeployedWorld.world)) <
      pinnedRate (Private.Reports key Private.long B) + (1/2^100 + δ) :=
  Private.false_bound key B bound δ transfer

theorem permutation_false_iff (positive : 0 ≤ δ) (small : δ ≤ 1 - 1/2^100) :
    Private.UniformFalseTransfer key δ ↔
      ∀ x : CheckpointClearFileProducer.Arguments, ¬Private.FalseSubmission key x :=
  Private.perfect_iff key δ positive small

theorem permutation_false_raw (salt : Kind14History.Seed) (positive : 0 ≤ δ) (small : δ ≤ 1 - 1/2^100)
    (transfer : ∀ a : Application, Private.UniformFalseTransfer ⟨salt,a⟩ δ) (bytes : List Bool) :
    ¬ Kind14Work.falseFile (List.ofFn salt) bytes :=
  Private.raw_sound δ salt positive small transfer bytes

end ProtogaLattice.Claims.Security
