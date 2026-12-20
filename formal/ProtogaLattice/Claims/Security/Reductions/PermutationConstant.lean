import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConstantReference

/-! # Precomputed valid files rule out a uniform small transfer loss for private replay -/

namespace ProtogaLattice.Claims.Security

open Exec Exec.IVC AdaptiveFoldGame LaneCost Exec.IVC.InteractiveGame
  Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive
  CheckpointBlockWork CheckpointBlockChosen
open scoped BigOperators Classical
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet Private.drive Private.total idealRate pinnedRate

variable (key : KeyInput) (c : Private.Profile) (B : Submit)

variable (same : Private.ConstantInput key B)
  (ok : Accepted key B CheckpointDeployedWorld.world)
  (pos : 0 < (input key B CheckpointDeployedWorld.world).steps.toNat)
include same ok pos
set_option maxRecDepth 4096

theorem permutation_constant_failure (t : Tapes c.width) (p : World) :
    Private.Failed key c B t p :=
  Private.constant_failure key c B t p same ok pos

theorem permutation_constant_pinned :
    pinnedRate (Private.Lost key c (root key B)) = 1 :=
  Private.pinned_loss_one key c B same ok pos

theorem permutation_constant_disagreement (bound : MixedBound B 853654) :
    1 - 1/2^100 < idealRate (Private.Disagree key Private.long (root key B)) :=
  Private.disagreement_floor key B same ok pos bound

theorem permutation_constant_transfer (bound : MixedBound B 853654) (δ : ℝ)
    (transfer : pinnedRate (Private.Lost key Private.long (root key B)) ≤
      idealRate (Private.Lost key Private.long (root key B)) + δ) :
    1 - 1/2^100 < δ :=
  Private.transfer_floor key B same ok pos bound δ transfer

omit same ok pos
variable (salt : Fin 32 → UInt8) (z : Fin 4 → Fin Params.v1Modulus)

theorem permutation_constant_example :
    MixedBound (Private.exampleFile salt z) 0 ∧
    Accepted (Private.exampleKey salt) (Private.exampleFile salt z) CheckpointDeployedWorld.world ∧
    (∃ out, Kind14Arguments.returnsHistory (Kind14Verifier.firstSubmission salt z) salt out) ∧
    pinnedRate (Private.Failed (Private.exampleKey salt) c (Private.exampleFile salt z)) = 1 ∧
    pinnedRate (Private.Reports (Private.exampleKey salt) c (Private.exampleFile salt z)) = 0 ∧
    pinnedRate (Private.Lost (Private.exampleKey salt) c
      (root (Private.exampleKey salt) (Private.exampleFile salt z))) = 1 :=
  Private.example_obstruction salt z c

theorem permutation_constant_gap :
    1 - 1/2^100 <
      pinnedRate (Private.Lost (Private.exampleKey salt) Private.long
        (root (Private.exampleKey salt) (Private.exampleFile salt z))) -
      idealRate (Private.Lost (Private.exampleKey salt) Private.long
        (root (Private.exampleKey salt) (Private.exampleFile salt z))) :=
  Private.example_gap salt z

end ProtogaLattice.Claims.Security
