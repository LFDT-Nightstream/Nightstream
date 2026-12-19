import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LocalAccount

/-! # Private replay of adaptive kind-14 submissions with bounded public observations -/

namespace ProtogaLattice.Claims.Security

open Exec Exec.IVC AdaptiveFoldGame LaneCost Exec.IVC.InteractiveGame
  Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive
  CheckpointBlockWork CheckpointBlockChosen
open scoped BigOperators Classical
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet Private.drive Private.total idealRate pinnedRate

variable (key : KeyInput) (c : Private.Profile) (B : Submit)

theorem permutation_private_budget (S : ℕ) (bound : MixedBound B S) (t : Tapes c.width) :
    MixedBound (Private.drive key c (root key B) t 64) (S + 64*1989) :=
  Private.complete_budget key c B S bound t

theorem permutation_private_failure (t : Tapes c.width) (p : World) (fail : Private.Failed key c B t p) :
    Private.Disagree key c (root key B) t p ∨ Private.Reports key c B t p ∨ Private.Lost key c (root key B) t p :=
  Private.file_failure key c B t p fail

theorem permutation_private_deployed :
    pinnedRate (Private.Failed key c B) ≤ pinnedRate (Private.Reports key c B) +
      pinnedRate (Private.Lost key c (root key B)) :=
  Private.pinned_account key c B

variable (bound : MixedBound B 853654)
include bound
set_option maxRecDepth 4096

theorem permutation_private_short :
    idealRate (Private.Lost key Private.short (root key B)) < 47/500 :=
  Private.short_loss key B bound

theorem permutation_private_long :
    idealRate (Private.Lost key Private.long (root key B)) < 1/2^100 :=
  Private.long_loss key B bound

theorem permutation_private_ideal :
    idealRate (Private.Failed key Private.long B) <
      idealRate (Private.Disagree key Private.long (root key B)) +
      idealRate (Private.Reports key Private.long B) + 1/2^100 :=
  Private.long_ideal key B bound

theorem permutation_private_transfer (δ : ℝ)
    (transfer : pinnedRate (Private.Lost key Private.long (root key B)) ≤
      idealRate (Private.Lost key Private.long (root key B)) + δ) :
    pinnedRate (Private.Failed key Private.long B) <
      pinnedRate (Private.Reports key Private.long B) + (1/2^100 + δ) :=
  Private.long_pinned key B bound δ transfer

end ProtogaLattice.Claims.Security
