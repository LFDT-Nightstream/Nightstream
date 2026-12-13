import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ChainMargin

/-! # The cached 64-stage reverse walk from adaptive kind-14 bytes -/

namespace ProtogaLattice.Claims.Security

open Exec Exec.IVC AdaptiveFoldGame LaneCost Exec.IVC.InteractiveGame
  Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive
  CheckpointBlockWork CheckpointBlockChosen
open scoped BigOperators Classical
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet walk idealRate pinnedRate

variable (key : KeyInput) (c : Limits) (B : Submit) (S L : ℕ)

theorem permutation_chain_budget (bound : MixedBound B S) (t : Tapes c.cap) :
    MixedBound (walk key c (root key B) t 64) (S + 64*c.queries) :=
  complete_budget key c B S bound t

theorem permutation_chain_failure (t : Tapes c.cap) (p : World) (fail : Failed key c B t p) :
    Disagree key c (root key B) t p ∨ Timeout key c (root key B) t p ∨
      Reports key c B t p ∨ Lost key c (root key B) t p :=
  file_failure key c B t p fail

theorem permutation_chain_deployed :
    pinnedRate (Failed key c B) ≤ pinnedRate (Timeout key c (root key B)) +
      pinnedRate (Reports key c B) + pinnedRate (Lost key c (root key B)) :=
  pinned_account key c B

theorem permutation_chain_limit (fits : S + 63*L ≤ 978961) :
    L ≤ 15539 ∧ L < CheckpointPairFuel.limit (2^20) (2^32) ∧
      L < CheckpointPairFuel.limit (2^20) (2^142) :=
  extra_limit S L fits

variable (bound : MixedBound B S) (fits : S + 63*L ≤ 978961)
include bound fits
set_option maxRecDepth 4096

theorem permutation_chain_short :
    idealRate (Lost key (shortLimits L) (root key B)) < 47/500 :=
  short_loss key B S L bound fits

theorem permutation_chain_long :
    idealRate (Lost key (longLimits L) (root key B)) < 1/2^100 :=
  long_loss key B S L bound fits

theorem permutation_chain_ideal :
    idealRate (Failed key (longLimits L) B) <
      idealRate (Disagree key (longLimits L) (root key B)) +
      idealRate (Timeout key (longLimits L) (root key B)) +
      idealRate (Reports key (longLimits L) B) + 1/2^100 :=
  long_ideal key B S L bound fits

theorem permutation_chain_transfer (δ : ℝ)
    (transfer : pinnedRate (Lost key (longLimits L) (root key B)) ≤
      idealRate (Lost key (longLimits L) (root key B)) + δ) :
    pinnedRate (Failed key (longLimits L) B) <
      pinnedRate (Timeout key (longLimits L) (root key B)) +
      pinnedRate (Reports key (longLimits L) B) + (1/2^100 + δ) :=
  long_pinned key B S L bound fits δ transfer

end ProtogaLattice.Claims.Security
