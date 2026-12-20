import ProtogaLattice.Proofs.History.Checkpoint.Ideal.AcceptedBudget

/-! # Fixed-candidate read errors and one-step extraction under a uniform permutation -/

namespace ProtogaLattice.Claims.Security

open Exec Exec.IVC AdaptiveFoldGame Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint
  Protocols.IVC RoK ChallengeWords HistoryAdaptiveFork.ChosenFile
open scoped BigOperators Classical
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet

open Exec.IVC.InteractiveGame.Checkpoint.Ideal

open Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte HistoryFoldCollision
  _root_.OracleComp _root_.OracleSpec

open CheckpointPermutation CheckpointBlockWork
open CheckpointBlockChosen (World Producer escape)
open CheckpointPairPresence (retryCharge)

theorem permutation_read_threshold (N : ℕ) (room : N < Params.v1Modulus^5) :
    (Ideal.Byte.readFee N < 1/(2:ℝ)^100 ↔ N ≤ 1137438) ∧
    (Ideal.Byte.readFee N < 1/(2:ℝ)^120 ↔ N ≤ 1) :=
  Ideal.Byte.read_threshold N room

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (s : Statement seed) (w : Openings) (j : Fin 25) (slack m n N : ℕ)
  (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N)
  (room : N < Params.v1Modulus^5)
include budget room

theorem permutation_read_initial :
    (𝔼 p, Ideal.Byte.indicator (¬ escape a seed A p ∧ FrontHit a seed A s w p)) ≤ N * frontFee N :=
  Ideal.Byte.front_observed a seed A s w N budget room

theorem permutation_read_round :
    (𝔼 p, Ideal.Byte.indicator (¬ escape a seed A p ∧ RoundHit a seed A s w j p)) ≤
      N * blockFee N (8/(Params.v1Modulus:ℝ)^2) :=
  Ideal.Byte.round_rate a seed A s w j N budget room

theorem permutation_read_mix :
    (𝔼 p, Ideal.Byte.indicator (¬ escape a seed A p ∧ MixHit a seed A s w p)) ≤
      N * blockFee N (3/(Params.v1Modulus:ℝ)^2) :=
  Ideal.Byte.mix_rate a seed A s w N budget room

theorem permutation_read_sigma :
    (𝔼 p, Ideal.Byte.indicator (¬ escape a seed A p ∧ SigmaHit a seed A s w p)) ≤ N * blockFee N ringFee :=
  Ideal.Byte.sigma_rate a seed A s w N budget room

theorem permutation_read_alpha :
    (𝔼 p, Ideal.Byte.indicator (¬ escape a seed A p ∧ AlphaHit a seed A s w p)) ≤ N * blockFee N ringFee :=
  Ideal.Byte.alpha_rate a seed A s w N budget room

theorem permutation_read_fixed :
    Ideal.Byte.hitRate A (Ideal.Byte.environment a seed) s w ≤ Ideal.Byte.readFee N :=
  Ideal.Byte.fixed_read a seed A s w N budget room

theorem permutation_read_worst :
    worstRead A (Ideal.Byte.environment a seed) s ≤ Ideal.Byte.readFee N :=
  Ideal.Byte.worst_read a seed A s N budget room

theorem permutation_read_loss :
    (𝔼 i, 𝔼 t, Ideal.Byte.failure A (Ideal.Byte.initial a seed slack m) (rerun a seed A slack m) n i t) ≤
      retryCharge N m slack + (𝔼 i, aliasLoss A (Ideal.Byte.initial a seed slack m) (rerun a seed A slack m) i) +
      (Ideal.Byte.timeoutLoss a seed A slack m n + Ideal.Byte.readFee N * Ideal.Byte.extra a seed A slack m n) :=
  Ideal.Byte.charged_loss a seed A slack m n N budget room

theorem permutation_read_support :
    (𝔼 i, 𝔼 t, Ideal.Byte.failure A (Ideal.Byte.initial a seed slack m) (rerun a seed A slack m) n i t) ≤
      retryCharge N m slack + (𝔼 i, aliasLoss A (Ideal.Byte.initial a seed slack m) (rerun a seed A slack m) i) +
      (Ideal.Byte.sources a seed A).card * (Ideal.Byte.readFee N + 1/((n:ℝ)+1)) :=
  Ideal.Byte.support_loss a seed A slack m n N budget room

omit room in
theorem permutation_read_minimum (p : World) (r : Submission a seed)
    (ok : Ideal.Byte.result A (Ideal.Byte.environment a seed p) = some r) :
    25 ≤ N :=
  Ideal.Byte.accepted_floor a seed A N budget p r ok

omit room in
theorem permutation_read_seven (p : World) (r : Submission a seed)
    (ok : Ideal.Byte.result A (Ideal.Byte.environment a seed p) = some r) :
    (25:ℝ)/8 ≤ retryCharge N 7 slack :=
  Ideal.Byte.seven_floor a seed A N budget p r ok slack

set_option maxRecDepth 4000 in
omit room in
theorem permutation_read_target (p : World) (r : Submission a seed)
    (ok : Ideal.Byte.result A (Ideal.Byte.environment a seed p) = some r)
    (small : retryCharge N m slack < 1/(2:ℝ)^100) :
    25*2^100 < m+1 :=
  Ideal.Byte.retry_target a seed A N budget p r ok m slack small

theorem permutation_read_component (p : World) (r : Submission a seed)
    (ok : Ideal.Byte.result A (Ideal.Byte.environment a seed p) = some r) :
    1/(2:ℝ)^120 ≤ Ideal.Byte.readFee N :=
  Ideal.Byte.read_component a seed A N budget p r ok room

end ProtogaLattice.Claims.Security
