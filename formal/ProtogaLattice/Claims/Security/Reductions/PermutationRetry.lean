import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RetryBudget

/-! # Finite-bit replay error and expected permutation calls -/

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

theorem permutation_retry_example :
    replayLoss (2^20) (2^142) 16 < 1/(2:ℝ)^121 ∧
    replayDraws (2^20) (2^142) 16 < 1048593 ∧
    replayCalls (2^20) (2^142) 16 < (2:ℝ)^41 + 2^26 ∧
    1 < retryCharge (2^20) (2^142) 16 :=
  Ideal.Byte.replay_example

set_option maxRecDepth 4000 in
theorem permutation_retry_margin :
    replayLoss (2^20) (2^142) 16 + Ideal.Byte.readFee (2^20) + 1/(2:ℝ)^104 < 1/(2:ℝ)^100 :=
  Ideal.Byte.read_margin

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N : ℕ)
  (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N)
  (room : N < Params.v1Modulus^5)
include budget room

theorem permutation_retry_miss :
    (𝔼 i, Ideal.Byte.unpaired A (Ideal.Byte.initial a seed slack m) (rerun a seed A slack m) i) ≤
      replayLoss N m slack :=
  Ideal.Byte.replay_miss a seed A slack m N budget room

theorem permutation_retry_loss :
    (𝔼 i, 𝔼 t, Ideal.Byte.failure A (Ideal.Byte.initial a seed slack m) (rerun a seed A slack m) n i t) ≤
      replayLoss N m slack + (𝔼 i, aliasLoss A (Ideal.Byte.initial a seed slack m) (rerun a seed A slack m) i) +
      (Ideal.Byte.timeoutLoss a seed A slack m n + Ideal.Byte.readFee N * Ideal.Byte.extra a seed A slack m n) :=
  Ideal.Byte.replay_failure a seed A slack m n N budget room

theorem permutation_retry_draws :
    (𝔼 p, 𝔼 bits, ((CheckpointPhysicalPair.counted a seed A slack m bits p).2 : ℝ)) ≤
      replayDraws N m slack :=
  Ideal.Byte.mean_draws a seed A slack m N budget room

theorem permutation_retry_calls :
    (𝔼 i, (pairCalls a seed A slack m i:ℝ)) ≤ replayCalls N m slack :=
  Ideal.Byte.mean_calls a seed A slack m N budget room

theorem permutation_retry_work :
    (𝔼 i, 𝔼 t, (Ideal.Byte.total A (Ideal.Byte.initial a seed slack m) (rerun a seed A slack m) n
      (pairCalls a seed A slack m) i t:ℝ)) ≤ (1 + Ideal.Byte.extra a seed A slack m n) * replayCalls N m slack :=
  Ideal.Byte.replay_work a seed A slack m n N budget room

end ProtogaLattice.Claims.Security
