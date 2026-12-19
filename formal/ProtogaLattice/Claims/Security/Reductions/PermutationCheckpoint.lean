import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Stopped

/-! # Predecessor recovery with public access to a uniform permutation -/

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
open CheckpointBlockChosen (World Producer)
open CheckpointPairPresence (retryCharge)
open CheckpointNestedBlock (win)
open CheckpointPairMean (meanLimit)

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (p : World) (slack m n : ℕ)

theorem permutation_checkpoint_result :
    Ideal.Byte.result A (Ideal.Byte.environment a seed p) = evalWithAnswerFn (CheckpointPermutation.answers p)
      (simulateQ (lower a seed) (CheckpointBlockExposure.verified a seed A)) :=
  Ideal.Byte.original_result a seed A p

theorem permutation_checkpoint_original (i : Ideal.Byte.Sample slack m) (t : Retry.Tape (Ideal.Byte.Sample slack m) n) (e : Opening (2^19))
    (out : (Ideal.Byte.run A (Ideal.Byte.initial a seed slack m) (rerun a seed A slack m) n i t).1 = some e) :
    ∃ r, evalWithAnswerFn (CheckpointPermutation.answers i.1)
      (simulateQ (lower a seed) (CheckpointBlockExposure.verified a seed A)) = some r ∧
      recovered seed (statement a seed r.1) (openingEncoding.encode e) :=
  Ideal.Byte.original a seed A slack m n i t e out

theorem permutation_checkpoint_pairs (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, CheckpointBlockYield.accepted a seed A p) - retryCharge N m slack ≤
      𝔼 p : World, 𝔼 u, win (suppliedPair a seed A slack m p u) :=
  Ideal.Byte.pair_rate a seed A slack m N budget room

theorem permutation_checkpoint_range : Ideal.Byte.extra a seed A slack m n ∈ Set.Icc (0:ℝ) n :=
  Ideal.Byte.extra_range a seed A slack m n

theorem permutation_checkpoint_identity :
    (𝔼 i, 𝔼 t, (Ideal.Byte.total A (Ideal.Byte.initial a seed slack m) (rerun a seed A slack m) n
      (pairCalls a seed A slack m) i t:ℝ)) =
      (1 + Ideal.Byte.extra a seed A slack m n) * (𝔼 i, (pairCalls a seed A slack m i:ℝ)) :=
  Ideal.Byte.trace_identity a seed A slack m n

variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N)
  (room : N < Params.v1Modulus^5)
include budget room

theorem permutation_checkpoint_miss :
    (𝔼 i, unpaired A (Ideal.Byte.initial a seed slack m) (rerun a seed A slack m) i) ≤ retryCharge N m slack :=
  Ideal.Byte.initial_miss a seed A slack m N budget room

theorem permutation_checkpoint_loss :
    (𝔼 i, 𝔼 t, Ideal.Byte.failure A (Ideal.Byte.initial a seed slack m) (rerun a seed A slack m) n i t) ≤
      retryCharge N m slack + (𝔼 i, aliasLoss A (Ideal.Byte.initial a seed slack m) (rerun a seed A slack m) i) +
        ∑ s ∈ Ideal.Byte.sources a seed A, (worstRead A (Ideal.Byte.environment a seed) s + 1/((n:ℝ)+1)) :=
  Ideal.Byte.transfer a seed A slack m n N budget room

theorem permutation_checkpoint_charge :
    (𝔼 i, 𝔼 t, (Ideal.Byte.total A (Ideal.Byte.initial a seed slack m) (rerun a seed A slack m) n
      (pairCalls a seed A slack m) i t:ℝ)) ≤ ((Ideal.Byte.sources a seed A).card + 1:ℝ) * meanLimit N m slack :=
  Ideal.Byte.trace_charge a seed A slack m n N budget room

theorem permutation_checkpoint_stopped_charge :
    (𝔼 i, 𝔼 t, (Ideal.Byte.total A (Ideal.Byte.initial a seed slack m) (rerun a seed A slack m) n
      (pairCalls a seed A slack m) i t:ℝ)) ≤ (1 + Ideal.Byte.extra a seed A slack m n) * meanLimit N m slack :=
  Ideal.Byte.stopped_charge a seed A slack m n N budget room

theorem permutation_checkpoint_stopped_loss :
    (𝔼 i, 𝔼 t, Ideal.Byte.failure A (Ideal.Byte.initial a seed slack m) (rerun a seed A slack m) n i t) ≤
      retryCharge N m slack + (𝔼 i, aliasLoss A (Ideal.Byte.initial a seed slack m) (rerun a seed A slack m) i) +
        (𝔼 i, Ideal.Byte.allowance A (Ideal.Byte.initial a seed slack m) (rerun a seed A slack m) n i) :=
  Ideal.Byte.stopped_loss a seed A slack m n N budget room

end ProtogaLattice.Claims.Security
