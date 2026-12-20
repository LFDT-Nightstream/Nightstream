import ProtogaLattice.Proofs.History.Checkpoint.Ideal.BatchEvidence

/-! # Simultaneous replay for one batch of indexed submissions -/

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
open Ideal.Byte.Lazy Ideal.Byte.Lazy.Delivery CheckpointBlockExposure

variable (a : Application) (seed : List UInt8) (B : Ideal.Byte.Batch a seed)
set_option maxRecDepth 4096
attribute [local irreducible] anyMiss sharedLoss batchPairs batchAcceptance batchKernel batchDigest

theorem permutation_history_stage_count (S : ℕ) (bound : MixedBound B S)
    (ops : File a seed → Exec.Transcript) (site : EligibleSite a seed ops) (p : World) :
    (sharedKeys a seed (projection a seed B) ops p).card ≤ S + 64 :=
  Ideal.Byte.batch_stage_count a seed B S bound ops site p

theorem permutation_history_reads (S : ℕ) (bound : MixedBound B S)
    (room : S + 69615 < Params.v1Modulus^5) (g : Fin 64 → Predictor seed) :
    (∑ i, predictedRate a seed (projection a seed B i) (g i)) ≤ predictionFee (S + 69615) :=
  Ideal.Byte.batch_reads a seed B S bound room g

theorem permutation_history_shared (A : Fin 64 → Producer a seed) (slack m n N k cap : ℕ)
    (indexed : IndexedRows a seed A)
    (budget : ∀ i, MixedBound (CheckpointPermutation.guard a seed (verified a seed (A i))) N)
    (room : N < Params.v1Modulus^5) (cover : StageBudget a seed A N) :
    anyMiss a seed A slack m n N k cap ≤ sharedLoss slack m n N k cap :=
  Ideal.Byte.Lazy.shared_miss a seed A slack m n N k cap indexed budget room cover

theorem permutation_history_short (budget : MixedBound B 978961) :
    anyMiss a seed (projection a seed B) 16 (2^32) (2^32) (2^20) 4 (2^83) < 47/500 :=
  Ideal.Byte.Lazy.batch_short a seed B budget

theorem permutation_history_long (budget : MixedBound B 978961) :
    anyMiss a seed (projection a seed B) 16 (2^142) (2^142) (2^20) 4 (2^184) < 1/2^100 :=
  Ideal.Byte.Lazy.batch_long a seed B budget

theorem permutation_history_account (slack m n N k cap : ℕ) :
    batchAcceptance a seed B ≤ batchPairs a seed B slack m n N k cap +
      batchKernel a seed B slack m n N k cap + batchDigest a seed B slack m n N k cap +
      anyMiss a seed (projection a seed B) slack m n N k cap :=
  Ideal.Byte.Lazy.Delivery.batch_account a seed B slack m n N k cap

theorem permutation_history_pairs (budget : MixedBound B 978961)
    (accepts : 1/2 ≤ batchAcceptance a seed B) :
    203/500 < batchPairs a seed B 16 (2^32) (2^32) (2^20) 4 (2^83) +
      batchKernel a seed B 16 (2^32) (2^32) (2^20) 4 (2^83) +
      batchDigest a seed B 16 (2^32) (2^32) (2^20) 4 (2^83) :=
  Ideal.Byte.Lazy.Delivery.batch_short_pairs a seed B budget accepts

end ProtogaLattice.Claims.Security
