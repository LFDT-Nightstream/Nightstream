import ProtogaLattice.Proofs.History.Checkpoint.Ideal.WitnessProducer

/-! # One-step witness recovery and checked reports for the original accepted row -/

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

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n : ℕ)
open Ideal.Byte.Lazy
open CheckpointFullOutput
open Ideal.Byte.Lazy.Delivery PhysicalBitProgram PhysicalRecursiveStage AdaptiveChildStage
open CheckpointPhysicalReport (Acc Kernel)
variable (N k cap : ℕ)

theorem permutation_witness_pair (p : World) (t : Lazy.Word cap) (pair : Delivery.Pair)
    (got : witnesses (delivered a seed A slack m n N k cap p t) = some pair) :
    ∃ r, Ideal.Byte.result A (Ideal.Byte.environment a seed p) = some r ∧ ValidPair a seed r.1 pair :=
  Ideal.Byte.Lazy.Delivery.delivered_pair a seed A slack m n N k cap p t pair got

theorem permutation_witness_digest (p : World) (t : Lazy.Word cap) :
    Collides (Ideal.Byte.result A (Ideal.Byte.environment a seed p)) (emitted a seed A slack m n N k cap p t) ↔
      CheckpointPhysicalOutcome.Digest a seed (emitted a seed A slack m n N k cap p t) :=
  Ideal.Byte.Lazy.Delivery.delivered_digest a seed A slack m n N k cap p t

theorem permutation_witness_partition :
    acceptedMass a seed A = witnessMass a seed A slack m n N k cap +
      (tapeMiss a seed A slack m n N k cap + kernelMass a seed A slack m n N k cap +
        digestMass a seed A slack m n N k cap) :=
  Ideal.Byte.Lazy.Delivery.partition a seed A slack m n N k cap

theorem permutation_witness_bound
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    acceptedMass a seed A ≤ witnessMass a seed A slack m n N k cap +
      (returnBound N m n slack + samplingFee N m k slack +
        workBound N m slack (bitPrice slack k) / ((cap:ℝ)+1) +
        kernelMass a seed A slack m n N k cap + digestMass a seed A slack m n N k cap) :=
  Ideal.Byte.Lazy.Delivery.witness_bound a seed A slack m n N k cap budget room

theorem permutation_witness_sizes (x y : Acc) (z : Kernel) :
    (rawReport (some (CheckpointPhysicalReport.encode (.digest x y)))).length = 253192 ∧
    (rawReport (some (CheckpointPhysicalReport.encode (.msis z)))).length = 2^31 + 8 :=
  Ideal.Byte.Lazy.Delivery.report_sizes x y z

variable {b : ℕ} (F : Delivery.Family b)

theorem permutation_witness_seeded :
    average F acceptedMass = seedWitness F slack m n N k cap +
      (seedMiss F slack m n N k cap + seedKernel F slack m n N k cap + seedDigest F slack m n N k cap) :=
  Ideal.Byte.Lazy.Delivery.seed_partition F slack m n N k cap

theorem permutation_witness_observed {J : ℕ} (obs : Observer b cap J) (x : Trial b cap) :
    (observed obs x).length ≤ 256 + b + cap + 2048*J :=
  Ideal.Byte.Lazy.Delivery.observed_size obs x

theorem permutation_witness_reports {J : ℕ} {obs : Observer b cap J} {p : Charge} {ε δ : ℝ}
    (run : ObservedMachine p (observed obs) (packed ∘ Delivery.record F slack m n N k cap))
    (sis : ReporterBound F cap obs (readerProfile p kernelReader) VectorWin ε)
    (hash : ReporterBound F cap obs (readerProfile p digestReader) DigestWin δ) :
    seedKernel F slack m n N k cap ≤ ε ∧ seedDigest F slack m n N k cap ≤ δ :=
  Ideal.Byte.Lazy.Delivery.report_bounds F slack m n N k cap run sis hash

set_option maxRecDepth 4096
attribute [local irreducible] seedMiss seedWitness seedKernel seedDigest average readerProfile
theorem permutation_witness_long (budget : Guarded F (2^20)) :
    seedMiss F 16 (2^142) (2^142) (2^20) 4 (2^178) ≤ 1/(2:ℝ)^100 :=
  Ideal.Byte.Lazy.Delivery.long_miss F budget

theorem permutation_witness_short (budget : Guarded F (2^20)) :
    seedMiss F 16 (2^32) (2^32) (2^20) 4 (2^83) ≤ 3/(2000:ℝ) :=
  Ideal.Byte.Lazy.Delivery.short_miss F budget

theorem permutation_witness_guard {S : ℕ} (budget : ProducerBound F S) :
    Guarded F (S + 69615) :=
  Ideal.Byte.Lazy.Delivery.guarded F budget

theorem permutation_witness_breadth (budget : ProducerBound F 978961) (accept : 1/2 ≤ average F acceptedMass) :
    8/33 ≤ average F outside :=
  Ideal.Byte.Lazy.Delivery.needs_breadth F budget accept

theorem permutation_witness_fixed {J : ℕ} {obs : Observer b (2^83) J} {p : Charge} {ε δ : ℝ}
    (budget : ProducerBound F 978961) (accept : 1/2 ≤ average F acceptedMass)
    (run : ObservedMachine p (observed obs) (packed ∘ Delivery.record F 16 (2^32) (2^32) (2^20) 4 (2^83)))
    (sis : ReporterBound F (2^83) obs (readerProfile p kernelReader) VectorWin ε)
    (hash : ReporterBound F (2^83) obs (readerProfile p digestReader) DigestWin δ) :
    997/2000 - ε - δ ≤ seedWitness F 16 (2^32) (2^32) (2^20) 4 (2^83) :=
  Ideal.Byte.Lazy.Delivery.producer_success F budget accept run sis hash

end ProtogaLattice.Claims.Security
