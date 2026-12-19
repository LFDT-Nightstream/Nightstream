import ProtogaLattice.Proofs.History.Checkpoint.Ideal.HistoryAllowance
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PublicMachines

/-! # One-step extraction from uniform bits and a bounded forward observer -/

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

open Ideal.Byte.Lazy
open CheckpointFullOutput
open Ideal.Byte.Lazy.Delivery PhysicalBitProgram PhysicalRecursiveStage AdaptiveChildStage
open CheckpointPhysicalReport (Acc Kernel)

open CheckpointPairFuel (limit)
variable {b : ℕ} (F : Delivery.Family b) (slack m n N k cap h : ℕ)
set_option maxRecDepth 4096
attribute [local irreducible] reportProgram Delivery.returned simMass digestChance kernelChance readerProfile average

theorem permutation_observer_reconstruct (budget : Guarded F N) (x : Trial b cap) :
    replayBits F slack m n N k cap (observed (Delivery.watch F slack m N cap) x) = some (checkedEntry F slack m n N k cap x) :=
  Ideal.Byte.Lazy.Delivery.reconstruct F slack m n N k cap budget x

theorem permutation_observer_width (x : Trial b cap) :
    (observed (Delivery.watch F slack m N cap) x).length ≤ 256 + b + cap + 2048*(3*N + 1 + m*(2*N)) :=
  Ideal.Byte.Lazy.Delivery.watch_width F slack m N cap x

theorem permutation_observer_short_price (budget : ProducerBound F 978961) :
    queryMean F 16 (2^32) (2^20) (2^83) < 2^42 ∧
    logMean F 16 (2^32) (2^20) (2^83) < 2^53 :=
  Ideal.Byte.Lazy.Delivery.short_price F budget

theorem permutation_observer_long_price (budget : ProducerBound F 978961) :
    queryMean F 16 (2^142) (2^20) (2^178) < 2^42 ∧
    logMean F 16 (2^142) (2^20) (2^178) < 2^53 :=
  Ideal.Byte.Lazy.Delivery.long_price F budget

theorem permutation_observer_length {b cap J h : ℕ} (x : FiniteTrial b cap J h) :
    (rawTrial x).length = 256 + b + cap + 1024*h*J :=
  Ideal.Byte.Lazy.Delivery.raw_length x

theorem permutation_observer_read {b cap J h : ℕ} (x : FiniteTrial b cap J h) : readRaw b cap J h (rawTrial x) = some x :=
  Ideal.Byte.Lazy.Delivery.read_raw x

theorem permutation_observer_real (budget : Guarded F N) (x : FiniteTrial b cap (limit N m) h) (e : CheckedEntry) (got : finiteRun F slack m n N k cap h x = some e) :
    e.2.1 = List.ofFn x.1 ∧ FromRow e.2.2.1 e.2.2.2 ∧
      ∃ p : World, checkedEntry F slack m n N k cap (x.1,x.2.1,p,x.2.2.1) = e :=
  Ideal.Byte.Lazy.Delivery.finite_real F slack m n N k cap h budget x e got

theorem permutation_observer_transfer (budget : Guarded F N) :
    average F acceptedMass ≤ simMass F slack m n N k cap h hasPair + simMass F slack m n N k cap h hasKernel + simMass F slack m n N k cap h hasDigest +
      (seedMiss F slack m n N k cap + publicLoss F slack m N cap h) :=
  Ideal.Byte.Lazy.Delivery.simulated_evidence F slack m n N k cap h budget

theorem permutation_observer_short (budget : ProducerBound F 978961) :
    average F acceptedMass ≤ simMass F 16 (2^32) (2^32) (2^20) 4 (2^83) 4 hasPair +
      simMass F 16 (2^32) (2^32) (2^20) 4 (2^83) 4 hasKernel +
      simMass F 16 (2^32) (2^32) (2^20) 4 (2^83) 4 hasDigest + 3/2000 :=
  Ideal.Byte.Lazy.Delivery.short_evidence F budget

theorem permutation_observer_long (budget : ProducerBound F 978961) :
    average F acceptedMass ≤ simMass F 16 (2^142) (2^142) (2^20) 4 (2^178) 4 hasPair +
      simMass F 16 (2^142) (2^142) (2^20) 4 (2^178) 4 hasKernel +
      simMass F 16 (2^142) (2^142) (2^20) 4 (2^178) 4 hasDigest + 1/2^100 :=
  Ideal.Byte.Lazy.Delivery.long_evidence F budget

theorem permutation_observer_history_limit (room : N < Params.v1Modulus^5)
    (fits : 64 * returnBound N m n slack ≤ 1/(2:ℝ)^100) : N ≤ 17772 :=
  Ideal.Byte.uniform_history_limit N m n slack room fits

theorem permutation_observer_guard_limit (S : ℕ) (room : S + 69615 < Params.v1Modulus^5) :
    1/(2:ℝ)^100 < 64 * returnBound (S + 69615) m n slack :=
  Ideal.Byte.guarded_history_limit S m n slack room

variable {p : Charge} {ε δ : ℝ}
theorem permutation_observer_witness (budget : ProducerBound F 978961) (accept : 1/2 ≤ average F acceptedMass)
    (machine : ObservedMachine (τ := FiniteTrial b (2^83) (limit (2^20) (2^32)) 4) p rawTrial (reportProgram F 16 (2^32) (2^32) (2^20) 4 (2^83) 4 ∘ rawTrial))
    (sis : BitBound (readerProfile p kernelReader)
      (kernelChance (b := b) (cap := 2^83) (J := limit (2^20) (2^32)) (h := 4)) ε)
    (hash : BitBound (readerProfile p digestReader) (digestChance F 16 (2^32) (2^32) (2^20) 4 (2^83) 4) δ) :
    997/2000 - ε - δ ≤ simMass F 16 (2^32) (2^32) (2^20) 4 (2^83) 4 hasPair :=
  Ideal.Byte.Lazy.Delivery.bit_witness F budget accept machine sis hash

end ProtogaLattice.Claims.Security
