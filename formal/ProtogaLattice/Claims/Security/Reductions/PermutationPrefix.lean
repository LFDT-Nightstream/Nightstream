import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PrefixReduction

/-! # Confirmed reports from two framed prefixes and a forward log -/

namespace ProtogaLattice.Claims.Security
open Protocols.IVC Exec Exec.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
open Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Lazy Lazy.Delivery
open Lazy.Delivery.Confirmed (prefixInput outcome recoverPrefix entriesOf takeReport openings prefixMean
  reads readCharge seedTapeLog PrefixBound)
open Rows.Sampler (randomWidth confirmedLimit forwardLimit limitedLoss)
open Restoration (finiteLoss)
open PhysicalBitProgram PhysicalRecursiveStage AdaptiveChildStage
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] readerProfile scoreBits prefixInput entriesOf takeReport
  acceptedMass openings average prefixMean randomWidth forwardLimit confirmedLimit limitedLoss finiteLoss
set_option maxRecDepth 8192

section
variable {b : ℕ} (F : Family b) (slack m n N d L B s h ticks : ℕ)

theorem permutation_prefix_limit (x : Trial b (randomWidth B s h)) :
    (prefixInput F slack m n N d L B s h x).length ≤
      258 + b + 2 * randomWidth B s h + 2048 * forwardLimit N L s h :=
  Confirmed.prefix_limit F slack m n N d L B s h x

theorem permutation_prefix_recover (budget : Guarded F N)
    (enough : confirmedLimit N n L B s h ≤ ticks) (x : Trial b (randomWidth B s h)) :
    recoverPrefix F slack m n N d L B s h ticks (prefixInput F slack m n N d L B s h x) =
      some (outcome F slack m n N d L B s h ticks x) :=
  Confirmed.prefix_reconstruct F slack m n N d L B s h ticks budget enough x

theorem permutation_prefix_report (budget : Guarded F N) (enough : confirmedLimit N n L B s h ≤ ticks) :
    packed ∘ entriesOf F (takeReport slack m n N d L B s h ticks) =
      (fun xs => ((recoverPrefix F slack m n N d L B s h ticks xs).map
        (packed ∘ Confirmed.asEntry)).getD []) ∘ prefixInput F slack m n N d L B s h :=
  Confirmed.prefix_report F slack m n N d L B s h ticks budget enough

theorem permutation_prefix_readers (limit : ℕ) (bound : prefixMean F slack m n N d L B s h ≤ limit) :
    Nonempty (ObservedMachine (readCharge (.fst .input) limit) (prefixInput F slack m n N d L B s h)
      (Prod.fst ∘ reads F slack m n N d L B s h)) ∧
    Nonempty (ObservedMachine (readCharge (.fst (.snd .input)) limit) (prefixInput F slack m n N d L B s h)
      (Prod.snd ∘ reads F slack m n N d L B s h)) ∧
    Nonempty (ObservedMachine (readCharge (.snd (.snd .input)) limit) (prefixInput F slack m n N d L B s h)
      (seedTapeLog F slack m n N d L B s h)) :=
  Confirmed.prefix_readers F slack m n N d L B s h limit bound

end

section
variable {b : ℕ} (F : Family b) (budget : ProducerBound F 978961)
include budget

theorem permutation_prefix_short_mean :
    prefixMean F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) < b + (2:ℝ)^55 :=
  Confirmed.short_prefix_mean F budget

theorem permutation_prefix_short_reduction {p : Charge} {ε δ : ℝ}
    (run : ObservedMachine p (prefixInput F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32))
      (packed ∘ entriesOf F (takeReport 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) (2^68))))
    (sis : PrefixBound F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32)
      (readerProfile p kernelReader) VectorWin ε)
    (hash : PrefixBound F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32)
      (readerProfile p digestReader) DigestWin δ) :
    average F acceptedMass - 3/2000 - ε - δ ≤
      openings F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) (2^68) :=
  Confirmed.short_prefix_reduction F budget run sis hash

theorem permutation_prefix_long_mean :
    prefixMean F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) < b + (2:ℝ)^55 :=
  Confirmed.long_prefix_mean F budget

theorem permutation_prefix_long_reduction {p : Charge} {ε δ : ℝ}
    (run : ObservedMachine p (prefixInput F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136))
      (packed ∘ entriesOf F (takeReport 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^161))))
    (sis : PrefixBound F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)
      (readerProfile p kernelReader) VectorWin ε)
    (hash : PrefixBound F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)
      (readerProfile p digestReader) DigestWin δ) :
    average F acceptedMass - 1/2^100 - ε - δ ≤
      openings F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^161) :=
  Confirmed.long_prefix_reduction F budget run sis hash

end

end ProtogaLattice.Claims.Security
