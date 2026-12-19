import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SelectionReduction

/-! # Timed selection through confirmation and the two seeded opening bounds -/

namespace ProtogaLattice.Claims.Security
open Protocols.IVC Exec Exec.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
open Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Lazy Lazy.Delivery
open Lazy.Delivery.Confirmed (prefixInput outcome openings prefixMean PrefixBound
  answerInput answerFrame answerMean forwardLog replayAnswers answerReport answerOpenings withAnswers)
open Rows.Sampler (randomWidth confirmedLimit forwardLimit)
open SeededRecursiveUpdate (Seed)
open CheckpointFullOutput (blockCodec)
open PhysicalBitProgram PhysicalRecursiveStage AdaptiveChildStage
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] readerProfile scoreBits prefixInput answerInput answerReport answerOpenings
  acceptedMass openings average prefixMean answerMean randomWidth forwardLimit confirmedLimit
set_option maxRecDepth 8192

open CheckpointBlockChosen (Producer World)
open CheckpointBlockWork (MixedBound)
open Rows.Sampler (indexedLimit indexedSampler compact indexedConfirmed confirmedRun selectionAllowance
  selectionLimit selectionMean samplerReserve limitedLoss longSlack)
open Confirmed (indexedOpenings indexedReport)

section
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d L B s h : ℕ)
variable (p : World) (w : Word (randomWidth B s h))
variable (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N)
include budget

theorem permutation_indexed_sampler (b : Word B) :
    ∃ used ≤ indexedLimit N n L B, ∀ ticks,
      indexedSampler a seed A slack m n N d L p B b ticks =
        if used ≤ ticks then some (compact a seed A slack m n N d L p B b) else none :=
  Rows.Sampler.indexed_cutoff a seed A slack m n N d L p budget B b

theorem permutation_indexed_confirmation :
    Restoration.confirmLimit N + Restoration.indexWork a seed A p ≤ Rows.Sampler.confirmationReserve N :=
  Rows.Sampler.confirmation_reserve a seed A N p budget

theorem permutation_indexed_cutoff :
    ∃ used ≤ selectionAllowance a seed A n N L B s h p w, ∀ ticks,
      indexedConfirmed a seed A slack m n N d L B s h p w ticks =
        if used ≤ ticks then
          confirmedRun a seed A slack m n N d L B s h p w (confirmedLimit N n L B s h)
        else none :=
  Rows.Sampler.selection_cutoff a seed A slack m n N d L B s h p w budget

theorem permutation_indexed_worst :
    selectionAllowance a seed A n N L B s h p w ≤ selectionLimit N n L B s h :=
  Rows.Sampler.selection_worst a seed A n N L B s h p w budget

theorem permutation_indexed_mean (room : N < Params.v1Modulus^5) :
    (𝔼 q : World, 𝔼 v, (selectionAllowance a seed A n N L B s h q v : ℝ)) ≤ selectionMean N n L B s :=
  Rows.Sampler.selection_mean a seed A n N L B s h budget room

theorem permutation_indexed_timeout (ticks U : ℕ) (pos : 0 < U)
    (enough : samplerReserve N n L B + U ≤ ticks) (room : N < Params.v1Modulus^5) :
    (𝔼 q : World, 𝔼 v, indicator (indexedConfirmed a seed A slack m n N d L B s h q v ticks ≠
      confirmedRun a seed A slack m n N d L B s h q v (confirmedLimit N n L B s h))) ≤
      Rows.Sampler.timeoutLoss N s U :=
  Rows.Sampler.selection_timeout a seed A slack m n N d L B s h ticks budget U pos enough room

end

theorem permutation_indexed_limits :
    2^68 < selectionLimit (2^20) (2^32) (2^55) (2^64-144*2^32) 16 (2^32) ∧
    selectionLimit (2^20) (2^32) (2^55) (2^64-144*2^32) 16 (2^32) < 2^69 ∧
    2^168 < selectionLimit (2^20) (2^142) (2^147) (2^158+2^151) 16 (2^136) ∧
    selectionLimit (2^20) (2^142) (2^147) (2^158+2^151) 16 (2^136) < 2^169 :=
  Rows.Sampler.selection_limits

theorem permutation_indexed_means :
    selectionMean (2^20) (2^32) (2^55) (2^64-144*2^32) 16 < 2^69 ∧
    selectionMean (2^20) (2^142) (2^147) (2^158+2^151) 16 < 2^162 :=
  Rows.Sampler.selection_means

theorem permutation_indexed_tail : Rows.Sampler.timeoutLoss (2^20) 16 (longSlack 165) < 1/2^112 :=
  Rows.Sampler.long_timeout

theorem permutation_indexed_margin :
    let base := limitedLoss (2^20) 16 (2^142) (2^142) 3 (2^147) (2^158+2^151) +
      Restoration.finiteLoss (2^20) 16 (2^136)
    1/2^100 < base + Rows.Sampler.timeoutLoss (2^20) 16 (2^160) ∧
    1/2^100 < base + Rows.Sampler.timeoutLoss (2^20) 16 (longSlack 164) ∧
    base + Rows.Sampler.timeoutLoss (2^20) 16 (longSlack 165) < 1/2^100 :=
  Rows.Sampler.selection_guarded_loss

section
variable {b : ℕ} (F : Family b) (slack m n N d L B s h ticks : ℕ)

theorem permutation_indexed_report (budget : Guarded F N) (enough : selectionLimit N n L B s h ≤ ticks) :
    indexedReport F slack m n N d L B s h ticks =
      answerReport F slack m n N d L B s h ∘ answerInput F slack m n N d L B s h :=
  Confirmed.indexed_report F slack m n N d L B s h ticks budget enough

theorem permutation_indexed_rate (budget : Guarded F N) (enough : selectionLimit N n L B s h ≤ ticks) :
    indexedOpenings F slack m n N d L B s h ticks = answerOpenings F slack m n N d L B s h :=
  Confirmed.indexed_rate_eq F slack m n N d L B s h ticks budget enough

end

section
variable {b : ℕ} (F : Family b) (budget : ProducerBound F 978961)
include budget

theorem permutation_indexed_short_reduction {p : Charge} {ε δ : ℝ}
    (run : ObservedMachine p (answerInput F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32))
      (answerReport F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) ∘
        answerInput F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32)))
    (sis : PrefixBound F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32)
      (readerProfile (withAnswers b (b+2^55) (b+2^54) p) kernelReader) VectorWin ε)
    (hash : PrefixBound F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32)
      (readerProfile (withAnswers b (b+2^55) (b+2^54) p) digestReader) DigestWin δ) :
    average F acceptedMass - 3/2000 - ε - δ ≤
      indexedOpenings F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) (2^69) :=
  Confirmed.short_selection_reduction F budget run sis hash

theorem permutation_indexed_long_reduction {p : Charge} {ε δ : ℝ}
    (run : ObservedMachine p (answerInput F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136))
      (answerReport F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) ∘
        answerInput F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)))
    (sis : PrefixBound F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)
      (readerProfile (withAnswers b (b+2^55) (b+2^55) p) kernelReader) VectorWin ε)
    (hash : PrefixBound F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)
      (readerProfile (withAnswers b (b+2^55) (b+2^55) p) digestReader) DigestWin δ) :
    average F acceptedMass - 1/2^100 - ε - δ ≤
      indexedOpenings F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^165) :=
  Confirmed.long_selection_reduction F budget run sis hash

end

theorem permutation_indexed_reference {b : ℕ} (choice : Seed → Word b → Fin 4 → Fin Params.v1Modulus)
    (i : ℕ) (hi : i < 64) :
    let A := HistoryHonest.afterSetup choice i
    ProducerBound A 978961 ∧ average A acceptedMass = 1 ∧
      1 - 3/2000 < indexedOpenings A 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) (2^69) ∧
      1 - 1/2^100 < indexedOpenings A 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^165) :=
  Confirmed.selection_reference choice i hi

end ProtogaLattice.Claims.Security
