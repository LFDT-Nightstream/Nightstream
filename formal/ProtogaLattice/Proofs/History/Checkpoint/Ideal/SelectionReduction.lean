import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SelectionOutcome

/-! # Seeded opening guarantees including the indexed clock and its timeout -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointGamma (E)
open SeededRecursiveUpdate (Seed)
open Rows.Sampler (randomWidth confirmedRun confirmedLimit confirmPlan forwardLimit confirmedRate)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

open PhysicalBitProgram PhysicalRecursiveStage AdaptiveChildStage
variable {b : ℕ} (F : Family b)

open Rows.Sampler (selection_limits longSlack long_reserve selection_guarded_loss)
attribute [local irreducible] readerProfile scoreBits prefixInput answerInput answerReport indexedOpenings
  prefixMean answerMean answerOpenings openings acceptedMass average randomWidth forwardLimit confirmedLimit
  Rows.Sampler.timeoutLoss Rows.Sampler.limitedLoss Restoration.finiteLoss
set_option maxRecDepth 8192

theorem charge_timeout {accepted rate limited error extra target ε δ : ℝ}
    (original : accepted - error - ε - δ ≤ rate) (clock : rate - extra ≤ limited)
    (small : error + extra < target) :
    accepted - target - ε - δ ≤ limited := by linarith

section
variable (budget : ProducerBound F 978961)
include budget

theorem short_selection_reduction {p : Charge} {ε δ : ℝ}
    (run : ObservedMachine p (answerInput F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32))
      (answerReport F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) ∘
        answerInput F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32)))
    (sis : PrefixBound F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32)
      (readerProfile (withAnswers b (b+2^55) (b+2^54) p) kernelReader) VectorWin ε)
    (hash : PrefixBound F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32)
      (readerProfile (withAnswers b (b+2^55) (b+2^54) p) digestReader) DigestWin δ) :
    average F acceptedMass - 3/2000 - ε - δ ≤
      indexedOpenings F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) (2^69) := by
  rw [indexed_rate_eq F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) (2^69)
    (guarded F budget) selection_limits.2.1.le]
  exact short_answer_reduction F budget run sis hash

theorem long_selection_reduction {p : Charge} {ε δ : ℝ}
    (run : ObservedMachine p (answerInput F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136))
      (answerReport F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) ∘
        answerInput F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)))
    (sis : PrefixBound F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)
      (readerProfile (withAnswers b (b+2^55) (b+2^55) p) kernelReader) VectorWin ε)
    (hash : PrefixBound F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)
      (readerProfile (withAnswers b (b+2^55) (b+2^55) p) digestReader) DigestWin δ) :
    average F acceptedMass - 1/2^100 - ε - δ ≤
      indexedOpenings F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^165) := by
  rw [answer_report F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (confirmedLimit (2^20) (2^142) (2^147) (2^158+2^151) 16 (2^136))
    (guarded F budget) le_rfl] at run
  obtain ⟨full⟩ := from_answers F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)
    (U := b+2^55) (V := b+2^55) (by simpa only [Nat.cast_add,Nat.cast_pow,Nat.cast_ofNat] using (long_prefix_mean F budget).le)
    (by simpa only [Nat.cast_add,Nat.cast_pow,Nat.cast_ofNat] using (long_answer_mean F budget).le) run
  have original := prefix_reduction F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)
    (confirmedLimit (2^20) (2^142) (2^147) (2^158+2^151) 16 (2^136))
    (guarded F budget) (by decide +kernel) le_rfl full sis hash
  have clock := indexed_loss F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^165)
    (guarded F budget) (by decide +kernel) (longSlack 165) long_reserve.1 long_reserve.2
  have small := selection_guarded_loss.2.2
  exact charge_timeout original clock small

end

theorem selection_reference (choice : Seed → Word b → Fin 4 → Fin Params.v1Modulus)
    (i : ℕ) (hi : i < 64) :
    let A := HistoryHonest.afterSetup choice i
    ProducerBound A 978961 ∧ average A acceptedMass = 1 ∧
      1 - 3/2000 < indexedOpenings A 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) (2^69) ∧
      1 - 1/2^100 < indexedOpenings A 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^165) := by
  obtain ⟨g,a,r,_⟩ := answer_reference choice i hi
  refine ⟨g,a,r.trans_eq (indexed_rate_eq _ _ _ _ _ _ _ _ _ _ _ (guarded _ g) selection_limits.2.1.le).symm,?_⟩
  have original := HistoryHonest.setup_openings choice i hi (2^142) (2^142) 3 (2^147)
    (2^158+2^151) (2^136) (confirmedLimit (2^20) (2^142) (2^147) (2^158+2^151) 16 (2^136))
    (1/2^100 - Rows.Sampler.timeoutLoss (2^20) 16 (longSlack 165)) le_rfl
    (lt_sub_iff_add_lt.mpr selection_guarded_loss.2.2)
  have clock := indexed_loss (HistoryHonest.afterSetup choice i) 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^165)
    (guarded _ g) (by decide +kernel) (longSlack 165) long_reserve.1 long_reserve.2
  rw [sub_sub_eq_add_sub,add_sub_right_comm] at original
  exact (lt_sub_iff_add_lt.mpr original).trans_le clock

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
