import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReportGames

/-! # Opening rates with a constructed reporter under both indexed deadlines -/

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

attribute [local irreducible] reporterCharge PrefixBound
variable (budget : ProducerBound F 978961)
include budget

theorem short_reporter {ε δ : ℝ}
    (sis : PrefixBound F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32)
      (reporterCharge F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) (b+2^55) (b+2^54)) VectorWin ε)
    (hash : PrefixBound F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32)
      (reporterCharge F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) (b+2^55) (b+2^54)) DigestWin δ) :
    average F acceptedMass - 3/2000 - ε - δ ≤
      indexedOpenings F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) (2^69) := by
  have original := game_reduction F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32)
    (guarded F budget) (by decide +kernel) (U := b+2^55) (V := b+2^54)
    (by simpa only [Nat.cast_add,Nat.cast_pow,Nat.cast_ofNat] using (short_prefix_mean F budget).le)
    (by simpa only [Nat.cast_add,Nat.cast_pow,Nat.cast_ofNat] using (short_answer_mean F budget).le) sis hash
  rw [indexed_rate_eq F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) (2^69)
    (guarded F budget) selection_limits.2.1.le,
    answer_rate F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) (confirmedLimit (2^20) (2^32) (2^55) (2^64-144*2^32) 16 (2^32)) (guarded F budget) le_rfl]
  exact (sub_le_sub (sub_le_sub (sub_le_sub le_rfl Rows.Sampler.packet_margin.2.le) le_rfl) le_rfl).trans
    original

theorem long_reporter {ε δ : ℝ}
    (sis : PrefixBound F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)
      (reporterCharge F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (b+2^55) (b+2^55)) VectorWin ε)
    (hash : PrefixBound F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)
      (reporterCharge F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (b+2^55) (b+2^55)) DigestWin δ) :
    average F acceptedMass - 1/2^100 - ε - δ ≤
      indexedOpenings F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^165) := by
  have original := game_reduction F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)
    (guarded F budget) (by decide +kernel) (U := b+2^55) (V := b+2^55)
    (by simpa only [Nat.cast_add,Nat.cast_pow,Nat.cast_ofNat] using (long_prefix_mean F budget).le)
    (by simpa only [Nat.cast_add,Nat.cast_pow,Nat.cast_ofNat] using (long_answer_mean F budget).le) sis hash
  have clock := indexed_loss F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^165)
    (guarded F budget) (by decide +kernel) (longSlack 165) long_reserve.1 long_reserve.2
  have small := selection_guarded_loss.2.2
  exact charge_timeout original clock small

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
