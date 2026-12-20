import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConfirmFamily
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConfirmProfiles
import ProtogaLattice.Proofs.History.Checkpoint.Honest.Confirm

/-! # Two seeded reductions at the derived producer and reader budgets -/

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
set_option maxRecDepth 8192


open PhysicalBitProgram PhysicalRecursiveStage AdaptiveChildStage
attribute [local irreducible] randomWidth forwardLimit confirmedLimit Rows.Sampler.limitedLoss Restoration.finiteLoss
attribute [local irreducible] readerProfile scoreBits watchConfirmed entriesOf takeReport
  acceptedMass openings average calls logLength
variable {b : ℕ} (F : Family b) (budget : ProducerBound F 978961)
include budget

theorem short_observer :
    calls F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) < 2^42 ∧
      logLength F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) < 2^53 := by
  have h := (calls_bound F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32)
    (guarded F budget) (by decide +kernel) (by decide +kernel)).trans_lt Rows.Sampler.observed_means.1
  refine ⟨h,?_⟩
  rw [log_length]
  exact (mul_lt_mul_of_pos_left h (by norm_num : (0:ℝ) < 2048)).trans_le (by norm_num)

theorem short_reduction {p : Charge} {ε δ : ℝ}
    (run : ObservedMachine p (observed (watchConfirmed F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32)))
      (packed ∘ entriesOf F (takeReport 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) (2^68))))
    (sis : ReporterBound F (randomWidth (2^64-144*2^32) 16 (2^32)) (watchConfirmed F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32))
      (readerProfile p kernelReader) VectorWin ε)
    (hash : ReporterBound F (randomWidth (2^64-144*2^32) 16 (2^32)) (watchConfirmed F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32))
      (readerProfile p digestReader) DigestWin δ) :
    average F acceptedMass - 3/2000 - ε - δ ≤
      openings F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) (2^68) :=
  (sub_le_sub (sub_le_sub (sub_le_sub le_rfl Rows.Sampler.packet_margin.2.le) le_rfl) le_rfl).trans
    (reduction F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) (2^68)
      (guarded F budget) (by decide +kernel) Rows.Sampler.observed_limits.2.1.le run sis hash)

theorem long_observer :
    calls F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) < 2^42 ∧
      logLength F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) < 2^53 := by
  have h := (calls_bound F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)
    (guarded F budget) (by decide +kernel) (by decide +kernel)).trans_lt Rows.Sampler.observed_means.2
  refine ⟨h,?_⟩
  rw [log_length]
  exact (mul_lt_mul_of_pos_left h (by norm_num : (0:ℝ) < 2048)).trans_le (by norm_num)

theorem long_reduction {p : Charge} {ε δ : ℝ}
    (run : ObservedMachine p (observed (watchConfirmed F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)))
      (packed ∘ entriesOf F (takeReport 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^161))))
    (sis : ReporterBound F (randomWidth (2^158+2^151) 16 (2^136)) (watchConfirmed F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136))
      (readerProfile p kernelReader) VectorWin ε)
    (hash : ReporterBound F (randomWidth (2^158+2^151) 16 (2^136)) (watchConfirmed F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136))
      (readerProfile p digestReader) DigestWin δ) :
    average F acceptedMass - 1/2^100 - ε - δ ≤
      openings F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^161) :=
  (sub_le_sub (sub_le_sub (sub_le_sub le_rfl Rows.Sampler.random_guarded_loss.le) le_rfl) le_rfl).trans
    (reduction F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^161)
      (guarded F budget) (by decide +kernel) HistoryHonest.confirmed_limits.1.le run sis hash)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
