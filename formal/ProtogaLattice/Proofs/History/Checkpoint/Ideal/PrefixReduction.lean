import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PrefixMachine
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConfirmReduction

/-! # Output games for machines given the stopped prefixes on the original trials -/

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

variable {b : ℕ} (F : Family b) (slack m n N d L B s h ticks : ℕ)
local notation "width" => randomWidth B s h
local notation "selector" => takeReport slack m n N d L B s h ticks
local notation "reports" => entriesOf F selector
local notation "input" => prefixInput F slack m n N d L B s h
open Rows.Sampler (limitedLoss bitMean widthMean pricedMean)
open Restoration (finiteLoss gammaMean)
open PhysicalBitProgram PhysicalRecursiveStage AdaptiveChildStage
attribute [local irreducible] scoreBits readerProfile kernelOf digestOf openings average
  prefixInput prefixMean

def PrefixBound (p : Charge)
    (win : ∀ {a seed}, Option (Submission a seed) → List Bool → Prop) (loss : ℝ) : Prop :=
  ∀ out, Nonempty (ObservedMachine p input out) → scoreBits F width out win ≤ loss

theorem prefix_report (budget : Guarded F N) (enough : confirmedLimit N n L B s h ≤ ticks) :
    packed ∘ reports = (fun xs => ((recoverPrefix F slack m n N d L B s h ticks xs).map
      (packed ∘ asEntry)).getD []) ∘ input := by
  funext x
  rw [Function.comp_apply,Function.comp_apply,prefix_reconstruct F slack m n N d L B s h ticks budget enough]
  rfl

attribute [local irreducible] entriesOf takeReport

theorem prefix_reduction (budget : Guarded F N) (room : N < Params.v1Modulus^5)
    (enough : confirmedLimit N n L B s h ≤ ticks) {p : Charge} {ε δ : ℝ}
    (run : ObservedMachine p input (packed ∘ reports))
    (sis : PrefixBound F slack m n N d L B s h (readerProfile p kernelReader) VectorWin ε)
    (hash : PrefixBound F slack m n N d L B s h (readerProfile p digestReader) DigestWin δ) :
    average F acceptedMass - (limitedLoss N slack m n d L B + finiteLoss N s h) - ε - δ ≤
      openings F slack m n N d L B s h ticks := by
  obtain ⟨ker,dig⟩ := confirmed_scores F slack m n N d L B s h ticks budget
  have k := ker.trans_le (sis _ (kernel_machine run))
  have r := dig.trans_le (hash _ (digest_machine run))
  exact (sub_le_sub (sub_le_sub le_rfl k) r).trans
    (seed_bound F slack m n N d L B s h ticks budget room enough)

set_option exponentiation.threshold 1024 in
theorem prefix_costs :
    expectedExtra (2^20) (2^32) 16 2 16 < 2^55 ∧
    expectedExtra (2^20) (2^142) 16 3 16 < 2^55 := by
  norm_num [expectedExtra,expectedCalls,gammaMean,bitMean,widthMean,pricedMean,replayCalls,
    replayDraws,inflation,CheckpointBlockChosen.capacityLoss,Params.v1Modulus_eq]

section
attribute [local irreducible] randomWidth forwardLimit confirmedLimit limitedLoss finiteLoss PrefixBound
variable (budget : ProducerBound F 978961)
include budget

theorem short_prefix_mean :
    prefixMean F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) < b + (2:ℝ)^55 := by
  exact (prefix_mean F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32)
    (guarded F budget) (by decide +kernel) (by decide +kernel)).trans_lt
    (add_lt_add_right prefix_costs.1 _)

theorem short_prefix_reduction {p : Charge} {ε δ : ℝ}
    (run : ObservedMachine p (prefixInput F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32))
      (packed ∘ entriesOf F (takeReport 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) (2^68))))
    (sis : PrefixBound F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32)
      (readerProfile p kernelReader) VectorWin ε)
    (hash : PrefixBound F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32)
      (readerProfile p digestReader) DigestWin δ) :
    average F acceptedMass - 3/2000 - ε - δ ≤
      openings F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) (2^68) :=
  (sub_le_sub (sub_le_sub (sub_le_sub le_rfl Rows.Sampler.packet_margin.2.le) le_rfl) le_rfl).trans
    (prefix_reduction F 16 (2^32) (2^32) (2^20) 2 (2^55) (2^64-144*2^32) 16 (2^32) (2^68)
      (guarded F budget) (by decide +kernel) Rows.Sampler.observed_limits.2.1.le run sis hash)

theorem long_prefix_mean :
    prefixMean F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) < b + (2:ℝ)^55 := by
  exact (prefix_mean F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)
    (guarded F budget) (by decide +kernel) (by decide +kernel)).trans_lt
    (add_lt_add_right prefix_costs.2 _)

theorem long_prefix_reduction {p : Charge} {ε δ : ℝ}
    (run : ObservedMachine p (prefixInput F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136))
      (packed ∘ entriesOf F (takeReport 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^161))))
    (sis : PrefixBound F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)
      (readerProfile p kernelReader) VectorWin ε)
    (hash : PrefixBound F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136)
      (readerProfile p digestReader) DigestWin δ) :
    average F acceptedMass - 1/2^100 - ε - δ ≤
      openings F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^161) :=
  (sub_le_sub (sub_le_sub (sub_le_sub le_rfl Rows.Sampler.random_guarded_loss.le) le_rfl) le_rfl).trans
    (prefix_reduction F 16 (2^142) (2^142) (2^20) 3 (2^147) (2^158+2^151) 16 (2^136) (2^161)
      (guarded F budget) (by decide +kernel) HistoryHonest.confirmed_limits.1.le run sis hash)

end

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
