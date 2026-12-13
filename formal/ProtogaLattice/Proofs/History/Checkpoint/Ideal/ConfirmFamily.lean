import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConfirmScores

/-! # Average the confirmed witness guarantee over the setup and the producer tape -/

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
local notation "observer" => watchConfirmed F slack m n N d L B s h
local notation "selector" => takeReport slack m n N d L B s h ticks
local notation "reports" => entriesOf F selector
open Rows.Sampler (limitedLoss)
open Restoration (finiteLoss)
open PhysicalBitProgram PhysicalRecursiveStage AdaptiveChildStage
attribute [local irreducible] Finset.expect result confirmedRun limitedLoss finiteLoss
  scoreBits readerProfile kernelOf digestOf openings average

variable (budget : Guarded F N)
include budget

theorem seed_bound (room : N < Params.v1Modulus^5)
    (enough : confirmedLimit N n L B s h ≤ ticks) :
    average F acceptedMass - (limitedLoss N slack m n d L B + finiteLoss N s h) -
      kernelOf F selector - digestOf F selector ≤ openings F slack m n N d L B s h ticks := by
  have joint := expect_le_expect (s := Finset.univ) fun z _ =>
    expect_le_expect (s := Finset.univ) fun t _ =>
      Rows.Sampler.confirmed_witnesses (F z t).1 (List.ofFn z) (F z t).2
        slack m n N d L B s h ticks (budget z t) room enough
  simp only [expect_sub_distrib,Fintype.expect_const] at joint
  unfold kernelOf digestOf openings average acceptedMass
  exact joint

variable {p : Charge} {ε δ : ℝ}

theorem report_bounds
    (run : ObservedMachine p (observed observer) (packed ∘ reports))
    (sis : ReporterBound F width observer (readerProfile p kernelReader) VectorWin ε)
    (hash : ReporterBound F width observer (readerProfile p digestReader) DigestWin δ) :
    kernelOf F selector ≤ ε ∧ digestOf F selector ≤ δ := by
  rw [vector_score,digest_score F selector (fun z t p w =>
    report_valid slack m n N d L B s h ticks _ _ _ (budget z t) p w)]
  exact ⟨sis _ (kernel_machine run),hash _ (digest_machine run)⟩

theorem reduction (room : N < Params.v1Modulus^5)
    (enough : confirmedLimit N n L B s h ≤ ticks)
    (run : ObservedMachine p (observed observer) (packed ∘ reports))
    (sis : ReporterBound F width observer (readerProfile p kernelReader) VectorWin ε)
    (hash : ReporterBound F width observer (readerProfile p digestReader) DigestWin δ) :
    average F acceptedMass - (limitedLoss N slack m n d L B + finiteLoss N s h) - ε - δ ≤
      openings F slack m n N d L B s h ticks := by
  obtain ⟨ker,dig⟩ := report_bounds F slack m n N d L B s h ticks budget run sis hash
  exact (sub_le_sub (sub_le_sub le_rfl ker) dig).trans
    (seed_bound F slack m n N d L B s h ticks budget room enough)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
