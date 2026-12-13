import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReportRealization

/-! # Seeded games with the output machine constructed and charged -/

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
variable {b : ℕ} (F : Family b) (slack m n N d L B s h : ℕ)
local notation "width" => randomWidth B s h
local notation "clock" => confirmedLimit N n L B s h
local notation "selector" => takeReport slack m n N d L B s h clock
local notation "input" => prefixInput F slack m n N d L B s h
local notation "answers" => answerInput F slack m n N d L B s h
local notation "emit" => gameAnswer F slack m n N d L B s h
local notation "packedOut" => answerReport F slack m n N d L B s h
attribute [local irreducible] prefixMean answerMean answerInput prefixInput confirmedLimit forwardLimit
  scoreBits entriesOf takeReport
open Rows.Sampler (limitedLoss)
open Restoration (finiteLoss)
attribute [local irreducible] kernelOf digestOf openings average reporterCharge

theorem game_reduction (budget : Guarded F N) (room : N < Params.v1Modulus^5)
    {U V : ℕ} (source : prefixMean F slack m n N d L B s h ≤ U)
    (target : answerMean F slack m n N d L B s h ≤ V)
    {ε δ : ℝ}
    (sis : PrefixBound F slack m n N d L B s h (reporterCharge F slack m n N d L B s h U V) VectorWin ε)
    (hash : PrefixBound F slack m n N d L B s h (reporterCharge F slack m n N d L B s h U V) DigestWin δ) :
    average F acceptedMass - (limitedLoss N slack m n d L B + finiteLoss N s h) - ε - δ ≤
      openings F slack m n N d L B s h clock := by
  have run := game_produced F slack m n N d L B s h source target budget
  have k := (vector_covered F selector).trans (sis _ run)
  have r := (digest_covered F selector (fun z t p w =>
    report_valid slack m n N d L B s h clock _ _ _ (budget z t) p w)).trans (hash _ run)
  exact (sub_le_sub (sub_le_sub le_rfl k) r).trans
    (seed_bound F slack m n N d L B s h clock budget room le_rfl)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
