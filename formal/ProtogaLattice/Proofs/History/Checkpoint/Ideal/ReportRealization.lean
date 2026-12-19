import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReportOutput

/-! # Physical report production from projected permutation answers -/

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
local notation "packedOut" => answerReport F slack m n N d L B s h
attribute [local irreducible] prefixMean answerMean answerInput prefixInput confirmedLimit forwardLimit
  scoreBits gameBits

noncomputable def gameAnswer (xs : List Bool) :=
  ((replayAnswers F slack m n N d L B s h (forwardLimit N L s h) xs).map
    (gameBits ∘ asEntry)).getD []

local notation "emit" => gameAnswer F slack m n N d L B s h

attribute [local irreducible] result confirmedRun randomWidth
theorem report_replay (format : Entry → List Bool) (ticks : ℕ)
    (budget : Guarded F N) (enough : clock ≤ ticks) :
    format ∘ entriesOf F (takeReport slack m n N d L B s h ticks) =
      (fun xs => ((replayAnswers F slack m n N d L B s h (forwardLimit N L s h) xs).map
        (format ∘ asEntry)).getD []) ∘ answers := by
  funext x
  rw [Function.comp_apply,Function.comp_apply,replay_complete F slack m n N d L B s h ticks budget enough]
  rfl

theorem game_replay (budget : Guarded F N) :
    emit ∘ answers = gameBits ∘ entriesOf F selector :=
  (report_replay F slack m n N d L B s h gameBits clock budget le_rfl).symm

noncomputable def reporterCharge (U V : ℕ) :=
  withAnswers b U V ⟨Residual.control answers emit,V+1⟩

attribute [local irreducible] Residual.control gameAnswer answerReport

theorem reporter_price (U V : ℕ) :
    reporterCharge F slack m n N d L B s h U V =
      ⟨3*b+6993+Residual.control answers emit,U+4*V+7⟩ := by
  simp only [reporterCharge,withAnswers,sequenceCharge]
  apply congrArg₂ Charge.mk <;> ring

variable {U V : ℕ} (source : prefixMean F slack m n N d L B s h ≤ U)
  (target : answerMean F slack m n N d L B s h ≤ V)
include target

theorem packed_machine :
    Nonempty (ObservedMachine ⟨Residual.control answers packedOut,V+1⟩ answers
      (packedOut ∘ answers)) :=
  Residual.machine answers packedOut V (by unfold answerMean at target; exact target)

include source in
theorem game_produced (budget : Guarded F N) :
    Nonempty (ObservedMachine (reporterCharge F slack m n N d L B s h U V) input
      (gameBits ∘ entriesOf F selector)) := by
  obtain ⟨run⟩ := Residual.machine answers emit V (by unfold answerMean at target; exact target)
  rw [game_replay F slack m n N d L B s h budget] at run
  exact from_answers F slack m n N d L B s h (U := U) (V := V) source target run

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
