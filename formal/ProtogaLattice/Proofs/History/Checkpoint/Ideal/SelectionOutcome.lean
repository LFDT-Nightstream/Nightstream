import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SelectionLoss
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.AnswerReduction

/-! # Opening probability and packed output on the same seeded trials -/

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

open Rows.Sampler (selectionLimit indexedConfirmed indexedRate samplerReserve)
variable {b : ℕ} (F : Family b) (slack m n N d L B s h ticks : ℕ)

noncomputable def indexedOpenings : ℝ :=
  average F fun a seed A => indexedRate a seed A slack m n N d L B s h ticks
    (fun r e => Opens r (witnesses e))

noncomputable def indexedReport :=
  packed ∘ entriesOf F (fun a seed A p w =>
    (indexedConfirmed a seed A slack m n N d L B s h p w ticks).join.map Prod.snd)

attribute [local irreducible] indexedRate indexedConfirmed confirmedRun confirmedRate packed Finset.expect
variable (budget : Guarded F N)
include budget
local notation "cap" => confirmedLimit N n L B s h

theorem indexed_report (enough : selectionLimit N n L B s h ≤ ticks) :
    indexedReport F slack m n N d L B s h ticks =
      answerReport F slack m n N d L B s h ∘ answerInput F slack m n N d L B s h := by
  rw [answer_report F slack m n N d L B s h cap budget le_rfl]
  funext x
  simp only [indexedReport,Function.comp_apply,entriesOf,takeReport]
  rw [Rows.Sampler.selection_exact _ _ _ _ _ _ _ _ _ _ _ _ _ _ (budget x.1 x.2.1) ticks enough]

theorem indexed_rate_eq (enough : selectionLimit N n L B s h ≤ ticks) :
    indexedOpenings F slack m n N d L B s h ticks =
      answerOpenings F slack m n N d L B s h := by
  rw [answer_rate F slack m n N d L B s h cap budget le_rfl]
  unfold indexedOpenings openings average
  refine expect_congr rfl fun z _ => expect_congr rfl fun t _ => ?_
  exact Rows.Sampler.indexed_rate _ _ _ _ _ _ _ _ _ _ _ _ _ (budget z t) enough _

theorem indexed_loss (room : N < Params.v1Modulus^5) (U : ℕ) (pos : 0 < U)
    (enough : samplerReserve N n L B + U ≤ ticks) :
    openings F slack m n N d L B s h cap - Rows.Sampler.timeoutLoss N s U ≤
      indexedOpenings F slack m n N d L B s h ticks := by
  unfold indexedOpenings openings average
  rw [← Fintype.expect_const (ι := Seed) (Rows.Sampler.timeoutLoss N s U),← expect_sub_distrib]
  refine expect_le_expect fun z _ => ?_
  rw [← Fintype.expect_const (ι := Word b) (Rows.Sampler.timeoutLoss N s U),← expect_sub_distrib]
  refine expect_le_expect fun t _ => ?_
  exact Rows.Sampler.selection_loss _ _ _ _ _ _ _ _ _ _ _ _ _ (budget z t) U pos enough room _

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
