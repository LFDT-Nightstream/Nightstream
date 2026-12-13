import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Proposals
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReadLoss

/-! # Acceptance-weighted replay loss at the selected final block -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockVisit CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointPairPresence (gain)
open CheckpointNestedBlock (win)
open CheckpointBlockChosen (capacityLoss)

noncomputable def replayLoss (N m slack : ℕ) : ℝ :=
  capacityLoss N + N * siteFee N m slack

theorem siteFee_nonneg (N m slack : ℕ) : 0 ≤ siteFee N m slack := by
  unfold siteFee inflation replayAtom
  positivity

theorem site_failure {x : Block} {h : List (Block × Block)} {α : Type}
    (p₀ : Completion h) (f : x ∉ h.map Prod.fst) (fits : h.length < Q^5)
    (read : World → Option α) (slack m N : ℕ) (size : h.length ≤ N) (room : N < Q^5) :
    (𝔼 p : Completion h, win (read p.val)) -
      (𝔼 p : Completion h, 𝔼 bits, win (branch f fits read slack m bits p.val)) ≤ siteFee N m slack := by
  let test := fun w => (read w).isSome
  have per (p : Completion h) : win (read p.val) - (𝔼 bits, win (branch f fits read slack m bits p.val)) ≤
      siteFee N m slack * fixedRuns f fits test (m+1) p := by
    simp_rw [branch_win]
    unfold win
    cases ok : (read p.val).isSome with
    | false =>
      have no : test (own x h p fits).val = false := ok
      simp [fixedRuns,localRuns,no]
    | true =>
      rw [← CheckpointBlockChosen.attempt_cost p f fits read ok (m+1)]
      have miss := trial_miss p f fits read slack m size room
      rw [expect_sub_distrib,Fintype.expect_const] at miss
      simpa only [win,ite_true] using miss
  rw [← expect_sub_distrib]
  apply le_trans (expect_le_expect fun p _ => per p)
  rw [← Finset.mul_expect]
  exact mul_le_of_le_one_right (siteFee_nonneg ..) (fixedRetry p₀ f fits test (m+1)).2

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Q^5)
include budget room

theorem replay_miss :
    (𝔼 i, unpaired A (initial a seed slack m) (rerun a seed A slack m) i) ≤ replayLoss N m slack := by
  have recov := recovery a seed A (gain a seed slack m)
    (fun x next h fresh fits p => expect_le univ_nonempty (fun u _ =>
      CheckpointFourRate.branch_le p fresh fits (report a seed x next h) slack m u))
    _ (siteFee_nonneg N m slack) N budget room (fun x next h fresh fits live size =>
      site_failure live.some fresh fits (report a seed x next h) slack m N size room)
  have h := recov.trans (expect_le_expect fun p _ => measured_pairs a seed A slack m p)
  rw [← univ_product_univ,expect_product]
  simp only [first_loss,expect_sub_distrib,Fintype.expect_const]
  unfold replayLoss
  linarith only [h]

theorem replay_failure :
    (𝔼 i, 𝔼 t, failure A (initial a seed slack m) (rerun a seed A slack m) n i t) ≤
      replayLoss N m slack + (𝔼 i, aliasLoss A (initial a seed slack m) (rerun a seed A slack m) i) +
      (timeoutLoss a seed A slack m n + readFee N * extra a seed A slack m n) := by
  refine le_trans (expect_le_expect fun i _ =>
    conditional_loss A (initial a seed slack m) (rerun a seed A slack m) n i) ?_
  simp only [expect_add_distrib]
  exact add_le_add (add_le_add (replay_miss a seed A slack m N budget room) le_rfl)
    (paid_reads a seed A slack m n N budget room)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
