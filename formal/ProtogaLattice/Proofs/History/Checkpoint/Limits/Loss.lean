import ProtogaLattice.Proofs.History.Checkpoint.Recovery.HistoryLoss
import ProtogaLattice.Proofs.History.Checkpoint.Limits.History

/-! # Cumulative reached-fold loss from the original producer budget -/

namespace ProtogaLattice.Exec.IVC.CheckpointLimitedLoss
open CheckpointHistoryReplay CheckpointReachedPair CheckpointBlockWork CheckpointBlockChosen
  CheckpointLimitedPath LaneCost Finset Fintype
open scoped BigOperators
variable (setup : KeyInput) (schedule : ℕ → Limits)

noncomputable def stageCharge (c : Limits) (stage : Stage setup) (S : ℕ) : ℝ :=
  if checkedBudget setup S < Params.v1Modulus^5 then
    CheckpointHistoryLoss.charge setup c stage (checkedBudget setup S) else 1

open scoped Classical in
theorem stage_bound (c : Limits) (stage : Stage setup) (S : ℕ) (budget : MixedBound stage S) :
    (𝔼 p : World, 𝔼 b, if missed setup c stage b p then (1:ℝ) else 0) ≤ stageCharge setup c stage S := by
  unfold stageCharge
  split
  · exact CheckpointHistoryLoss.stage_loss setup c stage _ (CheckpointReachedBudget.checked setup stage S budget) ‹_›
  · calc
      _ ≤ 𝔼 _ : World, 𝔼 _ : c.Tape, (1:ℝ) := by
        exact expect_le_expect fun _ _ => expect_le_expect fun _ _ => by split <;> norm_num
      _ = _ := by simp

noncomputable def total : (d : ℕ) → Stage setup → ℕ → ℝ
  | 0, _, _ => 0
  | d+1, stage,S => stageCharge setup (schedule d) stage S +
    𝔼 bits, total d (next setup stage S (schedule d).slack (schedule d).inner bits) (nextBound setup S (schedule d).inner)

open scoped Classical in
theorem cumulative (d : ℕ) (stage : Stage setup) (S : ℕ) (budget : MixedBound stage S) :
    (𝔼 p : World, 𝔼 tape : Tapes schedule d,
      if CheckpointLimitedHistory.occurs setup schedule (missed setup) d stage S tape p then (1:ℝ) else 0) ≤ total setup schedule d stage S := by
  classical
  induction d generalizing stage S with
  | zero => simp [CheckpointLimitedHistory.occurs,total]
  | succ d ih =>
    let advance := fun b => next setup stage S (schedule d).slack (schedule d).inner b
    let nextS := nextBound setup S (schedule d).inner
    let atRoot := fun p b => if missed setup (schedule d) stage b p then (1:ℝ) else 0
    let below := fun p b r => if CheckpointLimitedHistory.occurs setup schedule (missed setup) d (advance b) nextS r p then (1:ℝ) else 0
    have point (p : World) (b : (schedule d).Tape) (r : Tapes schedule d) :
        (if CheckpointLimitedHistory.occurs setup schedule (missed setup) (d+1) stage S (b,r) p then (1:ℝ) else 0) ≤ atRoot p b + below p b r := by
      by_cases h : missed setup (schedule d) stage b p
      · have hit : CheckpointLimitedHistory.occurs setup schedule (missed setup) (d+1) stage S (b,r) p := Or.inl h
        simp [hit,atRoot,h,below]; split <;> norm_num
      · by_cases l : CheckpointLimitedHistory.occurs setup schedule (missed setup) d (advance b) nextS r p
        · have hit : CheckpointLimitedHistory.occurs setup schedule (missed setup) (d+1) stage S (b,r) p := Or.inr l
          simp [hit,atRoot,h,below,l]
        · have no : ¬ CheckpointLimitedHistory.occurs setup schedule (missed setup) (d+1) stage S (b,r) p := fun e => e.elim h l
          simp [no,atRoot,h,below,l]
    have all := expect_le_expect (s := univ) fun p _ => expect_le_expect (s := univ) fun b _ =>
      expect_le_expect (s := univ) fun r _ => point p b r
    simp only [expect_add_distrib,Fintype.expect_const] at all
    simp_rw [CheckpointHistoryLoss.tape_split schedule]
    apply all.trans
    change _ ≤ stageCharge setup (schedule d) stage S + 𝔼 b, total setup schedule d (advance b) nextS
    apply add_le_add (stage_bound setup (schedule d) stage S budget)
    rw [expect_comm]
    exact expect_le_expect fun b _ => ih (advance b) nextS (next_budget setup stage S _ _ b budget)

end ProtogaLattice.Exec.IVC.CheckpointLimitedLoss
