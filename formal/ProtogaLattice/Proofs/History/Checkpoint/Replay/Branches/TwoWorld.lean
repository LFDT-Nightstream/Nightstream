import ProtogaLattice.Proofs.History.Checkpoint.Fold.Residual
/-! # Fold residual identities for two accepting permutation transcripts -/

namespace ProtogaLattice.Exec.IVC.CheckpointFoldResidual
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointJointSum HistoryAddressResume HistoryByteSubmission CheckpointSupport
  HistoryJointOracle HistoryFoldCollision CheckpointRoundCausal Math Protocols Relations OracleComp
attribute [local instance] Circuit.fact_nonSquare_v1
variable (a : Application) (seed : List UInt8)

attribute [local irreducible] Params.nega64ChallengeSet
theorem two_world_weighted (H G : Oracle) (r t : Submission a seed)
    (hr : evalWithAnswerFn (answer H) (check a seed r) = true)
    (ht : evalWithAnswerFn (answer G) (check a seed t) = true)
    (key : HistoryAdaptiveFork.checkpoint a seed r.1 = HistoryAdaptiveFork.checkpoint a seed t.1)
    (ne : (CheckpointLeaf.read a seed H r).1 ≠ (CheckpointLeaf.read a seed G t).1)
    (earlier : r.1.running = t.1.running →
      ch a seed G t.1 = {ch a seed H r.1 with c := (ch a seed G t.1).c}) :
    let l := CheckpointLeaf.read a seed H r
    let v := CheckpointLeaf.read a seed G t
    let w := CheckpointPredecessor.candidate l v
    CheckpointTerminalRows.DigestCollision a seed r.1 t.1 ∨
      (weighted a seed H r.1 w.2 true = 0 ∧ weighted a seed H r.1 w.1 false =
        RqC.toRq (r.1.proof.F 0 * (ch a seed H r.1).αF)) := by
  intro l v w
  by_cases run : r.1.running = t.1.running
  · right
    have pr := HistoryCheckpointBytes.same_proof a seed r.1 t.1 key
    have eq := earlier run
    have σ := congrArg (fun c => c.σ) eq
    have αF := congrArg (fun c => c.αF) eq
    have δ := congrArg (fun c => c.δ) eq
    have βlo := congrArg (fun c => c.βlo) eq
    have ρ := congrArg (fun c => c.ρ) eq
    have lam := congrArg (fun c => c.lam) eq
    have same (z : CheckpointTrueRound.Witness) (b : Bool) : weighted a seed G t.1 z b = weighted a seed H r.1 z b := by
      simp only [weighted,witnessRow,σ,αF,δ,βlo,ρ,lam,← run,← pr]
    have unit := Params.nega64ChallengeSet.isUnit_sub _ (CheckpointLeaf.bounded a seed H r hr).1 _
      (CheckpointLeaf.bounded a seed G t ht).1 ne
    have first : l.2 = w.1 + l.1 • w.2 := (sub_add_cancel _ _).symm
    have second : v.2 = w.1 + v.1 • w.2 := by
      change v.2 = l.2 - l.1 • w.2 + v.1 • w.2
      have diff : (l.1-v.1) • w.2 = l.2-v.2 := by
        change (l.1-v.1) • (Ring.inverse (l.1-v.1) • _) = _
        rw [smul_smul,Ring.mul_inverse_cancel _ unit,one_smul]
      rw [sub_smul] at diff
      linear_combination (norm := abel) diff
    have left := affine a seed H r hr w.1 w.2 first
    have right := affine a seed G t ht w.1 w.2 second
    change weighted a seed G t.1 w.1 false + v.1 * weighted a seed G t.1 w.2 true = (t.1.proof.F 0 * (ch a seed G t.1).αF).toRq at right
    rw [same,same,αF,← pr] at right
    change weighted a seed H r.1 w.1 false + l.1 * weighted a seed H r.1 w.2 true = _ at left
    have cancel : (l.1-v.1) * weighted a seed H r.1 w.2 true = 0 := by linear_combination left - right
    have zero := unit.mul_right_inj.mp (cancel.trans (mul_zero _).symm)
    exact ⟨zero,by simpa only [zero,mul_zero,add_zero] using left⟩
  · have digest := (HistoryCheckpointBytes.same_inputs a seed r.1 key
      (CheckpointTreeRows.depth a seed H _ hr) (CheckpointTreeRows.depth a seed G _ ht)).2.2
    exact Or.inl ⟨run,digest⟩

theorem two_world_identities (H G : Oracle) (r t : Submission a seed)
    (hr : evalWithAnswerFn (answer H) (check a seed r) = true)
    (ht : evalWithAnswerFn (answer G) (check a seed t) = true)
    (key : HistoryAdaptiveFork.checkpoint a seed r.1 = HistoryAdaptiveFork.checkpoint a seed t.1)
    (ne : (CheckpointLeaf.read a seed H r).1 ≠ (CheckpointLeaf.read a seed G t).1)
    (earlier : r.1.running = t.1.running →
      ch a seed G t.1 = {ch a seed H r.1 with c := (ch a seed G t.1).c}) :
    let w := CheckpointPredecessor.candidate (CheckpointLeaf.read a seed H r) (CheckpointLeaf.read a seed G t)
    let c := ch a seed H r.1
    let row := fun b : Bool => witnessRow a seed H r.1 (if b then w.2 else w.1) b
    CheckpointTerminalRows.DigestCollision a seed r.1 t.1 ∨
      ∀ b : Bool, (row b 0 + c.σ.toRq * row b 1) +
        c.αF.toRq * (c.δ.toRq * row b 1 - (if b then 0 else (r.1.proof.F 0).toRq)) = 0 := by
  intro w c row
  rcases two_world_weighted a seed H G r t hr ht key ne earlier with collision | ⟨fresh,running⟩
  · exact Or.inl collision
  right
  rw [weighted_two] at fresh running
  rw [RqC.toRq_mul] at running
  intro b
  cases b <;> simp only [row,Bool.false_eq_true,ite_false,ite_true,sub_zero]
  · linear_combination running
  · linear_combination fresh

end ProtogaLattice.Exec.IVC.CheckpointFoldResidual
