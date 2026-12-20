import ProtogaLattice.Proofs.History.Checkpoint.Ideal.StageMean
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LaterVisit

/-! # A test selected at the initial visit is frozen at each later query -/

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
open CheckpointInitialBlock (rawInput)
open CheckpointNestedBlock (win)
open CheckpointRootedChild (base atInput)
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (g : Predictor seed)

noncomputable def rootVisit (p : World) (r : Submission a seed) :=
  visitKey a seed A p (rawInput a seed r.1 p)

def Marked (event : Statement seed → Openings → World → Prop) (p : World) :=
  ∃ r s w, result A (environment a seed p) = some r ∧ statement a seed r.1 = s ∧
    g (rootVisit a seed A p r) = some (s,w) ∧ event s w p

theorem marked_at (event : Statement seed → Openings → World → Prop)
    (ops : File a seed → Exec.Transcript) (x k h fresh fits) (p : Completion h) :
    visitCharge a seed A (Marked a seed A g event) ops x k h fresh fits p = 0 ∨
      (visitCharge a seed A (Marked a seed A g event) ops x k h fresh fits p = 1 ∧
        ∃ r s w, Visit a seed A s ops x ⟨h,k⟩ p.val r ∧
          g (rootVisit a seed A p.val r) = some (s,w) ∧ event s w p.val) := by
  unfold visitCharge
  split
  next first =>
    unfold base atInput
    cases got : acceptedEvent a seed A (Marked a seed A g event) p.val with
    | none => left; rfl
    | some r =>
      obtain ⟨clean,⟨t,s,w,ok,st,pred,hit⟩,out⟩ := (accepted_event a seed A _ p.val r).mp got
      cases Option.some.inj (out.symm.trans ok)
      by_cases eq : CheckpointAbsorbedSite.inputAt a seed ops r.1 p.val = x
      · exact .inr ⟨by simp [win,eq],r,s,w,⟨clean,out,st,eq,first⟩,pred,hit⟩
      · left; simp [win,eq]
  next => exact .inl rfl

variable {ops tail : File a seed → Exec.Transcript}

theorem marked_stage (site : LaterSite a seed ops tail)
    (test : Statement seed → Openings → World → Submission a seed → Block → Prop)
    (fixed : ∀ s w, Frozen a seed A s ops (test s w)) (δ : ℝ) (pos : 0 ≤ δ)
    (rare : ∀ s w p r, (𝔼 b, indicator (test s w p r b)) ≤ δ)
    (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Q^5) :
    (𝔼 p, indicator (¬ escape a seed A p ∧
      Marked a seed A g (fun s w => Fires a seed A s ops (test s w)) p)) ≤ stageMean a seed A ops * blockFee N δ := by
  let event := fun s w => Fires a seed A s ops (test s w)
  refine stage_observed a seed A _ ops ?_ site.2.2.2 N budget room _ ?_
  · rintro p ⟨r,_,_,ok,_⟩
    exact ⟨r,ok⟩
  intro x k h fresh fits live size
  let : Nonempty (Completion h) := live
  let charge := visitCharge a seed A (Marked a seed A g event) ops x k h fresh fits
  by_cases existsHit : ∃ p, charge p ≠ 0
  · obtain ⟨p,hp⟩ := existsHit
    obtain ⟨_,r,s,w,left,pred,_⟩ :=
      (marked_at a seed A g event ops x k h fresh fits p).resolve_left hp
    refine le_trans ?_ (output_bound (test s w p.val r) δ (rare s w p.val r) N room live.some fresh size)
    apply expect_le_expect
    intro q _
    rcases marked_at a seed A g event ops x k h fresh fits q with no | ⟨yes,t,u,z,right,other,hit⟩
    · rw [no]; unfold indicator; split <;> norm_num
    have key := same_initial_visit a seed A site x _ _ _ _ _ _ _ left right q.property
    change rootVisit a seed A p.val r = rootVisit a seed A q.val t at key
    rw [← key,pred] at other
    cases Option.some.inj other
    obtain ⟨v,out,_,bad⟩ := hit
    cases Option.some.inj (right.original.symm.trans out)
    rw [right.input] at bad
    rw [yes,indicator,fixed s w x _ _ _ _ _ left right q.property _,ite_eq_left bad]
  · push Not at existsHit
    exact expect_le univ_nonempty fun p _ => (existsHit p).le.trans (by unfold blockFee; positivity)

theorem marked_rate (site : LaterSite a seed ops tail)
    (test : Statement seed → Openings → World → Submission a seed → Block → Prop)
    (fixed : ∀ s w, Frozen a seed A s ops (test s w)) (δ : ℝ) (pos : 0 ≤ δ)
    (rare : ∀ s w p r, (𝔼 b, indicator (test s w p r b)) ≤ δ)
    (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Q^5) :
    (𝔼 p, indicator (¬ escape a seed A p ∧
      Marked a seed A g (fun s w => Fires a seed A s ops (test s w)) p)) ≤ N*blockFee N δ :=
  (marked_stage a seed A g site test fixed δ pos rare N budget room).trans
    (mul_le_mul_of_nonneg_right (stage_limit a seed A ops N budget) (by unfold blockFee; positivity))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
