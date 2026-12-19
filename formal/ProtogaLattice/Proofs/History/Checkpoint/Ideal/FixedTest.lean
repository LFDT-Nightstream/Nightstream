import ProtogaLattice.Proofs.History.Checkpoint.Ideal.FreshOutput

/-! # A fixed test for all accepted submissions at the same first query -/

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

open CheckpointRootedChild (base atInput)
open CheckpointNestedBlock (win)

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (s : Statement seed)
  (ops : File a seed → Exec.Transcript) (test : World → Submission a seed → Block → Prop)
local notation "addr" => CheckpointAbsorbedSite.inputAt a seed ops

def Fires (p : World) : Prop :=
  ∃ r, result A (environment a seed p) = some r ∧ statement a seed r.1 = s ∧ test p r (p (addr r.1 p))

structure Visit (x : Block) (site : Site Block (Option (Submission a seed))) (p : World)
    (r : Submission a seed) : Prop where
  clean : ¬ escape a seed A p
  original : result A (environment a seed p) = some r
  selected : statement a seed r.1 = s
  input : addr r.1 p = x
  first : FirstVisit a seed A x p site

def Frozen : Prop :=
  ∀ x site p r q t, Visit a seed A s ops x site p r → Visit a seed A s ops x site q t →
    RoK.Agrees q site.before → ∀ b, test p r b = test q t b

theorem visit_test (x k h fresh fits) (p : Completion h) :
    visitCharge a seed A (Fires a seed A s ops test) ops x k h fresh fits p ≤
      indicator (∃ r, Visit a seed A s ops x ⟨h,k⟩ p.val r ∧ test p.val r (p.val x)) := by
  have pos (u : Prop) : 0 ≤ indicator u := by unfold indicator; split <;> norm_num
  unfold visitCharge
  split
  next first =>
    unfold base atInput
    cases got : acceptedEvent a seed A (Fires a seed A s ops test) p.val with
    | none => exact pos _
    | some r =>
      obtain ⟨clean,⟨t,ok,st,hit⟩,out⟩ := (accepted_event a seed A _ p.val r).mp got
      cases Option.some.inj (out.symm.trans ok)
      by_cases eq : addr r.1 p.val = x
      · rw [eq] at hit
        have yes : ∃ u, Visit a seed A s ops x ⟨h,k⟩ p.val u ∧ test p.val u (p.val x) :=
          ⟨r,⟨clean,out,st,eq,first⟩,hit⟩
        simp [eq,win,indicator,yes]
      · simpa [eq,win] using pos (∃ u, Visit a seed A s ops x ⟨h,k⟩ p.val u ∧ test p.val u (p.val x))
  next => exact pos _

theorem frozen_rate (queried : ∀ f (p : World) n, (addr f p,p (addr f p)) ∈
      rawTrace a seed p (.inl (HistoryAdaptiveFork.checkpoint a seed f,n)))
    (frozen : Frozen a seed A s ops test) (δ : ℝ) (pos : 0 ≤ δ)
    (rare : ∀ p r, (𝔼 b, indicator (test p r b)) ≤ δ)
    (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Q^5) :
    (𝔼 p, indicator (¬ escape a seed A p ∧ Fires a seed A s ops test p)) ≤ N*blockFee N δ := by
  refine observed a seed A _ ops ?_ queried N budget room _ (by unfold blockFee; positivity) ?_
  · rintro p ⟨r,ok,_⟩
    exact ⟨r,ok⟩
  intro x k h fresh fits live size
  let : Nonempty (Completion h) := live
  refine (expect_le_expect (s := univ) fun p _ => visit_test a seed A s ops test x k h fresh fits p).trans ?_
  by_cases found : ∃ p r, Visit a seed A s ops x ⟨h,k⟩ p r
  · obtain ⟨p,r,anchor⟩ := found
    refine le_trans ?_ (output_bound (test p r) δ (rare p r) N room live.some fresh size)
    refine expect_le_expect fun q _ => ?_
    unfold indicator
    split
    next hit =>
      obtain ⟨t,other,yes⟩ := hit
      rw [frozen x _ p r q.val t anchor other q.property _,ite_eq_left yes]
    next => split <;> norm_num
  · refine expect_le univ_nonempty fun p _ => ?_
    have no : ¬∃ r, Visit a seed A s ops x ⟨h,k⟩ p.val r ∧ test p.val r (p.val x) :=
      fun ⟨r,vis,_⟩ => found ⟨p.val,r,vis⟩
    rw [indicator,ite_eq_right no]
    unfold blockFee
    positivity

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
