import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PredictedTest

/-! # Initial challenge loss for a prediction made before the first output -/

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
open CheckpointInitialBlock (absorbedOps)
open CheckpointInitialWalk (rates)
variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Q^5)
include budget room

theorem front_stage :
    (𝔼 p, indicator (¬escape a seed A p ∧ Marked a seed A g (FrontHit a seed A) p)) ≤
      stageMean a seed A (absorbedOps a seed) * frontFee N := by
  refine stage_observed a seed A _ (absorbedOps a seed) ?_ (CheckpointInitialBlock.query a seed)
    N budget room _ ?_
  · rintro p ⟨r,_,_,ok,_⟩
    exact ⟨r,ok⟩
  intro x k h fresh fits live size
  have key (p : Completion h) (s : Statement seed) (r : Submission a seed)
      (seen : Visit a seed A s (absorbedOps a seed) x ⟨h,k⟩ p.val r) :
      rootVisit a seed A p.val r = (x,h) := by
    have eq : rawInput a seed r.1 p.val = x := seen.input
    have first := seen.first
    unfold FirstVisit at first
    simp only [rootVisit,eq,visitKey,first]
  cases pred : g (x,h) with
  | none =>
    let : Nonempty (Completion h) := live
    refine expect_le univ_nonempty fun p _ => ?_
    rcases marked_at a seed A g (FrontHit a seed A) (absorbedOps a seed) x k h fresh fits p with
      no | ⟨_,r,s,w,seen,label,_⟩
    · rw [no]; unfold frontFee CheckpointInitialAverage.capLoss; positivity
    rw [key p s r seen,pred] at label
    cases label
  | some z =>
    obtain ⟨s,w⟩ := z
    refine le_trans ?_ (profile_bound s w live.some fresh N size room)
    apply expect_le_expect
    intro p _
    rcases marked_at a seed A g (FrontHit a seed A) (absorbedOps a seed) x k h fresh fits p with
      no | ⟨yes,r,u,v,seen,label,t,out,_,bad⟩
    · rw [no]; unfold frontScore indicator; split <;> norm_num
    rw [key p u r seen,pred] at label
    cases Option.some.inj label
    cases Option.some.inj (seen.original.symm.trans out)
    have eq : rawInput a seed r.1 p.val = x := seen.input
    rw [eq] at bad
    exact yes.le.trans bad.symm.le

theorem marked_front :
    (𝔼 p, indicator (¬escape a seed A p ∧ Marked a seed A g (FrontHit a seed A) p)) ≤
      N * frontFee N :=
  (front_stage a seed A g N budget room).trans
    (mul_le_mul_of_nonneg_right (stage_limit a seed A _ N budget)
      (by unfold frontFee CheckpointInitialAverage.capLoss; positivity))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
