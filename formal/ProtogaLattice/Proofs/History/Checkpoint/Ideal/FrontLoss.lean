import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Residual

/-! # Charging the three initial errors to the first visit of their shared input -/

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
open CheckpointInitialWalk (rates)
open CheckpointBlockChosen (capacityLoss emptyCompletion cap_mean)
open CheckpointRootedChild (base atInput)
attribute [local irreducible] LaterHit frontScore

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (s : Statement seed) (w : Openings)

theorem front_at (p : World) (x : Block) :
    win (atInput a seed (rawInput a seed) id x
      (acceptedEvent a seed A (FrontHit a seed A s w)) p) ≤ frontScore s w (rates p x) := by
  have pos : 0 ≤ frontScore s w (rates p x) := by
    unfold frontScore indicator
    split <;> norm_num
  unfold atInput
  cases h : acceptedEvent a seed A (FrontHit a seed A s w) p with
  | none => exact pos
  | some r =>
    obtain ⟨_,⟨u,ok,_,hit⟩,out⟩ := (accepted_event a seed A _ p r).mp h
    cases Option.some.inj (out.symm.trans ok)
    by_cases eq : rawInput a seed r.1 p = x
    · simpa [eq,win] using hit.symm.le
    · simpa [eq,win] using pos

noncomputable def laterRate :=
  𝔼 p, indicator (¬ escape a seed A p ∧ LaterHit a seed A s w p)

noncomputable def frontLoss (N : ℕ) := capacityLoss N + N * frontFee N

variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Q^5)
include budget room

theorem front_observed :
    (𝔼 p, indicator (¬ escape a seed A p ∧ FrontHit a seed A s w p)) ≤ N * frontFee N := by
  refine observed a seed A _ (CheckpointInitialBlock.absorbedOps a seed) ?_
    (CheckpointInitialBlock.query a seed) N budget room _ ?_ ?_
  · rintro p ⟨r,ok,_⟩
    exact ⟨r,ok⟩
  · unfold frontFee CheckpointInitialAverage.capLoss
    positivity
  · intro x k h fresh fits live size
    refine le_trans ?_ (profile_bound s w live.some fresh N size room)
    apply expect_le_expect
    intro p _
    unfold visitCharge
    split
    · exact front_at a seed A s w p.val x
    · unfold frontScore indicator
      split <;> norm_num

theorem escape_rate : (𝔼 p, indicator (escape a seed A p)) ≤ capacityLoss N := by
  have eq := Fintype.expect_equiv emptyCompletion (fun p => indicator (escape a seed A p.val))
    (fun p => indicator (escape a seed A p)) (fun _ => rfl)
  exact eq.symm.le.trans (cap_mean a seed A N (mixed_bound a seed _ N budget) room)

theorem read_rate :
    hitRate A (environment a seed) s w ≤ frontLoss N + laterRate a seed A s w := by
  have point (p : World) :
      indicator (BadRead A (environment a seed p) s w) ≤
        indicator (escape a seed A p) + indicator (¬ escape a seed A p ∧ FrontHit a seed A s w p) +
          indicator (¬ escape a seed A p ∧ LaterHit a seed A s w p) := by
    have part := split_read a seed A s w p
    unfold indicator
    split_ifs <;> norm_num; tauto
  refine (expect_le_expect (s := univ) fun p _ => point p).trans ?_
  simp only [expect_add_distrib]
  exact add_le_add (add_le_add (escape_rate a seed A N budget room)
    (front_observed a seed A s w N budget room)) le_rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
