import ProtogaLattice.Proofs.History.Checkpoint.Honest.FinalSite
import ProtogaLattice.Proofs.History.Checkpoint.Honest.Partition

/-! # A single expected final retry for an adaptive honest response -/

namespace ProtogaLattice.Exec.IVC.HistoryHonest
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  InteractiveGame InteractiveGame.Checkpoint InteractiveGame.Checkpoint.Ideal.Byte
  CheckpointPermutation CheckpointBlockExposure CheckpointFinalBlock CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockVisit CheckpointBlockLeaf RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World checkedProgram escape report selected)
open RoK.PermQuery (answer)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (ps : (a.lane seed).ProverState)
local notation "Q" => Params.v1Modulus
local notation "A" => producer a seed ps
local notation "M" => forward (checkedProgram a seed A)
local notation "row" => finalRow a seed ps
local notation "target" => finalTarget a seed ps
local notation "keyOf" => finalKey a seed ps
open CheckpointBlockChosen (siteStats record_value test)
open CheckpointBlockWork (MixedBound)
attribute [local irreducible] producer result finalRow Finset.expect

local notation "ready" => fun p => result A (environment a seed p) = some (row p) ∧ ¬escape a seed A p
local notation "choice" => Site Block (Option (Submission a seed))

variable (n : ℕ)
open CheckpointBlockChosen (attempt_cost found_length runs_nonneg)
open CheckpointBlockWork (mixed_bound)
open _root_.OracleComp _root_.OracleSpec

theorem cost_completion (x : Block) (s : choice)
    (fr : x ∉ s.before.map Prod.fst) (fits : s.before.length < Q^5)
    (q : Completion s.before) (eq : target q.val = x)
    (site : (inspect x M []).run (answer q.val) = .found s)
    (out : evalWithAnswerFn (answers q.val) (checkedProgram a seed A) =
      (s.next (q.val x)).run (answer q.val))
    (trace : (M).trace (answer q.val) = s.before.reverse.map forwardEntry ++
      (.inl x,q.val x) :: (s.next (q.val x)).trace (answer q.val)) :
    (CheckpointBlockChosen.selected a seed A q.val n).2 ≤ fixedRuns fr fits (test a seed x s.next s.before) n q := by
  by_cases good : (ready) q.val
  · have live := And.intro q.property (And.intro fr fits)
    have seen := report_at a seed ps q.val s x good eq out trace
    rw [cost_at a seed ps q.val n good x s eq site,siteStats,dite_eq_left live]
    exact (attempt_cost q fr fits (report a seed x s.next s.before) seen n).le
  · rw [stopped_cost a seed ps q.val n good]
    exact runs_nonneg (test a seed) n x s.next s.before fr fits q

theorem final_draws (N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Q^5) :
    (𝔼 p : World, (CheckpointBlockChosen.selected a seed A p n).2) ≤ 1 := by
  refine mean_by_key keyOf (fun p => (CheckpointBlockChosen.selected a seed A p n).2) 1 zero_le_one fun p positive => ?_
  have good : (ready) p := by
    by_contra off
    exact (lt_irrefl (0:ℝ)) (positive.trans_eq (stopped_cost a seed ps p n off))
  have returned := (original_result a seed A p).symm.trans good.1
  obtain ⟨s,site,old,fr,logged,_,law⟩ := returned_history a seed p (verified a seed A)
    (row p) returned good.2
  change (inspect (target p) M []).run (answer p) = .found s at site
  change target p ∉ s.before.map Prod.fst at fr
  have fixed (q : World) (agree : RoK.Agrees q s.before) : target q = target p :=
    stable_target a seed ps p q (fun e he => agree e (logged e he))
  let e : {q // keyOf q = keyOf p} ≃ Completion s.before :=
    Equiv.subtypeEquivRight (key_agreement a seed ps p s site fixed)
  refine (Fintype.expect_equiv e (fun j => (CheckpointBlockChosen.selected a seed A j.val n).2)
    (fun q => (CheckpointBlockChosen.selected a seed A q.val n).2) (fun _ => rfl)).le.trans ?_
  rw [inspect,ite_eq_right (by simp)] at site
  have bound := mixed_bound a seed _ N budget
  have len := found_length (target p) (checkedProgram a seed A) [] p s N bound site
  have fits : s.before.length < Q^5 := by simp only [List.length_nil,zero_add] at len; exact len.trans_lt room
  refine le_trans ?_ (fixedRetry ⟨p,old⟩ fr fits (test a seed (target p) s.next s.before) n).2
  refine expect_le_expect fun q _ => ?_
  have other : (inspect (target p) M []).run (answer q.val) = .found s := by
    rw [inspect,ite_eq_right (by simp)]
    exact locate_stable _ _ [] p q.val s site q.property
  obtain ⟨_,out,trace⟩ := law q.val q.property
  exact cost_completion a seed ps n (target p) s fr fits q (fixed q.val q.property) other out trace

end ProtogaLattice.Exec.IVC.HistoryHonest
