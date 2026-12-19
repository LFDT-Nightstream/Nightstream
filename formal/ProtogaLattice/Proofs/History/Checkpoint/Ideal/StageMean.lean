import ProtogaLattice.Proofs.History.Checkpoint.Ideal.StageKeys
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.VisitSum

/-! # Counting possible first queries before their replies are sampled -/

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
open CheckpointAbsorbedSite (inputAt)

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (event : World → Prop) (ops : File a seed → Exec.Transcript)
local notation "keys" => stageKeys a seed A ops
local notation "addr" => inputAt a seed ops

noncomputable def paidKey (p : World) : Option VisitKey :=
  (acceptedEvent a seed A event p).map (fun r => visitKey a seed A p (addr r.1 p))

local notation "pick" => paidKey a seed A event ops

theorem key_cover (queried : AtStage a seed ops) (p : World) (key : VisitKey) (hit : pick p = some key) :
    key ∈ keys p := by
  obtain ⟨r,got,rfl⟩ := Option.map_eq_some_iff.mp hit
  obtain ⟨clean,_,out⟩ := (accepted_event a seed A event p r).mp got
  obtain ⟨s,first,ok,_,_,_⟩ := CheckpointAbsorbedSite.returned_site a seed ops queried p
    (verified a seed A) r ((original_result a seed A p).symm.trans out)
  have possible : CanUse a seed A ops (visitKey a seed A p (addr r.1 p)) := ⟨p,r,out,clean,rfl⟩
  obtain ⟨t,eq,_,live,_⟩ := stage_site a seed A ops queried _ possible
  have same : t.before = s.before := by
    rw [eq]
    change (inspect (addr r.1 p) (forward (checkedProgram a seed A)) []).run
      (RoK.PermQuery.answer p) = .found s at first
    simp only [visitKey,first]
  exact mem_filter.mpr ⟨(live p (same.symm ▸ ok)).2,possible⟩

theorem pool_keys (queried : AtStage a seed ops) (key : VisitKey) (possible : CanUse a seed A ops key)
    (p : World) : p ∈ pool keys key ↔ RoK.Agrees p key.2 := by
  obtain ⟨s,eq,_,live,_⟩ := stage_site a seed A ops queried key possible
  simp only [pool,mem_filter,mem_univ,true_and,stageKeys,and_iff_left possible]
  exact ⟨visit_agrees a seed A p key,fun h => (live p (eq.symm ▸ h)).2⟩

theorem key_at (key : VisitKey) (p : World) (s : Site Block (Option (Submission a seed)))
    (first : FirstVisit a seed A key.1 p s)
    (fresh : key.1 ∉ s.before.map Prod.fst) (fits : s.before.length < Q^5) (ok : RoK.Agrees p s.before) :
    (if reached pick p key then (1:ℝ) else 0) ≤
      visitCharge a seed A event ops key.1 s.next s.before fresh fits ⟨p,ok⟩ := by
  rw [visitCharge,ite_eq_left first]
  unfold reached paidKey base atInput
  cases got : acceptedEvent a seed A event p with
  | none => simp [win]
  | some r =>
    by_cases same : visitKey a seed A p (addr r.1 p) = key
    · have here : addr r.1 p = key.1 := congrArg Prod.fst same
      simp [win,here]; split <;> norm_num
    · simp only [Option.map_some,decide_eq_true_eq,Option.some.injEq,ite_eq_right same]
      unfold win
      split <;> norm_num

theorem stage_limit (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) :
    stageMean a seed A ops ≤ N := by
  apply expect_le univ_nonempty
  intro p _
  exact Nat.cast_le.mpr ((card_filter_le ..).trans (visit_limit a seed A N budget p))

theorem visit_weight {Ω K : Type} [Fintype Ω] (visits : Ω → Finset K) (cost : K → Ω → ℝ)
    (rate : ℝ) (localRate : ∀ k, (∃ i, k ∈ visits i) →
      (𝔼 i : pool visits k, cost k i.val) ≤ rate) :
    (𝔼 i, ∑ k ∈ visits i, cost k i) ≤ (𝔼 i, ((visits i).card:ℝ)) * rate := by
  rw [Finset.expect_mul,Fintype.expect_eq_sum_div_card,Fintype.expect_eq_sum_div_card]
  apply div_le_div_of_nonneg_right _ (by positivity)
  have eq (i : Ω) : ((visits i).card:ℝ) * rate = ∑ _k ∈ visits i, rate := by
    rw [sum_const,nsmul_eq_mul]
  simp_rw [eq]
  rw [visit_sum visits cost,visit_sum visits (fun _ _ => rate)]
  apply sum_le_sum
  intro key mem
  obtain ⟨i,_,h⟩ := mem_biUnion.mp mem
  let : Nonempty ↥(pool visits key) := ⟨⟨i,mem_filter.mpr ⟨mem_univ _,h⟩⟩⟩
  apply pool_sum
  rw [Fintype.expect_const]
  exact localRate key ⟨i,h⟩

theorem expect_subset {Ω : Type} (U : Finset Ω) (P : Ω → Prop) [Fintype {i // P i}]
    (agree : ∀ i, i ∈ U ↔ P i) (cost : Ω → ℝ) :
    (𝔼 i : U, cost i.val) = 𝔼 i : {x // P x}, cost i.val :=
  Fintype.expect_equiv (Equiv.subtypeEquivRight agree) _ _ (fun _ => rfl)

theorem stage_observed (accepted : ∀ p, event p → ∃ r, result A (environment a seed p) = some r)
    (queried : AtStage a seed ops)
    (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Q^5) (rate : ℝ)
    (fixed : ∀ x k h (fresh : x ∉ h.map Prod.fst) (fits : h.length < Q^5),
      Nonempty (CheckpointBlockVisit.Completion h) → h.length ≤ N →
      (𝔼 p, visitCharge a seed A event ops x k h fresh fits p) ≤ rate) :
    (𝔼 p, indicator (¬ escape a seed A p ∧ event p)) ≤ stageMean a seed A ops * rate := by
  have eq (p : World) : indicator (¬ escape a seed A p ∧ event p) =
      ∑ k ∈ keys p, if reached pick p k then (1:ℝ) else 0 := by
    rw [event_win a seed A event p (accepted p),← at_sum (keys) pick
      (key_cover a seed A event ops queried) (fun _ _ => (1:ℝ)) p]
    unfold win atReturn paidKey
    cases acceptedEvent a seed A event p <;> rfl
  simp_rw [eq]
  refine visit_weight keys (fun k p => if reached pick p k then 1 else 0) rate ?_
  rintro key ⟨p,h⟩
  have possible : CanUse a seed A ops key := (mem_filter.mp h).2
  obtain ⟨s,he,fresh,live,w,ag⟩ := stage_site a seed A ops queried key possible
  have size : s.before.length ≤ N := by
    have site := (live w ag).1
    unfold FirstVisit at site
    rw [inspect,ite_eq_right (by simp)] at site
    exact CheckpointBlockChosen.found_length _ _ [] w s N (mixed_bound a seed _ N budget) site |>.trans
      (by simp)
  let S := pool keys key
  have agree (q : World) : q ∈ S ↔ RoK.Agrees q s.before := by
    rw [he]; exact pool_keys a seed A ops queried key possible q
  refine (expect_subset S (fun w : World => RoK.Agrees w s.before) agree
    (fun q => if reached pick q key then 1 else 0)).trans_le ?_
  refine le_trans ?_ (fixed key.1 s.next s.before fresh (size.trans_lt room) ⟨⟨w,ag⟩⟩ size)
  exact expect_le_expect fun q _ => key_at a seed A event ops key q.val s
    (live q.val q.property).1 fresh (size.trans_lt room) q.property

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
