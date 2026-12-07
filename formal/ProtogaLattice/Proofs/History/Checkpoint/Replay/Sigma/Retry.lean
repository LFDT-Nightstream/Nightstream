import ProtogaLattice.Proofs.History.Checkpoint.Replay.Sigma.Persistence
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Stacking.Retry

/-! # Retrying the physical sigma query for an original predecessor pair -/

namespace ProtogaLattice.Exec.IVC.CheckpointSigmaRetry
open Math Protocols Protocols.IVC RoK LaneCost AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision
  CheckpointBlockLeaf CheckpointBlockChosen CheckpointPermutation CheckpointFullOutput CheckpointBlockExposure
  OracleSpec OracleComp CheckpointLambdaPoly CheckpointValueMix CheckpointPairCertificate CheckpointPairProgram
  CheckpointNestedBlock CheckpointPredecessor CheckpointLambdaUniform CheckpointEmbeddedSite
open CheckpointFullRetry (flag)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
variable (A : OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))
variable (slack tries cap : ℕ) (tape : Retry.Tape (Coin slack) tries)
local notation "Pair" => Submission k.app seed × Reading k.app seed
open CheckpointSigmaPersistence CheckpointPairRing
open CheckpointStackingRetry (child child_eq)
variable (side : Bool)

noncomputable def address (u : Pair) (p : World) := CheckpointSigmaBlock.rawInput k.app seed u.1.1 p
noncomputable def bad (p : World) (u : Pair) (old : Block) :=
  let r := rows k u.1.1 p side (first k.app seed u.2) (second k.app seed u.2)
  ringRoot (r 0,r 1) old

local notation "branch" => child k A slack tries cap tape
variable {x : Block} {h : Hist Block} (fresh : x ∉ h.map Prod.fst)

theorem loss_work (base : Completion h) (N n pad : ℕ) (size : h.length ≤ N) (room : N < Params.v1Modulus^16) :
    (𝔼 p : Completion h, win (CheckpointFullTrial.readAt (address k) x branch p.val)) -
      (𝔼 p : Completion h, 𝔼 bits, win (CheckpointFullTrial.run (address k) (bad k side) fresh branch p n pad bits)) ≤
        1/((n:ℝ)+1) + n*(1/2^pad) + affineLoss N ∧
    (𝔼 p : Completion h, 𝔼 bits, ((CheckpointFullTrial.calls (address k) fresh branch p n pad bits) : ℝ)) ≤
      1+CheckpointSampledWork.workBias n pad := by
  refine ⟨CheckpointFullTrial.fixed_rate (address k) (bad k side) fresh branch base n pad (affineLoss N)
    (by unfold affineLoss; positivity) ?_,CheckpointFullTrial.fixed_work (address k) fresh branch base n pad⟩
  intro q u _
  exact ring_mass _ h N size room

open CheckpointBlockVisits CheckpointBlockWork CheckpointVerifierBudget CheckpointBlockVisit
  SelectedCheckpoint PermQuery Finset Fintype
local notation "G" => guarded k A
local notation "Q" => Params.v1Modulus

noncomputable def selected (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) := do
  let u ← branch p
  let x := address k u p
  match (inspect x (forward G) []).run (answer p) with
  | .found s =>
    if live : RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst then
      CheckpointFullTrial.run (address k) (bad k side) live.2 branch ⟨p,live.1⟩ n pad bits
    else none
  | _ => none

theorem selected_site (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n)
    (u v : Pair) (q : World) (hit : selected k A slack tries cap tape side p n pad bits = some (u,q,v)) :
    let x := address k u p
    ∃ s : Site Block (Option (Submission k.app seed)),
      (inspect x (forward G) []).run (answer p) = .found s ∧
      ∃ (old : RoK.Agrees p s.before) (fresh : x ∉ s.before.map Prod.fst),
        CheckpointFullTrial.run (address k) (bad k side) fresh branch ⟨p,old⟩ n pad bits = some (u,q,v) := by
  intro x
  cases orig : branch p with
  | none => simp [selected,orig] at hit
  | some z =>
    simp only [selected,orig,Bind.bind,Option.bind] at hit
    split at hit
    next s site =>
      split at hit
      next live =>
        have same := (CheckpointFullTrial.run_result (address k) (bad k side) live.2 branch ⟨p,live.1⟩ n pad bits u v q hit).1
        cases Option.some.inj (orig.symm.trans same)
        exact ⟨s,site,live.1,live.2,hit⟩
      next => contradiction
    next => contradiction

noncomputable def miss (n pad : ℕ) : Measure (Option (Submission k.app seed)) :=
  fun x _ _ fresh _ p =>
    win (CheckpointFullTrial.readAt (address k) x branch p.val) -
      𝔼 bits, win (CheckpointFullTrial.run (address k) (bad k side) fresh branch p n pad bits)

private theorem nonneg (n pad : ℕ) (x next h fresh fits p) :
    0 ≤ miss k A slack tries cap tape side n pad x next h fresh fits p := by
  apply sub_nonneg.mpr
  apply Finset.expect_le Finset.univ_nonempty
  intro bits _
  cases got : CheckpointFullTrial.run (address k) (bad k side) fresh branch p n pad bits with
  | none => simp [win]; split <;> norm_num
  | some val =>
    obtain ⟨u,q,v⟩ := val
    obtain ⟨orig,_,addr,_⟩ := CheckpointFullTrial.run_result (address k) (bad k side) fresh branch p n pad bits u v q got
    rw [(CheckpointFullTrial.accepted (address k) x branch p.val u).2 ⟨orig,addr⟩]
    exact le_rfl

theorem original_loss (S n pad : ℕ) (budget : MixedBound A S) :
    let N := S+2*rowCost k.app seed
    N < Q^5 →
    (𝔼 p : World, win (branch p)) - (𝔼 p : World, 𝔼 bits, win (selected k A slack tries cap tape side p n pad bits)) ≤
      N*(1/((n:ℝ)+1) + n*(1/2^pad) + affineLoss N) := by
  intro N room
  let m := miss k A slack tries cap tape side n pad
  let rate : ℝ := 1/((n:ℝ)+1) + n*(1/2^pad) + affineLoss N
  have bounded := mixed_bound k.app seed _ N (guard_budget k.app seed A S budget)
  let base := emptyCompletion.symm (Equiv.refl Block)
  have total := charges_bound m rate (by unfold rate affineLoss; positivity) N room
    (fun x _ h fresh _ live len => by
      simp only [m,miss]
      rw [expect_sub_distrib]
      exact (loss_work k A slack tries cap tape side fresh (Classical.choice live) N n pad len
        (room.trans_le (Nat.pow_le_pow_right (by decide : 0 < Q) (by decide : 5 ≤ 16)))).1)
    _ [] base N bounded (by simp)
  let spent := fun p : World => charges m (forward G) [] ⟨p,by simp [RoK.Agrees]⟩
  have sum : (𝔼 p, spent p) ≤ N*rate :=
    (Fintype.expect_equiv emptyCompletion.symm spent (fun p => spent p.val) (fun _ => rfl)).le.trans total
  rw [←expect_sub_distrib]
  apply le_trans _ sum
  apply expect_le_expect
  intro p _
  have pos := nonneg k A slack tries cap tape side n pad
  cases orig : branch p with
  | none =>
    simpa only [selected,orig,Bind.bind,Option.bind,win,Option.isSome_none,Bool.false_eq_true,ite_false,expect_const_zero,sub_self]
      using charges_nonneg m pos (forward G) [] (⟨p,by simp [RoK.Agrees]⟩ : CheckpointBlockVisit.Completion [])
  | some u =>
    obtain ⟨got,_,_,clean,_⟩ := (child_eq k A slack tries cap tape p u).1 orig
    let x := address k u p
    obtain ⟨s,site,old,fresh,_,_,_⟩ := CheckpointAbsorbedSite.returned_history k.app seed
      (CheckpointSigmaBlock.absorbedOps k.app seed) (fun f => CheckpointSigmaBlock.afterClaims (RqC.encodeVec f.proof.F))
      (CheckpointSigmaBlock.file_ops k.app seed) (CheckpointSigmaBlock.query k.app seed) p A u.1
      ((CheckpointSavedPair.raw_value k A p).symm.trans got) clean
    change (inspect x (forward G) []).run (answer p) = .found s at site
    have found : (locate x (forward G) []).run (answer p) = .found s := by simpa only [inspect,List.map_nil,List.not_mem_nil,ite_false] using site
    have len := found_length x G [] p s N bounded found
    have small : s.before.length < Q^5 := (show s.before.length ≤ N by simpa using len).trans_lt room
    have bill := located_charge m pos x G [] (⟨p,by simp [RoK.Agrees]⟩ : CheckpointBlockVisit.Completion []) s old found
    have rd := (CheckpointFullTrial.accepted (address k) x branch p u).2 ⟨orig,rfl⟩
    change x ∉ s.before.map Prod.fst at fresh
    have picked (bits) : selected k A slack tries cap tape side p n pad bits =
        CheckpointFullTrial.run (address k) (bad k side) fresh branch ⟨p,old⟩ n pad bits := by
      simp only [selected,orig,Bind.bind,Option.bind,←show x = address k u p from rfl,site,dite_eq_left (And.intro old fresh)]
    simp_rw [picked]
    simpa only [atQuery,dite_eq_left fresh,dite_eq_left small,m,miss,rd] using bill

open CheckpointSigmaBlock CheckpointKernelCheck CheckpointBlockMatch CheckpointRoundCausal in
theorem outcome (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n)
    (u v : Pair) (q : World) (hit : selected k A slack tries cap tape side p n pad bits = some (u,q,v)) :
    let l := first k.app seed u.2
    let t := second k.app seed u.2
    let z := first k.app seed v.2
    let w := second k.app seed v.2
    let r := rows k u.1.1 p side l t
    CheckpointPhysicalReport.checkBytes k.app seed (CheckpointReplayMatch.digestBytes k.app seed u.1.1 v.1.1) = true ∨
    kernel k.app seed (difference l t z) = true ∨ kernel k.app seed (difference l t w) = true ∨
    (candidate l t = candidate z w ∧ (r ≠ 0 → r 0 + (ch k.app seed (leafOracle k.app seed p) u.1.1).σ.toRq*r 1 ≠ 0)) := by
  intro l t z w r
  obtain ⟨s,site,old,fresh,trial⟩ := selected_site k A slack tries cap tape side p n pad bits u v q hit
  obtain ⟨orig,alt,addr,addr',ag,good⟩ := CheckpointFullTrial.run_result (address k) (bad k side) fresh branch
    ⟨p,old⟩ n pad bits u v q trial
  obtain ⟨one,_,short,clean,bl,bt,ne⟩ := (child_eq k A slack tries cap tape p u).1 orig
  obtain ⟨two,_,short',cq,bz,bw,di⟩ := (child_eq k A slack tries cap tape q v).1 alt
  let ops := absorbedOps k.app seed
  let tail := fun (f : File k.app seed) => afterClaims (RqC.encodeVec f.proof.F)
  have history := CheckpointStackingPersistence.returned_prefix k ops tail (file_ops k.app seed) (query k.app seed)
  obtain ⟨s₁,site₁,_,_,left,unique⟩ := history p A u.1 one clean
  obtain ⟨s₂,site₂,_,_,right,_⟩ := history q A v.1 two cq
  change (inspect (address k u p) (forward G) []).run (answer p) = .found s₁ at site₁
  cases Result.found.inj (site₁.symm.trans site)
  change (inspect (address k v q) (forward G) []).run (answer q) = .found s₂ at site₂
  rw [addr'] at site₂
  simp only [inspect,List.map_nil,List.not_mem_nil,ite_false] at site site₂
  cases Result.found.inj (site₂.symm.trans (locate_stable G _ [] p q _ site ag))
  rcases shared_rows k u.1.1 v.1.1 p q side l t z w _ unique left right ag addr'.symm short short' bl bt bz bw ne di with h | h | h | ⟨eq,shared⟩
  · exact .inl h
  · exact .inr (.inl h)
  · exact .inr (.inr (.inl h))
  · refine .inr (.inr (.inr ⟨eq,?_⟩))
    intro nz zero
    have nonzero : (r 0,r 1) ≠ (0,0) := by
      intro pair
      apply nz
      funext j
      fin_cases j
      · exact congrArg Prod.fst pair
      · exact congrArg Prod.snd pair
    change ringRoot _ _ = false at good
    change r = _ at shared
    unfold ringRoot at good
    rw [←shared] at good
    have sig := (file_challenges k.app seed u.1.1 p).1
    change (ch k.app seed (leafOracle k.app seed p) u.1.1).σ = _ at sig
    rw [sig] at zero
    exact (of_decide_eq_false good) ⟨nonzero,zero⟩

theorem bounded_loss (S n pad : ℕ) (budget : MixedBound A S) :
    let N := S+2*rowCost k.app seed
    N < Q^5 → S+rowCost k.app seed+S+1+tries*(S+rowCost k.app seed) ≤ cap →
    (𝔼 p : World, 𝔼 inner, 𝔼 outer, if CheckpointScanRate.boundedReturn k A p ∧
      CheckpointStackingRetry.digest k A slack tries cap inner p = false then
        1 - win (selected k A slack tries cap inner side p n pad outer) else 0) ≤
      CheckpointScanRate.idealLoss k S slack tries + N*(1/((n:ℝ)+1) + n*(1/2^pad) + affineLoss N) := by
  intro N room fuel
  exact CheckpointStackingRetry.from_initial_cover k A slack tries cap S n pad budget
    (fun i p bits => selected k A slack tries cap i side p n pad bits)
    (fun i p _ h => by simp only [selected,h,Bind.bind,Option.bind]) _
    (fun i => original_loss k A slack tries cap i side S n pad budget room) room fuel

noncomputable def choose (p : World) (u : Pair) : Bool :=
  decide (rows k u.1.1 p false (first k.app seed u.2) (second k.app seed u.2) = 0)

noncomputable def chosen (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) := do
  let u ← branch p
  selected k A slack tries cap tape (choose k p u) p n pad bits

theorem chosen_outcome (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n)
    (u v : Pair) (q : World) (hit : chosen k A slack tries cap tape p n pad bits = some (u,q,v)) :
    let l := first k.app seed u.2
    let t := second k.app seed u.2
    let z := first k.app seed v.2
    let w := second k.app seed v.2
    let r := fun b => rows k u.1.1 p b l t
    let b := choose k p u
    CheckpointPhysicalReport.checkBytes k.app seed (CheckpointReplayMatch.digestBytes k.app seed u.1.1 v.1.1) = true ∨
    CheckpointKernelCheck.kernel k.app seed (CheckpointKernelCheck.difference l t z) = true ∨
    CheckpointKernelCheck.kernel k.app seed (CheckpointKernelCheck.difference l t w) = true ∨
    (candidate l t = candidate z w ∧ ((∃ a, r a ≠ 0) →
      r b 0 + (CheckpointRoundCausal.ch k.app seed (leafOracle k.app seed p) u.1.1).σ.toRq*r b 1 ≠ 0)) := by
  intro l t z w r b
  cases orig : branch p with
  | none => simp only [chosen,orig,Bind.bind,Option.bind] at hit; contradiction
  | some a =>
    simp only [chosen,orig,Bind.bind,Option.bind] at hit
    obtain ⟨s,_,old,fresh,trial⟩ := selected_site k A slack tries cap tape _ p n pad bits u v q hit
    have actual := (CheckpointFullTrial.run_result (address k) (bad k _) fresh branch ⟨p,old⟩ n pad bits u v q trial).1
    cases Option.some.inj (orig.symm.trans actual)
    rcases outcome k A slack tries cap tape _ p n pad bits u v q hit with h | h | h | ⟨eq,weighted⟩
    · exact .inl h
    · exact .inr (.inl h)
    · exact .inr (.inr (.inl h))
    · refine .inr (.inr (.inr ⟨eq,fun ⟨a,nz⟩ => weighted ?_⟩))
      change r b ≠ 0
      change r (decide (r false = 0)) ≠ 0
      by_cases zero : r false = 0
      · simp only [zero,decide_true]
        cases a
        · exact (nz zero).elim
        · exact nz
      · rw [decide_eq_false zero]; exact zero

theorem chosen_pair_loss (S n pad : ℕ) (budget : MixedBound A S) :
    let N := S+2*rowCost k.app seed
    N < Q^5 → (𝔼 p : World, win (branch p)) -
      (𝔼 p : World, 𝔼 bits, win (chosen k A slack tries cap tape p n pad bits)) ≤
      2*(N*(1/((n:ℝ)+1) + n*(1/2^pad) + affineLoss N)) := by
  intro N room
  let B := child k A slack tries cap tape
  let retry := fun b p (xs : Retry.Tape (CheckpointFullTrial.Coin pad) n) => selected k A slack tries cap tape b p n pad xs
  have point (p : World) (xs) :
      win (B p) - win (chosen k A slack tries cap tape p n pad xs) ≤
        (win (B p)-win (retry false p xs)) + (win (B p)-win (retry true p xs)) := by
    cases eq : B p with
    | none =>
      change child k A slack tries cap tape p = none at eq
      simp only [chosen,retry,selected,eq,Bind.bind,Option.bind,win,Option.isSome_none,Bool.false_eq_true,ite_false,sub_self,zero_add,le_refl]
    | some u =>
      change child k A slack tries cap tape p = some u at eq
      simp only [chosen,eq,Bind.bind,Option.bind,retry,win,Option.isSome_some,ite_true]
      cases choose k p u <;> repeat' split <;> norm_num
  have avg := Finset.expect_le_expect (s := Finset.univ) (fun p _ =>
    Finset.expect_le_expect (s := Finset.univ) (fun xs _ => point p xs))
  simp_rw [Finset.expect_add_distrib,Finset.expect_sub_distrib,Fintype.expect_const] at avg
  have left := original_loss k A slack tries cap tape false S n pad budget room
  have right := original_loss k A slack tries cap tape true S n pad budget room
  dsimp only [B,retry] at avg
  linarith only [avg,left,right]

theorem chosen_loss (S n pad : ℕ) (budget : MixedBound A S) :
    let N := S+2*rowCost k.app seed
    N < Q^5 → S+rowCost k.app seed+S+1+tries*(S+rowCost k.app seed) ≤ cap →
    (𝔼 p : World, 𝔼 inner, 𝔼 outer, if CheckpointScanRate.boundedReturn k A p ∧
      CheckpointStackingRetry.digest k A slack tries cap inner p = false then
        1 - win (chosen k A slack tries cap inner p n pad outer) else 0) ≤
      CheckpointScanRate.idealLoss k S slack tries + 2*(N*(1/((n:ℝ)+1) + n*(1/2^pad) + affineLoss N)) := by
  intro N room fuel
  apply CheckpointStackingRetry.from_initial_cover k A slack tries cap S n pad budget
    (fun i p bits => chosen k A slack tries cap i p n pad bits)
    (fun i p _ h => by simp only [chosen,h,Bind.bind,Option.bind]) _ (fun inner => chosen_pair_loss k A slack tries cap inner S n pad budget room) room fuel

open CheckpointPhysicalReport CheckpointStackingRetry.Sumcheck CheckpointReplayCompare CheckpointKernelCheck

noncomputable def bindingReport (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) :=
  (chosen k A slack tries cap tape p n pad bits).bind fun out =>
    (reports k out.1 out.2.2).find? (checkBytes k.app seed)

theorem report_checked (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) (bs : List UInt8)
    (got : bindingReport k A slack tries cap tape p n pad bits = some bs) : checkBytes k.app seed bs = true := by
  obtain ⟨_,_,found⟩ := Option.bind_eq_some_iff.mp got
  exact List.find?_some found

theorem returned_equation (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n)
    (u v : Pair) (q : World) (hit : chosen k A slack tries cap tape p n pad bits = some (u,q,v)) :
    let l := first k.app seed u.2
    let t := second k.app seed u.2
    let r := fun b => rows k u.1.1 p b l t
    let b := choose k p u
    (bindingReport k A slack tries cap tape p n pad bits).isSome ∨
      (candidate l t = candidate (first k.app seed v.2) (second k.app seed v.2) ∧ ((∃ a, r a ≠ 0) →
        r b 0 + (CheckpointRoundCausal.ch k.app seed (leafOracle k.app seed p) u.1.1).σ.toRq*r b 1 ≠ 0)) := by
  intro l t r b
  have finds (yes : ∃ bs ∈ reports k u v, checkBytes k.app seed bs = true) :
      (bindingReport k A slack tries cap tape p n pad bits).isSome := by
    obtain ⟨bs,out,_⟩ := report_of_mem (chosen k A slack tries cap tape p n pad bits)
      (fun v => reports k v.1 v.2.2) (checkBytes k.app seed) (u,q,v) hit yes
    exact Option.isSome_iff_exists.mpr ⟨bs,out⟩
  rcases chosen_outcome k A slack tries cap tape p n pad bits u v q hit with dig | a | a | eq
  · exact .inl (finds ⟨_,List.mem_cons_self,dig⟩)
  · exact .inl (finds ⟨_,List.mem_cons_of_mem _ List.mem_cons_self,(checkBytes_encode k.app seed (.msis (difference l t (first k.app seed v.2)))).trans a⟩)
  · exact .inl (finds ⟨_,List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self),(checkBytes_encode k.app seed (.msis (difference l t (second k.app seed v.2)))).trans a⟩)
  · exact .inr eq

def masked (p : World) (u : Pair) : Prop :=
  let r := fun side => rows k u.1.1 p side (first k.app seed u.2) (second k.app seed u.2)
  let side := choose k p u
  (∃ b, r b ≠ 0) ∧ r side 0 + (CheckpointRoundCausal.ch k.app seed (leafOracle k.app seed p) u.1.1).σ.toRq*r side 1 = 0

theorem unreported_mass (S n pad : ℕ) (budget : MixedBound A S) :
    let N := S+2*rowCost k.app seed
    N < Q^5 →
    (𝔼 p : World, 𝔼 bits, if (∃ u, branch p = some u ∧ masked k p u) ∧
      bindingReport k A slack tries cap tape p n pad bits = none then (1:ℝ) else 0) ≤
      2*(N*(1/((n:ℝ)+1) + n*(1/2^pad) + affineLoss N)) := by
  intro N room
  have rate := chosen_pair_loss k A slack tries cap tape S n pad budget room
  rw [←Finset.expect_sub_distrib] at rate
  apply le_trans _ rate
  apply Finset.expect_le_expect
  intro p _
  have constant : (𝔼 _bits : Retry.Tape (CheckpointFullTrial.Coin pad) n, win (branch p)) = win (branch p) := Fintype.expect_const _
  rw [←constant,←Finset.expect_sub_distrib]
  apply Finset.expect_le_expect
  intro bits _
  cases orig : branch p with
  | none => simp [chosen,orig,win]
  | some u =>
    simp only [Option.some.injEq,exists_eq_left',win,Option.isSome_some,ite_true]
    split
    next maskedRun =>
      obtain ⟨⟨nz,zero⟩,empty⟩ := maskedRun
      cases got : chosen k A slack tries cap tape p n pad bits with
      | none => norm_num
      | some ret =>
        obtain ⟨a,q,v⟩ := ret
        have trial := got
        simp only [chosen,orig,Bind.bind,Option.bind] at trial
        obtain ⟨s,_,old,fresh,run⟩ := selected_site k A slack tries cap tape _ p n pad bits a v q trial
        have same := (CheckpointFullTrial.run_result (address k) (bad k _) fresh branch ⟨p,old⟩ n pad bits a v q run).1
        cases Option.some.inj (orig.symm.trans same)
        rcases returned_equation k A slack tries cap tape p n pad bits u v q got with report | eq
        · simp only [empty,Option.isSome_none,Bool.false_eq_true] at report
        · exact (eq.2 nz zero).elim
    next => split <;> norm_num

end ProtogaLattice.Exec.IVC.CheckpointSigmaRetry
