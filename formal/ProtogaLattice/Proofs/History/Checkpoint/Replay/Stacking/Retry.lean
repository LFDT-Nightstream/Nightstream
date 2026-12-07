import ProtogaLattice.Proofs.History.Checkpoint.Replay.Scan.Residual
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Raw.Return

/-! # Resampling the stacking query of a raw predecessor pair -/

namespace ProtogaLattice.Exec.IVC.CheckpointStackingRetry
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
local notation "scan" => CheckpointPairFuel.cutoff cap (CheckpointRepeatedScan.run k A slack tries tape)

noncomputable def child (p : World) : Option Pair := do
  let r ← (CheckpointSavedPair.raw k A).run p
  let u ← (scan).run p
  if r.1.folds < 64 ∧ CheckpointBlockMatch.Clean k.app seed (guarded k A) p ∧
      Bounded k.app seed r.1 (first k.app seed u) ∧ Bounded k.app seed r.1 (second k.app seed u) ∧
      (first k.app seed u).1 ≠ (second k.app seed u).1 then some (r,u) else none

theorem child_eq (p : World) (v : Pair) :
    child k A slack tries cap tape p = some v ↔
      (CheckpointSavedPair.raw k A).run p = some v.1 ∧ (scan).run p = some v.2 ∧
      v.1.1.folds < 64 ∧ CheckpointBlockMatch.Clean k.app seed (guarded k A) p ∧
      Bounded k.app seed v.1.1 (first k.app seed v.2) ∧ Bounded k.app seed v.1.1 (second k.app seed v.2) ∧
        (first k.app seed v.2).1 ≠ (second k.app seed v.2).1 := by
  obtain ⟨r,u⟩ := v
  unfold child
  cases hr : (CheckpointSavedPair.raw k A).run p with
  | none => simp
  | some t =>
    cases hu : (scan).run p with
    | none => simp
    | some z =>
      dsimp only [Bind.bind,Option.bind]
      split
      next valid =>
        simp only [Option.some.injEq,Prod.mk.injEq]
        exact ⟨fun ⟨rfl,rfl⟩ => ⟨rfl,rfl,valid⟩,fun ⟨e,d,_⟩ => ⟨e,d⟩⟩
      next invalid =>
        simp only [reduceCtorEq,false_iff,Option.some.injEq]
        rintro ⟨rfl,rfl,valid⟩
        exact invalid valid

noncomputable def address (u : Pair) (p : World) := CheckpointLambdaBlock.rawInput k.app seed u.1.1 p

private theorem address_eq (u : Pair) (p : World) :
    address k u p = CheckpointLambdaBlock.rawInput k.app seed u.1.1 p :=
  congrFun (congrFun (show address k = fun u p => CheckpointLambdaBlock.rawInput k.app seed u.1.1 p from rfl) u) p

noncomputable def comparison (q : World) (u : Pair) := reference k.app seed (leafOracle k.app seed q) u.1.1
  (candidate (first k.app seed u.2) (second k.app seed u.2))

noncomputable def bad (q : World) (u : Pair) (old : Block) : Bool :=
  let c := comparison k q u
  decide (c.advertised ≠ c.recovered ∧ mix k.app seed (triples old) c.advertised = mix k.app seed (triples old) c.recovered)

local notation "branch" => child k A slack tries cap tape
variable {x : Block} {h : Hist Block} (fresh : x ∉ h.map Prod.fst)

open CheckpointKernelCheck CheckpointBlockExposure in
theorem outcome (p : Completion h) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n)
    (u v : Pair) (q : World)
    (got : CheckpointFullTrial.run (address k) (bad k) fresh branch p n pad bits = some (u,q,v))
    (s : SelectedCheckpoint.Site Block (Option (Submission k.app seed)))
    (site : (SelectedCheckpoint.inspect x (forward (guarded k A)) []).run (PermQuery.answer p.val) = .found s)
    (before : s.before = h) :
    let l := first k.app seed u.2
    let t := second k.app seed u.2
    let c := comparison k p.val u
    (CheckpointPhysicalReport.checkBytes k.app seed (CheckpointReplayMatch.digestBytes k.app seed u.1.1 v.1.1) = true ∨
      kernel k.app seed (difference l t (first k.app seed v.2)) = true ∨
      kernel k.app seed (difference l t (second k.app seed v.2)) = true ∨
      (candidate l t = candidate (first k.app seed v.2) (second k.app seed v.2) ∧
        (c.advertised = c.recovered ∨
          mix k.app seed (CheckpointRoundCausal.ch k.app seed (leafOracle k.app seed p.val) u.1.1).lam c.advertised ≠
          mix k.app seed (CheckpointRoundCausal.ch k.app seed (leafOracle k.app seed p.val) u.1.1).lam c.recovered))) := by
  intro l t c
  obtain ⟨orig,alt,addr,addr',ag,good⟩ := CheckpointFullTrial.run_result (address k) (bad k) fresh branch p n pad bits u v q got
  obtain ⟨one,_,short,clean,bl,bt,ne⟩ := (child_eq k A slack tries cap tape p.val u).1 orig
  obtain ⟨two,_,short',cq,bz,bw,di⟩ := (child_eq k A slack tries cap tape q v).1 alt
  rw [address_eq] at addr addr'
  rw [←addr] at site
  rcases CheckpointScanResidual.replay_readings k p.val A q u.1 v.1 s one two clean cq short short' site
    (before ▸ ag) (addr.trans addr'.symm) l t _ _ bl bt bz bw ne di with dig | sol | sol | ⟨_,eq,values⟩
  · exact .inl dig
  · exact .inr (.inl sol)
  · exact .inr (.inr (.inl sol))
  refine .inr (.inr (.inr ⟨eq,?_⟩))
  have cmp : c = comparison k q v := by
    unfold comparison reference
    change CheckpointLambdaPoly.select _ _ _ _ = CheckpointLambdaPoly.select _ _ _ _
    rw [(values true).1,(values true).2,(values false).1,(values false).2]
  change decide ((comparison k q v).advertised ≠ (comparison k q v).recovered ∧ _) = false at good
  rw [←cmp] at good
  have point := CheckpointLambdaBlock.file_challenge k.app seed u.1.1 p.val
  rw [addr] at point
  rw [point]
  by_cases same : c.advertised = c.recovered
  · exact .inl same
  · exact .inr (fun hit => (of_decide_eq_false good) ⟨same,hit⟩)

theorem loss_work (base : Completion h) (N n pad : ℕ) (size : h.length ≤ N) (room : N < Params.v1Modulus^16) :
    (𝔼 p : Completion h, win (CheckpointFullTrial.readAt (address k) x branch p.val)) -
      (𝔼 p : Completion h, 𝔼 bits, win (CheckpointFullTrial.run (address k) (bad k) fresh branch p n pad bits)) ≤
        1/((n:ℝ)+1) + n*(1/2^pad) + rootLoss N ∧
    (𝔼 p : Completion h, 𝔼 bits, ((CheckpointFullTrial.calls (address k) fresh branch p n pad bits) : ℝ)) ≤
      1+CheckpointSampledWork.workBias n pad := by
  refine ⟨CheckpointFullTrial.fixed_rate (address k) (bad k) fresh branch base n pad (rootLoss N)
    (by unfold rootLoss; positivity) ?_,CheckpointFullTrial.fixed_work (address k) fresh branch base n pad⟩
  intro q u _
  let c := comparison k q.val u
  by_cases same : c.advertised = c.recovered
  · change (𝔼 old : Unused h, flag (decide (c.advertised ≠ c.recovered ∧ _))) ≤ _
    simp only [same,ne_self_iff_false,false_and,decide_false,flag,Bool.false_eq_true,ite_false,Finset.expect_const_zero]
    unfold rootLoss
    positivity
  · simpa only [bad,flag,←show c = comparison k q.val u from rfl,ne_eq,same,not_false_eq_true,true_and,decide_eq_true_eq] using
      unused_root k.app seed c.advertised c.recovered same h N size room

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
      CheckpointFullTrial.run (address k) (bad k) live.2 branch ⟨p,live.1⟩ n pad bits
    else none
  | _ => none

theorem selected_site (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n)
    (u v : Pair) (q : World) (hit : selected k A slack tries cap tape p n pad bits = some (u,q,v)) :
    let x := address k u p
    ∃ s : Site Block (Option (Submission k.app seed)),
      (inspect x (forward G) []).run (answer p) = .found s ∧
      ∃ (old : RoK.Agrees p s.before) (fresh : x ∉ s.before.map Prod.fst),
        CheckpointFullTrial.run (address k) (bad k) fresh branch ⟨p,old⟩ n pad bits = some (u,q,v) := by
  intro x
  cases orig : branch p with
  | none => simp only [selected,orig,Bind.bind,Option.bind,reduceCtorEq] at hit
  | some z =>
    simp only [selected,orig,Bind.bind,Option.bind] at hit
    split at hit
    next s site =>
      split at hit
      next live =>
        have same := (CheckpointFullTrial.run_result (address k) (bad k) live.2 branch ⟨p,live.1⟩ n pad bits u v q hit).1
        cases Option.some.inj (orig.symm.trans same)
        exact ⟨s,site,live.1,live.2,hit⟩
      next => contradiction
    next => contradiction

open CheckpointScanResidual CheckpointKernelCheck CheckpointJointSum CheckpointRoundCausal CheckpointRealRound in
theorem original_obstruction (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n)
    (u v : Pair) (q : World) (hit : selected k A slack tries cap tape p n pad bits = some (u,q,v)) :
    let H := leafOracle k.app seed p
    let f := u.1.1
    let l := first k.app seed u.2
    let t := second k.app seed u.2
    let uv := candidate l t
    ParentChecks k f p → CheckpointRepeatedOpening.passes k f uv p ≠ 1 →
    CheckpointPhysicalReport.checkBytes k.app seed (CheckpointReplayMatch.digestBytes k.app seed f v.1.1) = true ∨
    kernel k.app seed (difference l t (first k.app seed v.2)) = true ∨
    kernel k.app seed (difference l t (second k.app seed v.2)) = true ∨
    (∃ b : Bool, witnessRow k.app seed H f (if b then uv.2 else uv.1) b ≠ 0) ∨
    ∃ j : Fin 25, Crosses k.app seed H f uv j ∧ (discrepancy k.app seed H f uv j).natDegree ≤ 8 := by
  intro H f l t uv checked failed
  obtain ⟨s,site,old,fresh,trial⟩ := selected_site k A slack tries cap tape p n pad bits u v q hit
  rcases outcome k A slack tries cap tape fresh ⟨p,old⟩ n pad bits u v q trial s site rfl with dg | one | two | ⟨_,mixes⟩
  · exact .inl dg
  · exact .inr (.inl one)
  · exact .inr (.inr (.inl two))
  right; right; right
  by_cases row : ∀ b : Bool, witnessRow k.app seed H f (if b then uv.2 else uv.1) b = 0
  swap
  · exact .inl (Classical.not_forall.mp row)
  right
  rcases parent_residual k f uv p checked failed with ⟨b,wrong,_⟩ | cross
  swap
  · exact cross
  have cmp := reference_ne k.app seed H f uv ⟨b,wrong⟩
  cases mixes with
  | inl same => exact (cmp same).elim
  | inr distinct =>
    exfalso
    apply distinct
    change mix k.app seed (ch k.app seed H f).lam (reference k.app seed H f uv).advertised =
      mix k.app seed (ch k.app seed H f).lam (reference k.app seed H f uv).recovered
    unfold reference CheckpointLambdaPoly.select
    split
    · exact parent_projection k f uv p checked true (row true)
    · exact parent_projection k f uv p checked false (row false)

noncomputable def miss (n pad : ℕ) : Measure (Option (Submission k.app seed)) :=
  fun x _ _ fresh _ p =>
    win (CheckpointFullTrial.readAt (address k) x branch p.val) -
      𝔼 bits, win (CheckpointFullTrial.run (address k) (bad k) fresh branch p n pad bits)

private theorem nonneg (n pad : ℕ) (x next h fresh fits p) :
    0 ≤ miss k A slack tries cap tape n pad x next h fresh fits p := by
  apply sub_nonneg.mpr
  apply Finset.expect_le Finset.univ_nonempty
  intro bits _
  cases got : CheckpointFullTrial.run (address k) (bad k) fresh branch p n pad bits with
  | none => simp [win]; split <;> norm_num
  | some val =>
    obtain ⟨u,q,v⟩ := val
    obtain ⟨orig,_,addr,_⟩ := CheckpointFullTrial.run_result (address k) (bad k) fresh branch p n pad bits u v q got
    rw [(CheckpointFullTrial.accepted (address k) x branch p.val u).2 ⟨orig,addr⟩]
    exact le_rfl

theorem original_loss (S n pad : ℕ) (budget : MixedBound A S) :
    let N := S+2*rowCost k.app seed
    N < Q^5 →
    (𝔼 p : World, win (branch p)) - (𝔼 p : World, 𝔼 bits, win (selected k A slack tries cap tape p n pad bits)) ≤
      N*(1/((n:ℝ)+1) + n*(1/2^pad) + rootLoss N) := by
  intro N room
  let m := miss k A slack tries cap tape n pad
  let rate : ℝ := 1/((n:ℝ)+1) + n*(1/2^pad) + rootLoss N
  have bounded := mixed_bound k.app seed _ N (guard_budget k.app seed A S budget)
  let base := emptyCompletion.symm (Equiv.refl Block)
  have total := charges_bound m rate (by unfold rate rootLoss; positivity) N room
    (fun x _ h fresh _ live len => by
      simp only [m,miss]
      rw [expect_sub_distrib]
      exact (loss_work k A slack tries cap tape fresh (Classical.choice live) N n pad len
        (room.trans_le (Nat.pow_le_pow_right (by decide : 0 < Q) (by decide : 5 ≤ 16)))).1)
    _ [] base N bounded (by simp)
  let spent := fun p : World => charges m (forward G) [] ⟨p,by simp [RoK.Agrees]⟩
  have sum : (𝔼 p, spent p) ≤ N*rate :=
    (Fintype.expect_equiv emptyCompletion.symm spent (fun p => spent p.val) (fun _ => rfl)).le.trans total
  rw [←expect_sub_distrib]
  apply le_trans _ sum
  apply expect_le_expect
  intro p _
  have pos := nonneg k A slack tries cap tape n pad
  cases orig : branch p with
  | none =>
    simpa only [selected,orig,Bind.bind,Option.bind,win,Option.isSome_none,Bool.false_eq_true,ite_false,expect_const_zero,sub_self]
      using charges_nonneg m pos (forward G) [] (⟨p,by simp [RoK.Agrees]⟩ : CheckpointBlockVisit.Completion [])
  | some u =>
    obtain ⟨got,_,_,clean,_⟩ := (child_eq k A slack tries cap tape p u).1 orig
    let x := address k u p
    obtain ⟨s,site,old,fresh,_,_,_⟩ := CheckpointAbsorbedSite.returned_history k.app seed
      (CheckpointLambdaBlock.absorbedOps k.app seed) (CheckpointLambdaBlock.tail k.app seed)
      (CheckpointLambdaBlock.file_ops k.app seed) (CheckpointLambdaBlock.query k.app seed) p A u.1
      ((CheckpointSavedPair.raw_value k A p).symm.trans got) clean
    have addr := address_eq k u p
    dsimp only [CheckpointLambdaBlock.rawInput] at addr
    rw [←addr] at site fresh
    change (inspect x (forward G) []).run (answer p) = .found s at site
    change x ∉ s.before.map Prod.fst at fresh
    have found : (locate x (forward G) []).run (answer p) = .found s := by simpa only [inspect,List.map_nil,List.not_mem_nil,ite_false] using site
    have len := found_length x G [] p s N bounded found
    have small : s.before.length < Q^5 := (show s.before.length ≤ N by simpa using len).trans_lt room
    have bill := located_charge m pos x G [] (⟨p,by simp [RoK.Agrees]⟩ : CheckpointBlockVisit.Completion []) s old found
    have rd := (CheckpointFullTrial.accepted (address k) x branch p u).2 ⟨orig,rfl⟩
    have picked (bits) : selected k A slack tries cap tape p n pad bits =
        CheckpointFullTrial.run (address k) (bad k) fresh branch ⟨p,old⟩ n pad bits := by
      simp only [selected,orig,Bind.bind,Option.bind,←show x = address k u p from rfl,site,dite_eq_left (And.intro old fresh)]
    simp_rw [picked]
    simpa only [atQuery,dite_eq_left fresh,dite_eq_left small,m,miss,rd] using bill


noncomputable def digest (p : World) : Bool :=
  ((CheckpointSavedPair.raw k A).run p).any fun r => ((scan).run p).any fun u =>
    CheckpointPhysicalReport.checkBytes k.app seed (CheckpointReplayMatch.digestBytes k.app seed r.1 u.alternate.1)

noncomputable def failure (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) : ℝ :=
  if CheckpointScanRate.boundedReturn k A p ∧ digest k A slack tries cap tape p = false then
    1 - win (selected k A slack tries cap tape p n pad bits)
  else 0

private theorem initial_cover (p : World) :
    (if CheckpointScanRate.boundedReturn k A p ∧ digest k A slack tries cap tape p = false then (1:ℝ) else 0) ≤
      CheckpointRawReturn.initialLoss k A slack tries cap tape p + win (branch p) := by
  have pos : 0 ≤ win (branch p) := by unfold win; split <;> norm_num
  unfold CheckpointRawReturn.initialLoss
  by_cases bounded : CheckpointScanRate.boundedReturn k A p
  · simp only [bounded,true_and,ite_true]
    obtain ⟨r,got,short,_⟩ := bounded
    rw [got]
    by_cases clean : CheckpointBlockMatch.Clean k.app seed G p
    swap
    · simp only [clean,not_false_eq_true,ite_true]
      split <;> linarith
    simp only [clean,not_true_eq_false,ite_false]
    by_cases good : CheckpointRawReturn.boundedPair k A slack tries cap tape r p = true
    · have pair := good
      unfold CheckpointRawReturn.boundedPair at pair
      cases out : (scan).run p with
      | none => simp [out] at pair
      | some u =>
        simp only [out,Option.any_some,decide_eq_true_eq] at pair
        have ok := (child_eq k A slack tries cap tape p (r,u)).2 ⟨got,out,short,clean,pair⟩
        simp only [good,ite_true,ok,win,Option.isSome_some,ite_true,zero_add]
        split <;> norm_num
    · simp only [good,digest,got,Option.any_some]
      split <;> split <;> simp_all
  · simp only [bounded,false_and,ite_false,zero_add]
    exact pos

theorem from_initial_cover (S n pad : ℕ) (budget : MixedBound A S)
    {β : Type} (retry : Retry.Tape (Coin slack) tries → World → Retry.Tape (CheckpointFullTrial.Coin pad) n → Option β)
    (empty : ∀ inner p bits, child k A slack tries cap inner p = none → retry inner p bits = none)
    (loss : ℝ)
    (rate : ∀ inner, (𝔼 p : World, win (child k A slack tries cap inner p)) -
      (𝔼 p : World, 𝔼 bits, win (retry inner p bits)) ≤ loss) :
    let N := S+2*rowCost k.app seed
    N < Q^5 → S+rowCost k.app seed+S+1+tries*(S+rowCost k.app seed) ≤ cap →
    (𝔼 p : World, 𝔼 inner, 𝔼 outer, (if CheckpointScanRate.boundedReturn k A p ∧ digest k A slack tries cap inner p = false then 1 - win (retry inner p outer) else 0)) ≤
      CheckpointScanRate.idealLoss k S slack tries + loss := by
  intro N room fuel
  have firstLoss := CheckpointRawReturn.first_loss k A slack tries cap S budget
    ((show S ≤ N by dsimp [N]; omega).trans_lt room)
    (room.le.trans (Nat.pow_le_pow_right (by decide : 0 < Q) (by decide : 5 ≤ 12))) fuel
  have step := expect_le_expect (s := univ) (fun inner _ => rate inner)
  rw [Fintype.expect_const] at step
  have per (p : World) (inner : Retry.Tape (Coin slack) tries) (outer : Retry.Tape (CheckpointFullTrial.Coin pad) n) :
      (if CheckpointScanRate.boundedReturn k A p ∧ digest k A slack tries cap inner p = false then 1 - win (retry inner p outer) else 0) ≤ CheckpointRawReturn.initialLoss k A slack tries cap inner p +
        (win (child k A slack tries cap inner p) - win (retry inner p outer)) := by
    have cover := initial_cover k A slack tries cap inner p
    split
    next yes =>
      rw [ite_eq_left yes] at cover
      linarith
    next no =>
      rw [ite_eq_right no] at cover
      have first : 0 ≤ CheckpointRawReturn.initialLoss k A slack tries cap inner p := by
        unfold CheckpointRawReturn.initialLoss
        repeat' first | split
        all_goals norm_num
      cases h : child k A slack tries cap inner p with
      | none => simp only [empty inner p outer h,win,Option.isSome_none,Bool.false_eq_true,ite_false,sub_self,add_zero]; exact first
      | some u =>
        simp only [win,Option.isSome_some,ite_true]
        split <;> linarith
  have all := expect_le_expect (s := univ) (fun p _ => expect_le_expect (s := univ) (fun i _ =>
    expect_le_expect (s := univ) (fun o _ => per p i o)))
  simp_rw [expect_add_distrib,expect_sub_distrib,Fintype.expect_const] at all step
  rw [expect_comm univ univ (fun p inner => win (child k A slack tries cap inner p)),
    expect_comm univ univ (fun p inner => 𝔼 outer, win (retry inner p outer))] at all
  linarith only [firstLoss,step,all]

theorem bounded_loss (S n pad : ℕ) (budget : MixedBound A S) :
    let N := S+2*rowCost k.app seed
    N < Q^5 → S+rowCost k.app seed+S+1+tries*(S+rowCost k.app seed) ≤ cap →
    (𝔼 p : World, 𝔼 inner, 𝔼 outer, failure k A slack tries cap inner p n pad outer) ≤
      CheckpointScanRate.idealLoss k S slack tries + N*(1/((n:ℝ)+1) + n*(1/2^pad) + rootLoss N) := by
  intro N room fuel
  exact from_initial_cover k A slack tries cap S n pad budget
    (fun i p bits => selected k A slack tries cap i p n pad bits)
    (fun i p _ h => by simp only [selected,h,Bind.bind,Option.bind]) _
    (fun i => original_loss k A slack tries cap i S n pad budget room) room fuel

namespace Sumcheck
open CheckpointRealRound CheckpointRoundCausal CheckpointPhysicalReport CheckpointReplayCompare CheckpointKernelCheck
variable (j : Fin 25)

noncomputable def address (u : Pair) (p : World) := CheckpointRoundBlock.rawInput k.app seed j u.1.1 p

private theorem address_eq (u : Pair) (p : World) :
    address k j u p = CheckpointRoundBlock.rawInput k.app seed j u.1.1 p :=
  congrFun (congrFun (show address k j = fun u p => CheckpointRoundBlock.rawInput k.app seed j u.1.1 p from rfl) u) p

noncomputable def polynomial (p : World) (u : Pair) :=
  discrepancy k.app seed (leafOracle k.app seed p) u.1.1 (candidate (first k.app seed u.2) (second k.app seed u.2)) j

noncomputable def root (p : World) (u : Pair) (y : Block) :=
  decide (polynomial k j p u ≠ 0 ∧ (polynomial k j p u).eval (CheckpointRoundUniform.scalar y) = 0)

noncomputable def crossing (x : Block) (h : Hist Block) (p : World) :=
  (branch p).filter fun u => decide (root k j p u (p x) = true ∧
    ∃ s : Site Block (Option (Submission k.app seed)), (inspect x (forward G) []).run (answer p) = .found s ∧ s.before = h)

local notation "crossingAt" => crossing k A slack tries cap tape j x h
noncomputable abbrev trial := CheckpointFullTrial.run (address k j) (root k j) fresh crossingAt

noncomputable def reports (u v : Pair) : List (List UInt8) :=
  [CheckpointReplayMatch.digestBytes k.app seed u.1.1 v.1.1,kernelBytes k.app seed u.2 (first k.app seed v.2),
    kernelBytes k.app seed u.2 (second k.app seed v.2)]

noncomputable def report (p : CheckpointFullOutput.Completion h) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) :=
  (trial k A slack tries cap tape fresh j p n pad bits).bind fun out =>
    (reports k out.1 out.2.2).find? (checkBytes k.app seed)

theorem report_of_mem {α β : Type} (o : Option α) (f : α → List β) (test : β → Bool) (v : α)
    (hit : o = some v) (good : ∃ b ∈ f v, test b = true) :
    ∃ b, (o.bind fun v => (f v).find? test) = some b ∧ test b = true := by
  subst o
  cases chosen : (f v).find? test with
  | none =>
    obtain ⟨b,mem,ok⟩ := good
    exact (List.find?_eq_none.mp chosen b mem ok).elim
  | some b => exact ⟨b,chosen,List.find?_some chosen⟩

private theorem valid_reports (p : CheckpointFullOutput.Completion h) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n)
    (u v : Pair) (q : World) (hit : trial k A slack tries cap tape fresh j p n pad bits = some (u,q,v)) :
    ∃ bs ∈ reports k u v, checkBytes k.app seed bs = true := by
  obtain ⟨one,two,old,new,agree,noRoot⟩ := CheckpointFullTrial.run_result (address k j) (root k j) fresh crossingAt p n pad bits u v q hit
  simp only [crossing,Option.filter_eq_some_iff,decide_eq_true_eq] at one two
  obtain ⟨hu,atOld,s,site,before⟩ := one
  obtain ⟨hv,_⟩ := two
  obtain ⟨a,_,depth,clean,bl,bt,ne⟩ := (child_eq k A slack tries cap tape p.val u).1 hu
  obtain ⟨b,_,depth',clean',bz,bw,di⟩ := (child_eq k A slack tries cap tape q v).1 hv
  rw [address_eq] at old new
  rw [←old] at site
  rcases CheckpointScanResidual.replay_round k p.val j A q u.1 v.1 s a b clean clean' depth depth' site (before ▸ agree)
    (old.trans new.symm) (first k.app seed u.2) (second k.app seed u.2) (first k.app seed v.2) (second k.app seed v.2) bl bt bz bw ne di with dig | left | right | ⟨_,eqn⟩
  · exact ⟨_,List.mem_cons_self,dig⟩
  · exact ⟨_,List.mem_cons_of_mem _ List.mem_cons_self,(checkBytes_encode k.app seed (.msis (difference (first k.app seed u.2) (second k.app seed u.2) (first k.app seed v.2)))).trans left⟩
  · exact ⟨_,List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self),(checkBytes_encode k.app seed (.msis (difference (first k.app seed u.2) (second k.app seed u.2) (second k.app seed v.2)))).trans right⟩
  · change polynomial k j p.val u = polynomial k j q v at eqn
    unfold root at atOld noRoot
    rw [eqn] at atOld
    exact (Bool.false_ne_true (noRoot.symm.trans atOld)).elim

theorem produces (p : CheckpointFullOutput.Completion h) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n)
    (u v : Pair) (q : World) (hit : trial k A slack tries cap tape fresh j p n pad bits = some (u,q,v)) :
    ∃ b, report k A slack tries cap tape fresh j p n pad bits = some b ∧ checkBytes k.app seed b = true := by
  have found := valid_reports k A slack tries cap tape fresh j p n pad bits u v q hit
  exact report_of_mem (trial k A slack tries cap tape fresh j p n pad bits) (fun out => reports k out.1 out.2.2)
    (checkBytes k.app seed) (u,q,v) hit found

theorem loss_work (base : CheckpointFullOutput.Completion h) (N n pad : ℕ) (size : h.length ≤ N) (room : N < Q^16) :
    (𝔼 p : CheckpointFullOutput.Completion h, win (CheckpointFullTrial.readAt (address k j) x crossingAt p.val)) -
      (𝔼 p : CheckpointFullOutput.Completion h, 𝔼 bits, win (report k A slack tries cap tape fresh j p n pad bits)) ≤
        1/((n:ℝ)+1) + n*(1/2^pad) + CheckpointRoundUniform.rootLoss N ∧
    (𝔼 p : CheckpointFullOutput.Completion h, 𝔼 bits, ((CheckpointFullTrial.calls (address k j) fresh crossingAt p n pad bits) : ℝ)) ≤
      1+CheckpointSampledWork.workBias n pad := by
  refine ⟨?_,CheckpointFullTrial.fixed_work (address k j) fresh crossingAt base n pad⟩
  have eqn (p : CheckpointFullOutput.Completion h) (bits) : win (report k A slack tries cap tape fresh j p n pad bits) =
      win (trial k A slack tries cap tape fresh j p n pad bits) := by
    cases out : trial k A slack tries cap tape fresh j p n pad bits with
    | none => simp only [report,out,Option.bind_none]; rfl
    | some t =>
      obtain ⟨_,yes,_⟩ := produces k A slack tries cap tape fresh j p n pad bits t.1 t.2.2 t.2.1 out
      rw [yes]; rfl
  simp_rw [eqn]
  apply CheckpointFullTrial.fixed_rate (address k j) (root k j) fresh crossingAt base n pad _ (by unfold CheckpointRoundUniform.rootLoss; positivity)
  intro q u _
  change (𝔼 y : Unused h, flag (decide (polynomial k j q.val u ≠ 0 ∧ _))) ≤ _
  by_cases zero : polynomial k j q.val u = 0
  · simp only [zero,ne_self_iff_false,false_and,decide_false,flag,Bool.false_eq_true,ite_false,expect_const_zero]
    unfold CheckpointRoundUniform.rootLoss
    positivity
  · simpa only [flag,ne_eq,zero,not_false_eq_true,true_and,decide_eq_true_eq] using
      CheckpointRoundUniform.unused_root (polynomial k j q.val u) zero (round_degree ..) h N size room

noncomputable def initial (p : World) : Option Pair :=
  (branch p).filter fun u => root k j p u (p (address k j u p))

noncomputable def selected (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) := do
  let u ← initial k A slack tries cap tape j p
  let x := address k j u p
  match (inspect x (forward G) []).run (answer p) with
  | .found s =>
    if live : RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst then
      report k A slack tries cap tape live.2 j ⟨p,live.1⟩ n pad bits
    else none
  | _ => none

noncomputable def miss (n pad : ℕ) : Measure (Option (Submission k.app seed)) :=
  fun x _ h fresh _ p =>
    win (CheckpointFullTrial.readAt (address k j) x (crossing k A slack tries cap tape j x h) p.val) -
      𝔼 bits, win (report k A slack tries cap tape fresh j p n pad bits)

private theorem nonneg (n pad : ℕ) (x next h fresh fits p) :
    0 ≤ miss k A slack tries cap tape j n pad x next h fresh fits p := by
  apply sub_nonneg.mpr
  apply Finset.expect_le Finset.univ_nonempty
  intro bits _
  cases got : trial k A slack tries cap tape fresh j p n pad bits with
  | none =>
    simp only [report,got,Option.bind_none,win,Option.isSome_none,Bool.false_eq_true,ite_false]; split <;> norm_num
  | some val =>
    obtain ⟨u,q,v⟩ := val
    obtain ⟨_,hit,_⟩ := produces k A slack tries cap tape fresh j p n pad bits u v q got
    obtain ⟨orig,_,addr,_⟩ := CheckpointFullTrial.run_result (address k j) (root k j) fresh (crossing k A slack tries cap tape j x h) p n pad bits u v q got
    rw [(CheckpointFullTrial.accepted (address k j) x (crossing k A slack tries cap tape j x h) p.val u).2 ⟨orig,addr⟩,hit]
    exact le_rfl

theorem original_loss (S n pad : ℕ) (budget : MixedBound A S) :
    let N := S+2*rowCost k.app seed
    N < Q^5 →
    (𝔼 p : World, win (initial k A slack tries cap tape j p)) - (𝔼 p : World, 𝔼 bits, win (selected k A slack tries cap tape j p n pad bits)) ≤
      N*(1/((n:ℝ)+1) + n*(1/2^pad) + CheckpointRoundUniform.rootLoss N) := by
  intro N room
  let m := miss k A slack tries cap tape j n pad
  let rate : ℝ := 1/((n:ℝ)+1) + n*(1/2^pad) + CheckpointRoundUniform.rootLoss N
  have bounded := mixed_bound k.app seed _ N (guard_budget k.app seed A S budget)
  let base := emptyCompletion.symm (Equiv.refl Block)
  have total := charges_bound m rate (by unfold rate CheckpointRoundUniform.rootLoss; positivity) N room
    (fun x _ h fresh _ live len => by
      simp only [m,miss]
      rw [expect_sub_distrib]
      exact (loss_work k A slack tries cap tape fresh j (Classical.choice live) N n pad len
        (room.trans_le (Nat.pow_le_pow_right (by decide : 0 < Q) (by decide : 5 ≤ 16)))).1)
    _ [] base N bounded (by simp)
  let spent := fun p : World => charges m (forward G) [] ⟨p,by simp [RoK.Agrees]⟩
  have sum : (𝔼 p, spent p) ≤ N*rate :=
    (Fintype.expect_equiv emptyCompletion.symm spent (fun p => spent p.val) (fun _ => rfl)).le.trans total
  rw [←expect_sub_distrib]
  apply le_trans _ sum
  apply expect_le_expect
  intro p _
  have pos := nonneg k A slack tries cap tape j n pad
  cases orig : initial k A slack tries cap tape j p with
  | none =>
    simpa only [selected,orig,Bind.bind,Option.bind,win,Option.isSome_none,Bool.false_eq_true,ite_false,expect_const_zero,sub_self]
      using charges_nonneg m pos (forward G) [] (⟨p,by simp [RoK.Agrees]⟩ : CheckpointBlockVisit.Completion [])
  | some u =>
    obtain ⟨raw,good⟩ := Option.filter_eq_some_iff.mp orig
    obtain ⟨got,_,_,clean,_⟩ := (child_eq k A slack tries cap tape p u).1 raw
    let x := address k j u p
    obtain ⟨s,site,old,fresh,_,_,_⟩ := CheckpointAbsorbedSite.returned_history k.app seed
      (CheckpointRoundBlock.absorbedOps k.app seed j) (CheckpointRoundBlock.tail k.app seed j)
      (CheckpointRoundBlock.file_ops k.app seed j) (CheckpointRoundBlock.query k.app seed j) p A u.1
      ((CheckpointSavedPair.raw_value k A p).symm.trans got) clean
    have addr := address_eq k j u p
    dsimp only [CheckpointRoundBlock.rawInput] at addr
    rw [←addr] at site fresh
    change (inspect x (forward G) []).run (answer p) = .found s at site
    change x ∉ s.before.map Prod.fst at fresh
    have found : (locate x (forward G) []).run (answer p) = .found s := by simpa only [inspect,List.map_nil,List.not_mem_nil,ite_false] using site
    have len := found_length x G [] p s N bounded found
    have small : s.before.length < Q^5 := (show s.before.length ≤ N by simpa using len).trans_lt room
    have bill := located_charge m pos x G [] (⟨p,by simp [RoK.Agrees]⟩ : CheckpointBlockVisit.Completion []) s old found
    have crosses : crossing k A slack tries cap tape j x s.before p = some u :=
      Option.filter_eq_some_iff.mpr ⟨raw,decide_eq_true ⟨good,s,site,rfl⟩⟩
    have rd := (CheckpointFullTrial.accepted (address k j) x _ p u).2 ⟨crosses,rfl⟩
    have picked (bits) : selected k A slack tries cap tape j p n pad bits =
        report k A slack tries cap tape fresh j ⟨p,old⟩ n pad bits := by
      simp only [selected,orig,Bind.bind,Option.bind,←show x = address k j u p from rfl,site,dite_eq_left (And.intro old fresh)]
    simp_rw [picked]
    simpa only [atQuery,dite_eq_left fresh,dite_eq_left small,m,miss,rd] using bill

end Sumcheck

end ProtogaLattice.Exec.IVC.CheckpointStackingRetry
