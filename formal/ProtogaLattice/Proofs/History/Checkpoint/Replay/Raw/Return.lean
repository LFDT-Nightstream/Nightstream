import ProtogaLattice.Proofs.History.Checkpoint.Replay.ShiftedRate
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.AdaptiveReturn

/-! # Finite-bit retries at the initial address of a bounded raw submission -/

namespace ProtogaLattice.Exec.IVC.CheckpointRawReturn
open Protocols.IVC LaneCost AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockExposure
  CheckpointBlockWork CheckpointBlockMatch CheckpointEmbeddedSite CheckpointVerifierBudget CheckpointSavedPair
  CheckpointPermutation CheckpointInitialWalk CheckpointInitialResample CheckpointReturnDensity
  CheckpointInitialAverage CheckpointShiftedRate CheckpointBlockChosen CheckpointBlockVisits
  CheckpointInitialBlock RoK.SelectedCheckpoint RoK.PermQuery OracleSpec OracleComp Finset Fintype
open scoped BigOperators Classical
variable (k : KeyInput) (A : OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))
local notation "seed" => List.ofFn k.seed
local notation "G" => guarded k A
local notation "Row" => Submission k.app seed

variable (keep : Submission k.app (List.ofFn k.seed) → Equiv.Perm Block → Bool)

noncomputable def marks (x : Block) (p : Equiv.Perm Block) : Bool :=
  decide (CheckpointScanRate.boundedReturn k A p ∧ Clean k.app seed G p ∧
    ∃ r : Row, (raw k A).run p = some r ∧ rawInput k.app seed r.1 p = x ∧ keep r p = true)

variable {h : CheckpointInitialWalk.History} {x : Block} {cs : Profile}

noncomputable def replayMarked (mark : Block → Equiv.Perm Block → Bool) (ok : FreshProfile h x cs) (p : Completion h x cs) (padding n : ℕ)
    (bits : Retry.Tape (CheckpointWalkTrial.Coin padding) n) : Option (Equiv.Perm Block) :=
  let world := fun coin => (withRates ok p (sample padding coin)).val
  if mark x p.val then
    ((Retry.search (fun coin => mark x (world coin)) n bits).1.filter
      (fun coin => decide (sample padding coin ≠ rates p.val x))).map world
  else none

theorem marked_loss (mark : Block → Equiv.Perm Block → Bool) (ok : FreshProfile h x cs) (p : Completion h x cs) (padding n : ℕ) :
    forkLoss ok (fun u => mark x u.val) padding n p =
      𝔼 bits, if mark x p.val ∧ (replayMarked mark ok p padding n bits).isNone then (1:ℝ) else 0 := by
  unfold forkLoss replayMarked
  dsimp only
  split
  next first =>
    apply expect_congr rfl
    intro tape _
    simp only [first,true_and,Option.isNone_map]
    cases (Retry.search _ n tape).1 with
    | none => simp [Retry.miss]
    | some b =>
      by_cases same : sample padding b = rates p.val x <;> simp [Retry.miss,same]
  next first => simp [first]

noncomputable def replay (ok : FreshProfile h x cs) (p : Completion h x cs) (padding n : ℕ)
    (bits : Retry.Tape (CheckpointWalkTrial.Coin padding) n) : Option (Equiv.Perm Block) := replayMarked (marks k A keep) ok p padding n bits

theorem replay_loss (ok : FreshProfile h x cs) (p : Completion h x cs) (padding n : ℕ) :
    forkLoss ok (fun u => marks k A keep x u.val) padding n p =
      𝔼 bits, if marks k A keep x p.val ∧ (replay k A keep ok p padding n bits).isNone then (1:ℝ) else 0 :=
  marked_loss (marks k A keep) ok p padding n

open HistoryFoldCollision in
theorem replay_identity (s : Site Block (Option Row)) (ok : FreshProfile s.before x cs)
    (p : Completion s.before x cs)
    (site : (inspect x (forward G) []).run (answer p.val) = .found s)
    (padding n : ℕ) (bits : Retry.Tape (CheckpointWalkTrial.Coin padding) n) (q : Equiv.Perm Block)
    (hit : replay k A keep ok p padding n bits = some q) :
    RoK.Agrees q s.before ∧ rates q x ≠ rates p.val x ∧ CheckpointScanRate.boundedReturn k A q ∧
      ∃ r t : Row, (raw k A).run p.val = some r ∧ (raw k A).run q = some t ∧ keep r p.val = true ∧ keep t q = true ∧
        (fileStatement k.app seed r.1 = fileStatement k.app seed t.1 ∨
          CheckpointPhysicalReport.checkBytes k.app seed (CheckpointReplayMatch.digestBytes k.app seed r.1 t.1) = true) := by
  unfold replay replayMarked at hit
  dsimp only at hit
  split at hit
  next first =>
    obtain ⟨b,kept,rfl⟩ := Option.map_eq_some_iff.mp hit
    obtain ⟨found,distinct⟩ := Option.filter_eq_some_iff.mp kept
    obtain ⟨⟨r,ret,depth,_⟩,clean,r',one,addr,keptP⟩ := of_decide_eq_true first
    have eqr := Option.some.inj (one.symm.trans ret)
    subst r'
    have second := search_read _ n bits b found
    obtain ⟨bounded,clean',t,two,addr',keptQ⟩ := of_decide_eq_true second
    obtain ⟨t',other,depth',pred⟩ := bounded
    have eqt := Option.some.inj (other.symm.trans two)
    subst t'
    obtain ⟨agree,_,rate⟩ := realized ok p (sample padding b)
    refine ⟨agree,fun same => (of_decide_eq_true distinct) (rate.symm.trans same),?_,r,t,ret,two,keptP,keptQ,?_⟩
    · exact ⟨t,two,depth',pred⟩
    · exact (returned_identity k A _ _ r t s ret two clean clean' depth depth' (by rw [addr]; exact site) agree
        (addr.trans addr'.symm)).imp_right And.right
  next => contradiction

noncomputable def markedSiteLoss (mark : Block → Equiv.Perm Block → Bool) (padding n : ℕ) : SiteScore := fun {h} p x =>
  if ok : FreshProfile h x (profile p.val x) then
    forkLoss ok (fun u => mark x u.val) padding n ⟨p.val,p.property,rfl⟩
  else 1

theorem marked_bounds (mark : Block → Equiv.Perm Block → Bool) (padding n : ℕ) (p : Worlds h) (x : Block) :
    0 ≤ markedSiteLoss mark padding n p x ∧ markedSiteLoss mark padding n p x ≤ 1 := by
  unfold markedSiteLoss
  split
  next ok =>
    rw [marked_loss]
    constructor
    · apply expect_nonneg
      intro _ _
      split <;> norm_num
    · apply Finset.expect_le Finset.univ_nonempty
      intro _ _
      split <;> norm_num
  next => norm_num

theorem preset_visits {α : Type} (mark : Block → Equiv.Perm Block → Bool) (padding n : ℕ)
    (program : Run α) (h : CheckpointBlockVisits.History) (start : Worlds h) (calls : ℕ)
    (budget : program.QueryBound calls) (room : h.length + calls < Params.v1Modulus^5) :
    (𝔼 p : Worlds h, charges (siteMeasure (markedSiteLoss mark padding n)) program h p) ≤
      calls * (CheckpointAdaptiveReturn.retryBound padding n + capLoss (h.length + calls)) := by
  let N := h.length + calls
  let δ := CheckpointAdaptiveReturn.retryBound padding n
  have pos : 0 ≤ δ := by unfold δ CheckpointAdaptiveReturn.retryBound; positivity
  apply charges_bound _ (δ+capLoss N) (by unfold capLoss; positivity) N room _ program h start calls budget le_rfl
  intro x next h fresh fits live size
  apply (restrict_mean live.some fresh (fun p => markedSiteLoss mark padding n p x) δ pos 1 zero_le_one N size
    (CheckpointInitialRate.room_walk room) _ _).trans_eq (by rw [one_mul])
  · intro cs ok nonempty
    have per (p : Completion h x cs) : markedSiteLoss mark padding n ⟨p.val,p.property.1⟩ x =
        forkLoss ok (fun u => mark x u.val) padding n p := by
      obtain ⟨w,agree,rfl⟩ := p
      simp only [markedSiteLoss,dite_eq_left ok]
    simp_rw [per]
    exact fixed_checkpoint ok nonempty.some _ padding n
  · intro p _
    exact (marked_bounds mark padding n p x).2

theorem selected_marked_retry (mark : Block → Equiv.Perm Block → Bool) (padding n S : ℕ) (budget : MixedBound A S) :
    let N := S+2*rowCost k.app seed
    N < Params.v1Modulus^5 →
    (𝔼 p, selectedScore k A (markedSiteLoss mark padding n) p) ≤
      capacityLoss N + N*(CheckpointAdaptiveReturn.retryBound padding n + capLoss N) := by
  intro N room
  apply selected_mean k A _ (fun _ p x => (marked_bounds mark padding n p x).1)
    (fun _ p x => (marked_bounds mark padding n p x).2) S budget _ room
  simpa only [List.length_nil,zero_add,N] using preset_visits mark padding n (forward G) []
    ⟨Equiv.refl _,by simp [RoK.Agrees]⟩ N (mixed_bound k.app seed _ N (guard_budget k.app seed A S budget)) (by simpa using room)

noncomputable def siteLoss (padding n : ℕ) : SiteScore := markedSiteLoss (marks k A keep) padding n

private theorem loss_bounds (padding n : ℕ) (p : Worlds h) (x : Block) :
    0 ≤ siteLoss k A keep padding n p x ∧ siteLoss k A keep padding n p x ≤ 1 :=
  marked_bounds (marks k A keep) padding n p x

theorem selected_retry (padding n S : ℕ) (budget : MixedBound A S) :
    let N := S+2*rowCost k.app seed
    N < Params.v1Modulus^5 →
    (𝔼 p, selectedScore k A (siteLoss k A keep padding n) p) ≤
      capacityLoss N + N*(CheckpointAdaptiveReturn.retryBound padding n + capLoss N) :=
  selected_marked_retry k A (marks k A keep) padding n S budget

open CheckpointPairCertificate CheckpointPairProgram CheckpointNestedBlock CheckpointPredecessor
  CheckpointKernelCheck HistoryFoldCollision
variable (slack tries cap : ℕ) (inner : Retry.Tape (Coin slack) tries)
local notation "scan" => CheckpointPairFuel.cutoff cap (CheckpointRepeatedScan.run k A slack tries inner)

noncomputable def boundedPair (r : Row) (p : Equiv.Perm Block) : Bool :=
  ((scan).run p).any fun u => decide (Bounded k.app seed r.1 (first k.app seed u) ∧
    Bounded k.app seed r.1 (second k.app seed u) ∧ (first k.app seed u).1 ≠ (second k.app seed u).1)

open CheckpointRepeatedAddress CheckpointRepeatedFork CheckpointFinalBlock CheckpointBlockVisit
  CheckpointSavedPrediction in
theorem original_pair (p : Equiv.Perm Block) (r : Row) (got : (raw k A).run p = some r)
    (small : r.1.folds < 64) (good : predicts k r (finalWords (p (finalInput k.app seed r.1 p))))
    (seen : producerRead k A p) (clean : Clean k.app seed G p) (S : ℕ) (bound : MixedBound A S)
    (room : S < Params.v1Modulus^5)
    (fuel : S+rowCost k.app seed+S+1+tries*(S+rowCost k.app seed) ≤ cap)
    (u : Reading k.app seed) (pair : (scan).run p = some u) :
    boundedPair k A slack tries cap inner r p = true ∨
      CheckpointPhysicalReport.checkBytes k.app seed (CheckpointReplayMatch.digestBytes k.app seed r.1 u.alternate.1) = true := by
  obtain ⟨r',s,ret,found,site,old,fresh,_⟩ := recovered k A p seen
  cases Option.some.inj (ret.symm.trans got)
  let x := finalInput k.app seed r.1 p
  have len := found_length x _ [] p s S (mixed_bound k.app seed A S bound) found
  have fits : s.before.length < Params.v1Modulus^5 := (show s.before.length ≤ S by simpa using len).trans_lt room
  let test := read k x s.next s.before
  let base : CheckpointBlockVisit.Completion s.before := ⟨p,old⟩
  let out := trial base fresh fits test slack tries inner
  have time : out.2 ≤ tries := (trial_count base fresh fits test slack tries inner).trans_le (search_calls_le ..)
  have law := CheckpointRepeatedScan.located_run k A p r x s site found old fresh fits S bound slack tries inner
  rw [CheckpointPairFuel.cutoff_value p cap _ (law.2.trans ((Nat.add_le_add_left (Nat.mul_le_mul_right _ time) _).trans fuel)),law.1] at pair
  obtain ⟨⟨q,t⟩,hit,rfl⟩ := Option.map_eq_some_iff.mp pair
  obtain ⟨_,other,_,_,ne⟩ := alternative k A p x s found old fresh fits tries (trialTape base fits slack tries inner) q t hit
  have start : compatible k x s.before p r :=
    ⟨small,rfl,good,logged_prefix k A p r got s found clean⟩
  rcases distinct_openings k p q x s.before r t start other (unique_prefix k A p x s found clean) ne with coll | opening
  · exact Or.inr (CheckpointReplayMatch.checked_digest _ _ _ _ coll)
  · left
    unfold boundedPair
    have matchScan := (CheckpointPairFuel.cutoff_value p cap _
      (law.2.trans ((Nat.add_le_add_left (Nat.mul_le_mul_right _ time) _).trans fuel))).trans law.1
    rw [matchScan,hit]
    apply decide_eq_true
    exact ⟨good.2,opening.2.2.1,fun eq => ne (RqC.toRq_injective eq.symm)⟩

local notation "eligible" => boundedPair k A slack tries cap inner

open CheckpointRepeatedAddress CheckpointFinalBlock CheckpointSavedPrediction CheckpointScanRate
noncomputable def initialLoss (p : Equiv.Perm Block) : ℝ :=
  if boundedReturn k A p then
    match (raw k A).run p with
    | none => 1
    | some r =>
      if ¬ Clean k.app seed G p then 1 else
      if eligible r p then 0 else
      if ((scan).run p).any (fun u => CheckpointPhysicalReport.checkBytes k.app seed
          (CheckpointReplayMatch.digestBytes k.app seed r.1 u.alternate.1)) then 0 else 1
  else 0

private theorem ready (p : Equiv.Perm Block) (S : ℕ) (bound : MixedBound A S) (room : S < Params.v1Modulus^5)
    (ok : boundedReturn k A p ∧ Clean k.app seed G p ∧ producerRead k A p) : admits k A p := by
  obtain ⟨⟨r,got,small,good⟩,clean,seen⟩ := ok
  obtain ⟨u,s,out,found,report,old,fresh,_⟩ := recovered k A p seen
  cases Option.some.inj (got.symm.trans out)
  have len := found_length _ _ [] p s S (mixed_bound k.app seed A S bound) found
  have hit := CheckpointRepeatedFork.original k A p r s got found clean small good
  exact ⟨r,_,s,report,found,old,fresh,(show s.before.length ≤ S by simpa using len).trans_lt room,by rw [hit]; rfl⟩

private theorem initial_charge (p : Equiv.Perm Block) (S : ℕ) (bound : MixedBound A S) (room : S < Params.v1Modulus^5)
    (fuel : S+rowCost k.app seed+S+1+tries*(S+rowCost k.app seed) ≤ cap) :
    initialLoss k A slack tries cap inner p ≤
      (if ¬ Clean k.app seed G p then (1:ℝ) else 0) + win k A p +
      (if boundedReturn k A p ∧ Clean k.app seed G p ∧ producerRead k A p then
        (if ((scan).run p).isNone then 1 else 0) else 0) := by
  have pos : 0 ≤ win k A p := by unfold CheckpointSavedPrediction.win; split <;> norm_num
  unfold initialLoss
  by_cases bounded : boundedReturn k A p
  · rw [ite_eq_left bounded]
    obtain ⟨r,got,small,good⟩ := bounded
    rw [got]
    by_cases clean : Clean k.app seed G p
    · simp only [ite_eq_right (not_not_intro clean),zero_add]
      by_cases seen : producerRead k A p
      · rw [ite_eq_left (show boundedReturn k A p ∧ Clean k.app seed G p ∧ producerRead k A p from ⟨⟨r,got,small,good⟩,clean,seen⟩)]
        cases out : (scan).run p with
        | none => simp only [Option.any_none,Bool.false_eq_true,ite_false,Option.isNone_none,ite_true]; split <;> linarith
        | some u =>
          rcases original_pair k A slack tries cap inner p r got small good seen clean S bound room fuel u out with pair | collision
          · simp [pair,pos]
          · simp only [Option.any_some,collision,ite_true,ite_self,Option.isNone_some,Bool.false_eq_true,ite_false,add_zero]
            exact pos
      · have unread : finalInput k.app seed r.1 p ∉ (prefixLog k.app seed r.1 p (raw k A)).map Prod.fst := by
          intro address
          exact escapes k A p ⟨r,got,fun mem => seen ⟨r,got,mem⟩,address⟩ clean
        rw [returned_value k A p r got,ite_eq_left (And.intro unread good)]
        simp only [seen,and_false,ite_false,add_zero]
        split <;> norm_num
        split <;> norm_num
    · simp [clean,pos]
  · simp [bounded]
    split <;> linarith

theorem first_loss (slack tries cap S : ℕ) (bound : MixedBound A S) (room : S < Params.v1Modulus^5)
    (fits : S+2*rowCost k.app seed ≤ Params.v1Modulus^12)
    (fuel : S+rowCost k.app seed+S+1+tries*(S+rowCost k.app seed) ≤ cap) :
    (𝔼 p, 𝔼 bits, initialLoss k A slack tries cap bits p) ≤ idealLoss k S slack tries := by
  let event := fun p => boundedReturn k A p ∧ Clean k.app seed G p ∧ producerRead k A p
  have retry := original_rate k A event S slack tries cap bound room fuel
  have yes (p) : ¬(event p ∧ ¬admits k A p) := fun h => h.2 (ready k A p S bound room h.1)
  simp only [yes,ite_false,expect_const_zero,zero_add] at retry
  let dirty := fun p => if ¬Clean k.app seed G p then (1:ℝ) else 0
  have per (p : Equiv.Perm Block) : (𝔼 b, initialLoss k A slack tries cap b p) ≤
      dirty p + win k A p + (if event p then miss k A p slack tries cap else 0) := by
    have mean := expect_le_expect (s := univ) (fun b _ => initial_charge k A slack tries cap b p S bound room fuel)
    by_cases ok : event p
    · simpa only [event,ite_eq_left ok,expect_add_distrib,Fintype.expect_const,CheckpointScanRate.miss,dirty] using mean
    · simpa only [event,ite_eq_right ok,add_zero,Fintype.expect_const,dirty] using mean
  have capacity := CheckpointBlockCoverage.capacity_loss (tag k.app seed) (forward G) _
    (mixed_bound k.app seed _ _ (guard_budget k.app seed A S bound)) fits
  have cast := (Rat.cast_le (K := ℝ)).mpr capacity
  push_cast at cast
  have capBound : (𝔼 p, dirty p) ≤ capacityLoss (S+2*rowCost k.app seed) := by
    rw [Fintype.expect_eq_sum_div_card,Finset.sum_boole,Fintype.card_perm]
    simpa only [Clean,not_not,capacityLoss,Nat.cast_pow,Nat.cast_add,Nat.cast_mul,Nat.cast_ofNat] using cast
  have space : S+rowCost k.app seed < Params.v1Modulus^16 :=
    (show S+rowCost k.app seed ≤ S+2*rowCost k.app seed by omega).trans_lt (fits.trans_lt (by decide +kernel))
  have mean := expect_le_expect (s := univ) (fun p _ => per p)
  rw [expect_add_distrib,expect_add_distrib] at mean
  have pred := ideal_win k A S bound space
  apply mean.trans
  unfold idealLoss
  apply add_le_add (add_le_add capBound pred)
  apply le_trans _ retry
  apply expect_le_expect
  intro p _
  by_cases mark : event p <;> simp only [mark,ite_true,ite_false,le_refl]


theorem pair_retry (padding n S : ℕ) (budget : MixedBound A S) :
    let N := S+2*rowCost k.app seed
    N < Params.v1Modulus^5 →
    (𝔼 p, selectedScore k A (siteLoss k A eligible padding n) p) ≤
      capacityLoss N + N*(CheckpointAdaptiveReturn.retryBound padding n + capLoss N) :=
  selected_retry k A eligible padding n S budget

noncomputable def failedReplay (padding n : ℕ) (p : Equiv.Perm Block) : ℝ :=
  if ∃ r : Row, (raw k A).run p = some r ∧ marks k A eligible (rawInput k.app seed r.1 p) p then
    selectedScore k A (siteLoss k A eligible padding n) p
  else initialLoss k A slack tries cap inner p

private theorem charge_replay (padding n : ℕ) (p : Equiv.Perm Block) :
    failedReplay k A slack tries cap inner padding n p ≤ initialLoss k A slack tries cap inner p +
      selectedScore k A (siteLoss k A eligible padding n) p := by
  unfold failedReplay
  split
  · apply le_add_of_nonneg_left
    unfold initialLoss
    split <;> norm_num
    split <;> try norm_num
    repeat' split
    all_goals norm_num
  · apply le_add_of_nonneg_right
    unfold selectedScore
    split <;> norm_num
    split <;> try norm_num
    split
    · exact (loss_bounds k A eligible padding n _ _).1
    · norm_num

theorem original_retry (slack tries cap padding n S : ℕ) (bound : MixedBound A S) :
    let R := rowCost k.app seed
    let N := S+2*R
    N < Params.v1Modulus^5 → S+R+S+1+tries*(S+R) ≤ cap →
    (𝔼 p, 𝔼 b, failedReplay k A slack tries cap b padding n p) ≤
      idealLoss k S slack tries + (capacityLoss N + N*(CheckpointAdaptiveReturn.retryBound padding n + capLoss N)) := by
  intro R N room fuel
  have fits := room.le.trans (Nat.pow_le_pow_right (by decide : 0 < Params.v1Modulus) (by decide : 5 ≤ 12))
  have first := first_loss k A slack tries cap S bound (Nat.le_add_right S _ |>.trans_lt room) fits fuel
  have outer := expect_le_expect (s := univ) (fun b _ => pair_retry k A slack tries cap b padding n S bound room)
  rw [Fintype.expect_const,expect_comm] at outer
  have per := expect_le_expect (s := univ) (fun p _ => expect_le_expect (s := univ)
    (fun b _ => charge_replay k A slack tries cap b padding n p))
  simp_rw [expect_add_distrib] at per
  exact per.trans (add_le_add first outer)

theorem pair_outcome (s : Site Block (Option Row)) (ok : FreshProfile s.before x cs)
    (p : Completion s.before x cs) (site : (inspect x (forward G) []).run (answer p.val) = .found s)
    (padding n : ℕ) (bits : Retry.Tape (CheckpointWalkTrial.Coin padding) n) (q : Equiv.Perm Block)
    (hit : replay k A eligible ok p padding n bits = some q) :
    ∃ (r t : Row) (u v : Reading k.app seed), (raw k A).run p.val = some r ∧ (raw k A).run q = some t ∧
      (scan).run p.val = some u ∧ (scan).run q = some v ∧
      (CheckpointPhysicalReport.checkBytes k.app seed (CheckpointReplayMatch.digestBytes k.app seed r.1 t.1) = true ∨
        (fileStatement k.app seed r.1 = fileStatement k.app seed t.1 ∧
          (candidate (first k.app seed v) (second k.app seed v) = candidate (first k.app seed u) (second k.app seed u) ∨
            kernel k.app seed (difference (first k.app seed u) (second k.app seed u) (first k.app seed v)) = true ∨
            kernel k.app seed (difference (first k.app seed u) (second k.app seed u) (second k.app seed v)) = true))) := by
  obtain ⟨_,_,_,r,t,one,two,hu,hv,id⟩ := replay_identity k A eligible s ok p site padding n bits q hit
  unfold boundedPair at hu hv
  cases left : (scan).run p.val with
  | none => simp [left] at hu
  | some u =>
    cases right : (scan).run q with
    | none => simp [right] at hv
    | some v =>
      simp only [left,right,Option.any_some,decide_eq_true_eq] at hu hv
      refine ⟨r,t,u,v,one,two,rfl,rfl,?_⟩
      rcases id with same | collision
      · have matchFile : Matches k.app seed r.1 t.1 :=
          ⟨congrArg (fun st => st.acc.cm) same,congrArg (fun st => st.fresh) same⟩
        exact Or.inr ⟨same,CheckpointPairComparison.bounded_pairs k.app seed r.1 _ _ _ _
          hu.1 hu.2.1 (transport _ _ matchFile hv.1) (transport _ _ matchFile hv.2.1) hu.2.2 hv.2.2⟩
      · exact Or.inl collision

end ProtogaLattice.Exec.IVC.CheckpointRawReturn
