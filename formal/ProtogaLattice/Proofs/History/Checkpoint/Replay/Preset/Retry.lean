import ProtogaLattice.Proofs.History.Checkpoint.Replay.Raw.Return
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Setup.Projection

/-! # Finite retries at a selected forward query after a preset permutation history -/

namespace ProtogaLattice.Exec.IVC.CheckpointPresetRetry
open CheckpointPermutation RoK.SelectedCheckpoint RoK.PermQuery CheckpointBlockVisits CheckpointBlockChosen
  CheckpointInitialAverage CheckpointShiftedRate CheckpointRawReturn Finset
open scoped BigOperators Classical
attribute [local irreducible] Params.v1Modulus
variable {α ι : Type}

theorem located_cost (m : Measure α) (pos : ∀ x k h fr sz p, 0 ≤ m x k h fr sz p)
    (x : Block) (A : Run α) (h : CheckpointBlockVisits.History) (p : Worlds h) (s : Site Block α)
    (old : RoK.Agrees p.val s.before) (calls : ℕ) (bounded : A.QueryBound calls)
    (found : (locate x A h).run (answer p.val) = .found s) :
    s.before.length ≤ h.length+calls ∧ atQuery m (.inl x) s.next s.before ⟨p.val,old⟩ ≤ charges m A h p := by
  induction bounded generalizing h with
  | pure => contradiction
  | @query t k n bound ih =>
    have nonneg := at_nonneg m pos t k h p
    cases t with
    | inl y =>
      by_cases eq : y=x
      · subst y
        simp only [locate,ite_true,RoK.OracleComp.run_pure',Result.found.injEq] at found
        subst s
        exact ⟨Nat.le_add_right _ _,le_add_of_nonneg_right (charges_nonneg m pos ..)⟩
      · simp only [locate,ite_eq_right eq,RoK.OracleComp.run,answer] at found
        obtain ⟨size,charge⟩ := ih _ _ (descend h (.inl y) p) old found
        exact ⟨by simpa [Nat.add_assoc,Nat.add_comm,Nat.add_left_comm] using size,charge.trans (le_add_of_nonneg_left nonneg)⟩
    | inr y =>
      simp only [locate,RoK.OracleComp.run,answer] at found
      by_cases eq : p.val.symm y = x
      · simp [eq] at found
      · simp only [eq,ite_false] at found
        obtain ⟨size,charge⟩ := ih _ _ (descend h (.inr y) p) old found
        exact ⟨by simpa [Nat.add_assoc,Nat.add_comm,Nat.add_left_comm] using size,charge.trans (le_add_of_nonneg_left nonneg)⟩

variable (h : CheckpointBlockVisits.History) (A : Run α)
variable (select : α → Option (ι × Block)) (mark : ι → Block → Equiv.Perm Block → Bool)
variable (padding tries : ℕ)

noncomputable def missingSite (p : Worlds h) : ℝ :=
  match select (A.run (answer p.val)) with
  | none => 0
  | some (label,x) => if mark label x p.val then
      match (inspect x A h).run (answer p.val) with
      | .found _ => 0
      | _ => 1
    else 0

noncomputable def missed (p : Worlds h) : ℝ :=
  match select (A.run (answer p.val)) with
  | none => 0
  | some (label,x) => if mark label x p.val then
      match (inspect x A h).run (answer p.val) with
      | .found s => if ok : RoK.Agrees p.val s.before then markedSiteLoss (mark label) padding tries ⟨p.val,ok⟩ x else 1
      | _ => 1
    else 0

open AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile CheckpointInitialWalk CheckpointInitialResample CheckpointReturnDensity CheckpointRepeatedOpening
abbrev Tape (padding tries : ℕ) := Retry.Tape (CheckpointWalkTrial.Coin padding) tries

noncomputable def retry (p : Worlds h) (i : ι) (x : Block) (bits : Tape padding tries) : Option (Equiv.Perm Block) :=
  match (inspect x A h).run (answer p.val) with
  | .found s =>
    if old : RoK.Agrees p.val s.before then
      if fresh : FreshProfile s.before x (profile p.val x) then
        replayMarked (mark i) fresh ⟨p.val,old,rfl⟩ padding tries bits
      else none
    else none
  | _ => none

noncomputable def failed (p : Worlds h) (bits : Tape padding tries) : ℝ :=
  match select (A.run (answer p.val)) with
  | some (i,x) => if mark i x p.val ∧ (retry h A mark padding tries p i x bits).isNone then 1 else 0
  | none => 0

theorem missed_exact (p : Worlds h) :
    missed h A select mark padding tries p = 𝔼 bits, failed h A select mark padding tries p bits := by
  unfold missed failed
  cases sel : select (A.run (answer p.val)) with
  | none => simp
  | some pair =>
    obtain ⟨i,x⟩ := pair
    dsimp only
    by_cases yes : mark i x p.val = true
    swap
    · simp [yes]
    simp only [yes,ite_true,true_and,retry]
    cases site : (inspect x A h).run (answer p.val) with
    | previous | absent | inverse => simp
    | found s =>
      by_cases old : RoK.Agrees p.val s.before
      swap
      · simp [old]
      simp only [dite_eq_left old,markedSiteLoss]
      by_cases fresh : FreshProfile s.before x (profile p.val x)
      · simp only [dite_eq_left fresh]
        simpa only [yes,true_and] using marked_loss (mark i) fresh ⟨p.val,old,rfl⟩ padding tries
      · simp [fresh]

theorem returned (p : Worlds h) (i : ι) (x : Block) (bits : Tape padding tries) (q : Equiv.Perm Block)
    (hit : retry h A mark padding tries p i x bits = some q) :
    mark i x p.val = true ∧ mark i x q = true ∧ rates q x ≠ rates p.val x ∧ RoK.Agrees q h ∧
    ∃ s : Site Block α, (inspect x A h).run (answer p.val) = .found s ∧ RoK.Agrees q s.before ∧
      A.run (answer q) = (s.next (q x)).run (answer q) := by
  unfold retry at hit
  split at hit <;> try contradiction
  next s site =>
    split at hit <;> try contradiction
    next old =>
      split at hit <;> try contradiction
      next fresh =>
        unfold replayMarked at hit
        dsimp only at hit
        split at hit <;> try contradiction
        next yes =>
          obtain ⟨b,kept,rfl⟩ := Option.map_eq_some_iff.mp hit
          obtain ⟨chosen,ne⟩ := Option.filter_eq_some_iff.mp kept
          have tested := search_read _ tries bits b chosen
          obtain ⟨ag,_,rate⟩ := realized fresh ⟨p.val,old,rfl⟩ (sample padding b)
          have free : x ∉ h.map Prod.fst := by intro past; simp [inspect,past] at site
          have found : (locate x A h).run (answer p.val) = .found s := by simpa [inspect,free] using site
          have run := (located x A h p.val p.property free s found).2.2 _ ag
          exact ⟨yes,tested,fun same => (of_decide_eq_true ne) (rate.symm.trans same),run.2,s,site,ag,run.1⟩

theorem chosen (start : Worlds h) (labels : Finset ι)
    (catalogue : ∀ p : Worlds h, ∀ label x, select (A.run (answer p.val)) = some (label,x) →
      mark label x p.val = true → label ∈ labels)
    (calls : ℕ) (budget : A.QueryBound calls) (room : h.length+calls < Params.v1Modulus^5) :
    (𝔼 p, 𝔼 bits, failed h A select mark padding tries p bits) ≤ (𝔼 p, missingSite h A select mark p) +
      labels.card * (calls * (CheckpointAdaptiveReturn.retryBound padding tries + capLoss (h.length+calls))) := by
  simp_rw [← missed_exact]
  let m := fun i => siteMeasure (α := α) (markedSiteLoss (mark i) padding tries)
  have pos i : ∀ x k h fr sz p, 0 ≤ m i x k h fr sz p := fun x _ _ _ _ p => (marked_bounds _ _ _ p x).1
  have per (p : Worlds h) : missed h A select mark padding tries p ≤ missingSite h A select mark p +
      ∑ i ∈ labels, charges (m i) A h p := by
    have sumPos := sum_nonneg (s := labels) (fun i _ => charges_nonneg (m i) (pos i) A h p)
    unfold missed missingSite
    cases sel : select (A.run (answer p.val)) with
    | none => simpa using sumPos
    | some pair =>
      obtain ⟨i,x⟩ := pair
      dsimp only
      by_cases yes : mark i x p.val = true
      swap
      · simpa only [ite_eq_right yes,zero_add] using sumPos
      simp only [ite_eq_left yes]
      cases site : (inspect x A h).run (answer p.val) with
      | previous | absent | inverse => linarith
      | found s =>
        have fresh : x ∉ h.map Prod.fst := by
          intro old
          simp [inspect,old] at site
        have found : (locate x A h).run (answer p.val) = .found s := by simpa [inspect,fresh] using site
        obtain ⟨old,free,_⟩ := located x A h p.val p.property fresh s found
        obtain ⟨size,bill⟩ := located_cost (m i) (pos i) x A h p s old calls budget found
        have fits := size.trans_lt room
        simp only [dite_eq_left old,zero_add]
        exact (show _ ≤ charges (m i) A h p by simpa only [atQuery,dite_eq_left free,dite_eq_left fits,m,siteMeasure] using bill).trans
          (single_le_sum (fun j _ => charges_nonneg (m j) (pos j) A h p) (catalogue p i x sel yes))
  apply (expect_le_expect (s := univ) (fun p _ => per p)).trans
  rw [expect_add_distrib,expect_sum_comm]
  apply add_le_add_right
  simpa only [sum_const,nsmul_eq_mul] using sum_le_sum (s := labels)
    (fun i _ => preset_visits (mark i) padding tries A h start calls budget room)

open CheckpointChainOrigin
theorem new_fresh (h : CheckpointBlockVisits.History) (tr : Trace) (x b : Block)
    (seen : (x,b) ∈ newForward h tr) : x ∉ h.map Prod.fst := by
  induction tr generalizing h with
  | nil => contradiction
  | cons e tr ih =>
    obtain ⟨t,u⟩ := e
    have rest (hx : (x,b) ∈ newForward (reveal t u :: h) tr) := fun old =>
      ih _ hx (List.mem_cons_of_mem _ old)
    cases t with
    | inr y => exact rest seen
    | inl y =>
      simp only [newForward] at seen
      split at seen
      · exact rest seen
      next fresh =>
        rcases List.mem_cons.mp seen with eq | later
        · cases eq; exact fresh
        · exact rest later

theorem found_of_new (h : CheckpointBlockVisits.History) (A : Run α) (p : Equiv.Perm Block) (x b : Block)
    (seen : (x,b) ∈ newForward h (A.trace (answer p))) :
    ∃ s, (inspect x A h).run (answer p) = .found s := by
  rw [inspect,ite_eq_right (new_fresh h _ x b seen)]
  induction A generalizing h with
  | pure => contradiction
  | query t next ih =>
    cases t with
    | inl y =>
      by_cases eq : y=x
      · subst y; simp [locate]
      · simp only [locate,ite_eq_right eq,RoK.OracleComp.run,answer]
        apply ih
        simp only [RoK.OracleComp.trace,newForward,answer,reveal] at seen
        split at seen
        · exact seen
        · exact (List.mem_cons.mp seen).resolve_left (fun e => eq (congrArg Prod.fst e).symm)
    | inr y =>
      have rest : (x,b) ∈ newForward ((p.symm y,y)::h) ((next (p.symm y)).trace (answer p)) := seen
      have free := new_fresh _ _ _ _ rest
      have different : p.symm y ≠ x := fun eq => free (List.mem_cons.mpr (.inl eq.symm))
      simpa only [locate,RoK.OracleComp.run,answer,different,ite_false] using ih (p.symm y) _ rest

open CheckpointSetupProjection LaneCost AdaptiveFoldGame Kind14History HistoryFoldCollision Protocols.IVC RoK

def RecordedSite (h : CheckpointBlockVisits.History) (z : Seed) (A : Run α) (p : Equiv.Perm Block) (x : Block) : Prop :=
  let table := known h (A.trace (answer p))
  ∃ a : Application, let k : KeyInput := ⟨z,a⟩
    (∀ e ∈ (Kind14RetryProgram.keyWords k).trace p, e ∈ table) ∧
    ∃ (f : FoldClaim k.lane.types) (rest : Transcript),
      (∀ e ∈ foldTrace k f rest p, e ∈ table) ∧ (x,p x) ∈ foldTrace k f rest p

private theorem missing_le (z : Seed) (p : Worlds h)
    (covered : ∀ i x, select (A.run (answer p.val)) = some (i,x) → mark i x p.val = true → RecordedSite h z A p.val x) :
    missingSite h A select mark p ≤ if OrderFailure h z A p.val then (1:ℝ) else 0 := by
  unfold missingSite
  cases sel : select (A.run (answer p.val)) with
  | none => dsimp only; split <;> norm_num
  | some pair =>
    obtain ⟨i,x⟩ := pair
    dsimp only
    by_cases marked : mark i x p.val = true
    swap
    · rw [ite_eq_right marked]; split <;> norm_num
    rw [ite_eq_left marked]
    by_cases bad : OrderFailure h z A p.val
    · rw [ite_eq_left bad]; split <;> norm_num
    obtain ⟨a,setup,f,rest,logged,atX⟩ := covered i x sel marked
    have order : (foldTrace ⟨z,a⟩ f rest p.val).Sublist (newForward h (A.trace (answer p.val))) :=
      Classical.byContradiction (fun no => bad ⟨a,setup,f,rest,logged,no⟩)
    obtain ⟨s,found⟩ := found_of_new h A p.val x (p.val x) (order.subset atX)
    rw [found,ite_eq_right bad]

theorem mass_indicator (h : CheckpointBlockVisits.History) (E : Equiv.Perm Block → Prop) :
    (𝔼 p : Worlds h, if E p.val then (1:ℝ) else 0) =
      (#{p : Equiv.Perm Block | Agrees p h ∧ E p} : ℝ) / #{p : Equiv.Perm Block | Agrees p h} := by
  have eq := Fintype.card_congr (Equiv.subtypeSubtypeEquivSubtypeInter (fun p : Equiv.Perm Block => Agrees p h) E)
  change Fintype.card {p : Worlds h // E p.val} = _ at eq
  rw [Fintype.expect_eq_sum_div_card,sum_boole,← Fintype.card_subtype,eq,Fintype.card_subtype]
  congr 1
  exact_mod_cast Fintype.card_subtype _

theorem seeded (start : Worlds h) (program : Seed → Run α) (labels : Finset ι) (choose : Seed → α → Option (ι × Block))
    (test : Seed → ι → Block → Equiv.Perm Block → Bool) (calls : ℕ) (budget : ∀ z, (program z).QueryBound calls)
    (room : h.length+calls < Params.v1Modulus^5)
    (qualifies : ∀ z (p : Worlds h) i x, choose z ((program z).run (answer p.val)) = some (i,x) →
      test z i x p.val = true → i ∈ labels ∧ RecordedSite h z (program z) p.val x) :
    let P := (dom h).card
    let M := Fintype.card Block
    (𝔼 z : Seed, 𝔼 p : Worlds h, 𝔼 bits, failed h (program z) (choose z) (test z) padding tries p bits) ≤
      (((P : ℚ)/2^256 + (permEscapeSum (fun k => (2*k+1+Params.v1Modulus^2)*Params.v1Modulus^12) M P calls +
        permEscapeSum (fun _ => P*Params.v1Modulus^12) M P calls) : ℚ) : ℝ) +
      labels.card * (calls * (CheckpointAdaptiveReturn.retryBound padding tries + capLoss (h.length+calls))) := by
  intro P M
  dsimp only [P,M]
  let per z := chosen h (program z) (choose z) (test z) padding tries start labels
    (fun p i x sel yes => (qualifies z p i x sel yes).1) calls (budget z) room
  refine (expect_le_expect (s := univ) (fun z _ => per z)).trans ?_
  rw [expect_add_distrib,Fintype.expect_const]
  apply add_le_add_left
  have miss z := expect_le_expect (s := univ) (fun (p : Worlds h) _ => missing_le h (program z) (choose z)
    (test z) z p (fun i x sel yes => (qualifies z p i x sel yes).2))
  refine (expect_le_expect (s := univ) (fun z _ => miss z)).trans ?_
  simp_rw [mass_indicator]
  have bound := (Rat.cast_le (K := ℝ)).mpr (fold_order h start.val start.property program calls budget)
  rw [Fintype.expect_eq_sum_div_card] at bound ⊢
  push_cast at bound ⊢
  exact bound

end ProtogaLattice.Exec.IVC.CheckpointPresetRetry
