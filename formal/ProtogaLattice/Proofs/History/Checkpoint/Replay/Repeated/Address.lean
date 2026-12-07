import ProtogaLattice.Proofs.History.Checkpoint.Replay.FailedPrediction

/-! # First producer query at a returned predecessor address -/

namespace ProtogaLattice.Exec.IVC.CheckpointRepeatedAddress
open Protocols.IVC AdaptiveFoldGame LaneCost HistoryAdaptiveFork.ChosenFile CheckpointPermutation
  CheckpointFinalBlock CheckpointSavedPair CheckpointSavedPrediction CheckpointBlockWork
  CheckpointBlockExposure CheckpointEmbeddedSite CheckpointBlockMatch CheckpointVerifierBudget
  OracleComp OracleSpec RoK.SelectedCheckpoint
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
local notation "Row" => Submission k.app seed
local notation "Q" => Params.v1Modulus
local notation "pinned" => CheckpointDeployedWorld.world
variable (A : OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))
local notation "D" => simulateQ (lower k.app seed) A
local notation "P" => forward D

def producerRead (p : Equiv.Perm Block) : Prop :=
  ∃ r, (raw k A).run p = some r ∧ finalInput k.app seed r.1 p ∈ ((raw k A).trace p).map Prod.fst

def reconstructionOnly (p : Equiv.Perm Block) : Prop :=
  ∃ r, (raw k A).run p = some r ∧
    let x := finalInput k.app seed r.1 p
    x ∉ ((raw k A).trace p).map Prod.fst ∧ x ∈ (prefixLog k.app seed r.1 p (raw k A)).map Prod.fst

theorem escapes (p : Equiv.Perm Block) (hit : reconstructionOnly k A p) :
    ¬Clean k.app seed (guarded k A) p := by
  obtain ⟨r,returned,miss,seen⟩ := hit
  intro clean
  obtain ⟨s,_,_,fresh,logged,_,_⟩ := CheckpointBlockChronology.returned_history k.app seed p A r
    ((raw_value k A p).symm.trans returned) clean
  unfold prefixLog at seen
  rw [List.map_append,List.mem_append] at seen
  obtain ⟨e,earlier,addr⟩ := List.mem_map.mp (seen.resolve_left miss)
  exact fresh (List.mem_map.mpr ⟨e,logged e earlier,addr⟩)

inductive PriorRead where
  | producer
  | reconstruction
  | fresh
  deriving DecidableEq

private def classify (x : Block) (rawTrace inputTrace : List (Block × Block)) : PriorRead :=
  if x ∈ rawTrace.map Prod.fst then .producer else if x ∈ inputTrace.map Prod.fst then .reconstruction else .fresh

noncomputable def firstRead : RoK.OracleComp Block Block (Option PriorRead) :=
  (CheckpointBlockChosen.record (raw k A)).bind fun
    | (none,_) => .pure none
    | (some r,h) => (fun out => some (classify out.1 h out.2)) <$>
        CheckpointBlockChosen.record (CheckpointPairOracle.lower (inputProgram k.app seed r.1))

theorem record_bound {T V α : Type} {a : RoK.OracleComp T V α} {S : ℕ} (bound : a.QueryBound S) :
    (CheckpointBlockChosen.record a).QueryBound S := by
  induction bound with
  | pure => exact .pure _ _
  | query _ ih => exact .query fun b => (ih b).map

theorem firstRead_cost (S : ℕ) (budget : MixedBound A S) :
    (firstRead k A).QueryBound (S + rowCost k.app seed) := by
  apply (record_bound ((mixed_bound k.app seed A S budget).mapQuery (Sum.elim id id))).bind
    (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  rintro ⟨out,h⟩ _
  cases out with
  | none => exact .pure _ _
  | some r =>
    exact (record_bound (((input_bound k.app seed r.1).mono (CheckpointSavedLine.input_calls_le_row k r.1)).mapQuery (Sum.elim id id))).map

theorem input_log (p : Equiv.Perm Block) (r : Row) :
    (CheckpointPairOracle.lower (inputProgram k.app seed r.1)).trace p =
      (absorbProgram (tag k.app seed) (beforeF k.app seed r.1) (RqC.encodeVec r.1.proof.F)).trace p := by
  unfold CheckpointPairOracle.lower inputProgram
  rw [RoK.OracleComp.trace_mapQuery,RoK.OracleComp.trace_mapQuery,RoK.OracleComp.trace_map,List.map_map]
  exact List.map_id ..

theorem firstRead_value (p : Equiv.Perm Block) :
    ((firstRead k A).run p = some .producer ↔ producerRead k A p) ∧
    ((firstRead k A).run p = some .reconstruction ↔ reconstructionOnly k A p) := by
  simp only [firstRead,RoK.OracleComp.run_bind,CheckpointBlockChosen.record_value]
  cases returned : (raw k A).run p with
  | none => simp [producerRead,reconstructionOnly,returned,RoK.OracleComp.run]
  | some r =>
    let x := finalInput k.app seed r.1 p
    have input := (CheckpointPairOracle.lower_law p (CheckpointPairOracle.input_forward k.app seed r)).1.trans
      (input_value k.app seed p r.1)
    simp only [RoK.OracleComp.run_map,CheckpointBlockChosen.record_value,input_log,input]
    change (some (classify x _ _) = some .producer ↔ _) ∧ (some (classify x _ _) = some .reconstruction ↔ _)
    simp only [producerRead,reconstructionOnly,returned,Option.some.injEq,exists_eq_left',prefixLog,List.map_append,List.mem_append]
    unfold classify
    split <;> rename_i read
    · simp [read,x] at *
    · split <;> rename_i pre <;> simp_all [x]

theorem ideal_reconstruction (S : ℕ) (budget : MixedBound A S) :
    let N := S + 2 * rowCost k.app seed
    N ≤ Q^12 → (𝔼 p : Equiv.Perm Block, if reconstructionOnly k A p then (1:ℝ) else 0) ≤
      CheckpointBlockChosen.capacityLoss N := by
  intro N room
  let G := forward (guarded k A)
  have bound : G.QueryBound N := mixed_bound k.app seed _ N (guard_budget k.app seed A S budget)
  have cap := CheckpointBlockCoverage.capacity_loss (tag k.app seed) G N bound room
  have cast := Rat.cast_le (K := ℝ) |>.mpr cap
  push_cast at cast
  apply le_trans _ (show (𝔼 p : Equiv.Perm Block, if ¬Clean k.app seed (guarded k A) p then (1:ℝ) else 0) ≤
    CheckpointBlockChosen.capacityLoss N by
    rw [Fintype.expect_eq_sum_div_card,Finset.sum_boole,Fintype.card_perm]
    simpa only [Clean,not_not,G,CheckpointBlockChosen.capacityLoss,Nat.cast_pow,Nat.cast_add] using cast)
  apply Finset.expect_le_expect
  intro p _
  by_cases hit : reconstructionOnly k A p
  · rw [ite_eq_left hit,ite_eq_left (escapes k A p hit)]
  · rw [ite_eq_right hit]; split <;> norm_num

noncomputable def checkpoint : Program Block (Option (Row × Block × Result Block (Option Row))) :=
  (selectRow k A).bind fun
    | none => pure none
    | some (r,x) => (fun found => some (r,x,found)) <$> locate x P []

theorem checkpoint_cost (S : ℕ) (budget : MixedBound A S) :
    (checkpoint k A).QueryBound (S + rowCost k.app seed + S) := by
  apply (select_cost k A S budget).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  rintro (_ | ⟨r,x⟩) _
  · exact .pure _ _
  · exact (locate_budget x P [] S (mixed_bound k.app seed A S budget)).map

private theorem first_of_mem (p : Equiv.Perm Block) (C : OracleComp PermSpec (Option Row)) (x : Block)
    (seen : x ∈ ((CheckpointPairOracle.lower (forward C)).trace p).map Prod.fst) :
    First x (forward C) p = some true := by
  induction C using OracleComp.inductionOn with
  | pure _ => cases seen
  | query_bind t next ih =>
    change x ∈ t :: _ at seen
    change (if t=x then _ else First x (forward (next (p t))) p) = _
    by_cases hit : t=x
    · simp only [ite_eq_left hit]
    · exact (ite_eq_right hit).trans (ih (p t) ((List.mem_cons.mp seen).resolve_left (Ne.symm hit)))

theorem recovered (p : Equiv.Perm Block) (seen : producerRead k A p) :
    ∃ (r : Row) (s : Site Block (Option Row)),
      let x := finalInput k.app seed r.1 p
      (raw k A).run p = some r ∧
      (locate x P []).run (RoK.PermQuery.answer p) = .found s ∧
      (checkpoint k A).run (RoK.PermQuery.answer p) = some (r,x,.found s) ∧
      RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧
      (s.next (p x)).run (RoK.PermQuery.answer p) = some r ∧
      ∀ q : Equiv.Perm Block, RoK.Agrees q s.before →
        (raw k A).run q = (s.next (q x)).run (RoK.PermQuery.answer q) := by
  obtain ⟨r,returned,used⟩ := seen
  let x := finalInput k.app seed r.1 p
  have first := first_of_mem k p D x used
  obtain ⟨s,found⟩ := first_found x P [] p (by simp) first
  rw [inspect,ite_eq_right (by simp)] at found
  obtain ⟨old,fresh,run⟩ := located x P [] p (by simp [RoK.Agrees]) (by simp) s found
  have law (q : Equiv.Perm Block) := (CheckpointPairOracle.lower_law q (CheckpointPairOracle.of_lowered D)).1
  have ret := (law p).symm.trans returned
  refine ⟨r,s,returned,found,?_,old,fresh,(run p old).1.symm.trans ret,fun q ok => (law q).trans (run q ok).1⟩
  simp only [checkpoint,selectRow,RoK.OracleComp.run_bind,ret,RoK.OracleComp.run_map,input_value]
  exact congrArg (fun result => some (r,x,result)) found

private theorem bind_site {α β : Type} (p : Equiv.Perm Block) (x : Block) (C : OracleComp PermSpec α)
    (tail : α → Program Block β) (h : List (Block × Block)) (s : Site Block α)
    (hit : (locate x (forward C) h).run (RoK.PermQuery.answer p) = .found s) :
    (locate x ((forward C).bind tail) h).run (RoK.PermQuery.answer p) =
      .found ⟨s.before,fun b => (s.next b).bind tail⟩ := by
  induction C using OracleComp.inductionOn generalizing h with
  | pure => contradiction
  | query_bind t next ih =>
    by_cases same : t = x
    · subst t
      change (if x = x then _ else _ : Program Block _).run _ = _ at hit
      simp only [ite_true,RoK.OracleComp.run_pure',Result.found.injEq] at hit
      subst s
      change (if x=x then _ else _ : Program Block _).run _ = _
      rw [ite_eq_left rfl]
      rfl
    · change (if t = x then _ else _ : Program Block _).run _ = _ at hit
      rw [ite_eq_right same] at hit
      change (if t = x then _ else _ : Program Block _).run _ = _
      rw [ite_eq_right same]
      exact ih (p t) _ hit

theorem logged_prefix (p : Equiv.Perm Block) (r : Row) (returned : (raw k A).run p = some r)
    (s : Site Block (Option Row)) :
    let x := finalInput k.app seed r.1 p
    (locate x P []).run (RoK.PermQuery.answer p) = .found s → Clean k.app seed (guarded k A) p →
      ∀ e ∈ (absorbProgram (tag k.app seed) (beforeF k.app seed r.1) (RqC.encodeVec r.1.proof.F)).trace p,
        e ∈ s.before := by
  intro x found clean
  obtain ⟨v,site,_,_,prior,_,_⟩ := CheckpointBlockChronology.returned_history k.app seed p A r
    ((raw_value k A p).symm.trans returned) clean
  rw [inspect,ite_eq_right (by simp)] at site
  unfold CheckpointPermutation.guard at site
  rw [simulateQ_bind,CheckpointBlockWork.forward_bind] at site
  have eq := (bind_site p x D _ [] s found).symm.trans site
  exact (congrArg Site.before (Result.found.inj eq)).symm ▸ prior

theorem unique_prefix (p : Equiv.Perm Block) (x : Block) (s : Site Block (Option Row))
    (found : (locate x P []).run (RoK.PermQuery.answer p) = .found s)
    (clean : Clean k.app seed (guarded k A) p) :
    RoK.ChainsUnique {Duplex.rootOf (tag k.app seed)} s.before := by
  have old := (located x P [] p (by simp [RoK.Agrees]) (by simp) s found).1
  have traced := (located_log p D x [] s found p old).1
  simp only [List.reverse_nil,List.map_nil,List.nil_append] at traced
  let h := s.before.reverse.map forwardEntry
  have known : RoK.known [] h = s.before := (CheckpointBlockChronology.known_forward s.before []).trans (List.append_nil _)
  have safe : ¬RoK.TraceEscapes (RoK.capEsc {Duplex.rootOf (tag k.app seed)}) [] h := by
    change ¬RoK.TraceEscapes _ [] ((forward (guarded k A)).trace (RoK.PermQuery.answer p)) at clean
    unfold guarded CheckpointPermutation.guard at clean
    rw [simulateQ_bind,CheckpointBlockWork.forward_bind,RoK.OracleComp.trace_bind,traced,RoK.traceEscapes_append] at clean
    exact fun bad => clean (Or.inl ((RoK.traceEscapes_append _ _ _ _).mpr (Or.inl bad)))
  have consistent (e) (mem : e ∈ h) : e.2 = RoK.PermQuery.answer p e.1 := by
    apply RoK.OracleComp.eq_of_mem_trace (A := P)
    rw [traced]
    exact List.mem_append_left _ mem
  exact known ▸ RoK.chainsUnique_known consistent (by simp [RoK.Agrees]) RoK.chainsUnique_nil safe

theorem split_repeated (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → CheckpointHistoryReplay.Limits) (caps tries : ℕ → ℕ)
    (bits : CheckpointCheckedSeeded.Coins limits tries) :
    let failed := CheckpointFailedPrediction.producer k B limits caps tries bits
    CheckpointFailedPrediction.repeated k B limits caps tries bits ↔
      producerRead k failed pinned ∨ reconstructionOnly k failed pinned := by
  intro failed
  constructor
  · rintro ⟨r,ret,hit⟩
    by_cases seen : finalInput k.app seed r.1 pinned ∈ ((raw k failed).trace pinned).map Prod.fst
    · exact Or.inl ⟨r,ret,seen⟩
    · exact Or.inr ⟨r,ret,seen,hit⟩
  · rintro (⟨r,ret,seen⟩ | ⟨r,ret,_,hit⟩)
    · exact ⟨r,ret,by unfold prefixLog; rw [List.map_append]; exact List.mem_append_left _ seen⟩
    · exact ⟨r,ret,hit⟩

end ProtogaLattice.Exec.IVC.CheckpointRepeatedAddress
