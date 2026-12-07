import ProtogaLattice.Proofs.History.Checkpoint.Replay.Zero.Round

/-! # Distribution of returns selected by the initial six-reply retry -/

namespace ProtogaLattice.Exec.IVC.CheckpointZeroDistribution
open AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile Finset Fintype CheckpointPermutation CheckpointInitialWalk
  CheckpointInitialResample CheckpointZeroRetry
open scoped BigOperators Classical
private theorem first_mass {α : Type} [Fintype α] [Nonempty α] (test : α → Bool) (stat : α → ℝ)
    (lo : ∀ x, 0 ≤ stat x) (n : ℕ) :
    (𝔼 x, if test x then (𝔼 t : Retry.Tape α n, ((Retry.search test n t).1.map stat).getD 0) else 0) ≤
      𝔼 x, stat x := by
  let work := 𝔼 t : Retry.Tape α n, ((Retry.search test n t).2 : ℝ)
  let score := 𝔼 x, if test x then stat x else 0
  have pos : 0 ≤ score := expect_nonneg fun x _ => by split <;> first | exact lo _ | exact le_rfl
  have wt := (CheckpointEntryRetry.retry_test test (fun _ => ()) n 1 (fun _ => by simp)).2
  have step (x : α) : (if test x then (𝔼 t : Retry.Tape α n, ((Retry.search test n t).1.map stat).getD 0) else 0) =
      (if test x then work else 0)*score := by
    cases h : test x <;> simp only [Bool.false_eq_true,ite_false,zero_mul,ite_true,search_stopped,score,work,mul_comm]
  simp_rw [step]
  rw [←expect_mul]
  apply (mul_le_mul_of_nonneg_right wt pos).trans
  rw [one_mul]
  apply expect_le_expect
  intro x _
  cases test x <;> simp [lo]

variable {h : History} {x : Block} {cs : Profile}
noncomputable def score (ok : FreshProfile h x cs) (mark : Equiv.Perm Block → Bool)
    (stat : Equiv.Perm Block → ℝ) (pad n : ℕ) (p : Completion h x cs) : ℝ :=
  let world := fun c => (withRates ok p (sample pad c)).val
  if mark p.val then (𝔼 t : Retry.Tape (CheckpointWalkTrial.Coin pad) n,
    ((Retry.search (fun c => mark (world c)) n t).1.map (fun c => stat (world c))).getD 0) else 0

private theorem option_interval {α : Type} (o : Option α) (f : α → ℝ) (lo : ∀ x, 0 ≤ f x) (hi : ∀ x, f x ≤ 1) :
    0 ≤ (o.map f).getD 0 ∧ (o.map f).getD 0 ≤ 1 := by
  cases o with
  | none => norm_num
  | some x => exact ⟨lo x,hi x⟩

theorem score_interval (ok : FreshProfile h x cs) (mark : Equiv.Perm Block → Bool)
    (stat : Equiv.Perm Block → ℝ) (lo : ∀ x, 0 ≤ stat x) (hi : ∀ x, stat x ≤ 1)
    (pad n : ℕ) (p : Completion h x cs) : 0 ≤ score ok mark stat pad n p ∧ score ok mark stat pad n p ≤ 1 := by
  dsimp only [score]
  split
  · exact ⟨expect_nonneg fun t _ => (option_interval _ _ (fun _ => lo _) (fun _ => hi _)).1,
      Finset.expect_le Finset.univ_nonempty fun t _ => (option_interval _ _ (fun _ => lo _) (fun _ => hi _)).2⟩
  · norm_num

theorem profile_transfer (ok : FreshProfile h x cs) (base : Completion h x cs) (mark : Equiv.Perm Block → Bool)
    (stat : Equiv.Perm Block → ℝ) (lo : ∀ x, 0 ≤ stat x) (hi : ∀ x, stat x ≤ 1) (pad n : ℕ) :
    (𝔼 p, score ok mark stat pad n p) ≤ (𝔼 p : Completion h x cs, stat p.val) + 2*(1/2^pad) := by
  let e := separate ok
  let : Nonempty (Reference h x cs) := ⟨(e base).1⟩
  rw [independent ok,independent ok]
  rw [← Fintype.expect_const (ι := Reference h x cs) (2*(1/(2:ℝ)^pad)),← expect_add_distrib]
  apply expect_le_expect
  intro ref _
  let loss := fun r : Rates => score ok mark stat pad n (e.symm (ref,r))
  let value := fun r : Rates => stat (e.symm (ref,r)).val
  have lossBias := (abs_le.mp (sample_bias pad loss
    (fun r => (score_interval ok mark stat lo hi pad n _).1) (fun r => (score_interval ok mark stat lo hi pad n _).2))).1
  have valueBias := (abs_le.mp (sample_bias pad value (fun _ => lo _) (fun _ => hi _))).2
  have fair := first_mass (fun c => mark (e.symm (ref,sample pad c)).val) (fun c => value (sample pad c)) (fun c => lo _) n
  have measured (c) : loss (sample pad c) = if mark (e.symm (ref,sample pad c)).val then
      (𝔼 t : Retry.Tape (CheckpointWalkTrial.Coin pad) n,
        ((Retry.search (fun d => mark (e.symm (ref,sample pad d)).val) n t).1.map (fun d => value (sample pad d))).getD 0) else 0 := by
    simp only [loss,score,e,value,withRates,Equiv.apply_symm_apply]
  change (𝔼 r, loss r) ≤ (𝔼 r, value r) + _
  simp_rw [←measured] at fair
  linarith
open CheckpointShiftedRate CheckpointInitialAverage CheckpointBlockChosen CheckpointBlockVisits
  CheckpointBlockVisit CheckpointBlockWork CheckpointVerifierBudget CheckpointBlockExposure CheckpointEmbeddedSite
  Protocols.IVC LaneCost AdaptiveFoldGame CheckpointSavedPair OracleComp OracleSpec
variable (k : KeyInput) (A : OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))
local notation "seed" => List.ofFn k.seed

noncomputable def stopped (stat : Equiv.Perm Block → ℝ) (pad n : ℕ) : SiteScore := fun {h} p x =>
  if ok : FreshProfile h x (profile p.val x) then score ok (mark k A x) stat pad n ⟨p.val,p.property,rfl⟩ else 0

private theorem stopped_interval {h : CheckpointInitialWalk.History} (stat : Equiv.Perm Block → ℝ) (lo : ∀ p, 0 ≤ stat p) (hi : ∀ p, stat p ≤ 1)
    (pad n : ℕ) (p : Worlds h) (x : Block) : 0 ≤ stopped k A stat pad n p x ∧ stopped k A stat pad n p x ≤ 1 := by
  unfold stopped
  split
  · exact score_interval _ _ stat lo hi _ _ _
  · norm_num

theorem stopped_transfer {h : CheckpointInitialWalk.History} {x : Block} (stat : Equiv.Perm Block → ℝ) (lo : ∀ p, 0 ≤ stat p) (hi : ∀ p, stat p ≤ 1)
    (pad n : ℕ) (p₀ : Worlds h) (fresh : x ∉ h.map Prod.fst) (N : ℕ) (len : h.length ≤ N)
    (room : N+6 ≤ Params.v1Modulus^12) :
    (𝔼 p : Worlds h, (stopped k A stat pad n p x - stat p.val)) ≤ 2*(1/2^pad) := by
  let err (p : Worlds h) := stopped k A stat pad n p x - stat p.val
  have safe (cs : Profile) (ok : FreshProfile h x cs) (live : Nonempty (CheckpointInitialResample.Completion h x cs)) :
      (𝔼 p : CheckpointInitialResample.Completion h x cs, err ⟨p.val,p.property.1⟩) ≤ 2*(1/2^pad) := by
    have per (p : CheckpointInitialResample.Completion h x cs) : err ⟨p.val,p.property.1⟩ = score ok (mark k A x) stat pad n p - stat p.val := by
      obtain ⟨p,ag,rfl⟩ := p
      simp only [err,stopped,dite_eq_left ok]
    simp_rw [per]
    rw [expect_sub_distrib]
    linarith [profile_transfer ok live.some (mark k A x) stat lo hi pad n]
  have dirty (p : Worlds h) (off : ¬ FreshProfile h x (profile p.val x)) : err p ≤ 0 := by
    simp only [err,stopped,dite_eq_right off,zero_sub,neg_nonpos]
    exact lo _
  have bound := restrict_mean p₀ fresh err (2*(1/2^pad)) (by positivity) 0 le_rfl N len room safe dirty
  simpa only [zero_mul,add_zero] using bound

theorem selected_transfer (stat : Equiv.Perm Block → ℝ) (lo : ∀ p, 0 ≤ stat p) (hi : ∀ p, stat p ≤ 1)
    (pad n S : ℕ) (budget : MixedBound A S) :
    let N := S+2*rowCost k.app seed
    N < Params.v1Modulus^5 → (𝔼 p, selectedScore k A (stopped k A stat pad n) p) ≤
      capacityLoss N + N*((𝔼 p, stat p) + 2*(1/2^pad)) := by
  intro N room
  let sc := @stopped k A stat pad n
  apply selected_mean k A sc (fun _ p x => (stopped_interval k A stat lo hi pad n p x).1)
    (fun _ p x => (stopped_interval k A stat lo hi pad n p x).2) S budget _ room
  let G := forward (guarded k A)
  let excess : Measure (Option (Submission k.app seed)) := fun x _ _ _ _ p => sc p x - stat p.val
  have metered := mixed_bound k.app seed _ N (guard_budget k.app seed A S budget)
  let base : Worlds [] := ⟨Equiv.refl _,by simp [RoK.Agrees]⟩
  have bill := charges_bound excess (2*(1/2^pad)) (by positivity) N room
    (fun x _ h fresh _ live len => stopped_transfer k A stat lo hi pad n live.some fresh N len (CheckpointInitialRate.room_walk room))
    G [] base N metered (by simp)
  have per := expect_le_expect (s := univ) (fun p _ => charge_budget stat sc lo G [] p N metered)
  rw [expect_add_distrib,←mul_expect] at per
  have orig := Fintype.expect_equiv emptyCompletion.symm stat (fun p => stat p.val) (fun _ => rfl)
  rw [orig,mul_add]
  exact per.trans (by linarith only [bill])

open CheckpointZeroReplay CheckpointInitialBlock RoK.SelectedCheckpoint RoK.PermQuery
local notation "Row" => Submission k.app seed
noncomputable def returnedMass (stat : Equiv.Perm Block → ℝ) (pad n : ℕ) (p : Equiv.Perm Block) : ℝ :=
  match (raw k A).run p with
  | none => 0
  | some r => if usable k A p r then
      𝔼 b, ((retry k A p r pad n b).map stat).getD 0
    else 0

theorem returnedMass_nonneg (stat : Equiv.Perm Block → ℝ) (lo : ∀ p, 0 ≤ stat p)
    (pad n : ℕ) (p : Equiv.Perm Block) : 0 ≤ returnedMass k A stat pad n p := by
  unfold returnedMass
  split
  · rfl
  next r _ =>
    split
    · apply expect_nonneg
      intro b _
      cases retry k A p r pad n b with
      | none => rfl
      | some q => exact lo q
    · rfl

private theorem filter_le {α : Type} (o : Option α) (pick : α → Bool) (f : α → ℝ) (lo : ∀ a, 0 ≤ f a) :
    ((o.filter pick).map f).getD 0 ≤ (o.map f).getD 0 := by
  cases o with
  | none => rfl
  | some a => cases hp : pick a <;> simp [Option.filter_some,hp,lo]

private theorem returned_le (stat : Equiv.Perm Block → ℝ) (lo : ∀ p, 0 ≤ stat p) (hi : ∀ p, stat p ≤ 1)
    (pad n : ℕ) (p : Equiv.Perm Block) : returnedMass k A stat pad n p ≤ selectedScore k A (stopped k A stat pad n) p := by
  unfold returnedMass
  cases ret : (raw k A).run p with
  | none => simp only [selectedScore,ret,le_refl]
  | some r =>
    by_cases orig : usable k A p r
    swap
    · simp only [ite_eq_right orig,selectedScore,ret]
      split <;> try norm_num
      split
      · exact (stopped_interval k A stat lo hi pad n _ _).1
      · norm_num
    let x := rawInput k.app seed r.1 p
    obtain ⟨s,found,old,_,_,_,_⟩ := CheckpointAbsorbedSite.returned_history k.app seed
      (absorbedOps k.app seed) (tail k.app seed) (file_ops k.app seed) (query k.app seed) p A r
      ((raw_value k A p).symm.trans ret) orig.2.2.1
    change (inspect x (forward (guarded k A)) []).run (answer p) = .found s at found
    simp only [ite_eq_left orig,selectedScore,ret,show rawInput k.app seed r.1 p = x from rfl,found,dite_eq_left old,stopped]
    by_cases ok : FreshProfile s.before x (profile p x)
    swap
    · simp only [retry,show rawInput k.app seed r.1 p = x from rfl,found,dite_eq_left old,dite_eq_right ok,Option.map_none,Option.getD_none,Fintype.expect_const,le_refl]
    have marked := (mark_iff k A x p).2 ⟨r,orig,rfl⟩
    simp only [retry,show rawInput k.app seed r.1 p = x from rfl,found,dite_eq_left old,dite_eq_left ok,CheckpointRawReturn.replayMarked,score,marked,ite_true]
    apply expect_le_expect
    intro b _
    rw [Option.map_map]
    exact filter_le _ _ _ (fun a => lo _)

theorem returned_transfer (stat : Equiv.Perm Block → ℝ) (lo : ∀ p, 0 ≤ stat p) (hi : ∀ p, stat p ≤ 1)
    (pad n S : ℕ) (budget : MixedBound A S) :
    let N := S+2*rowCost k.app seed
    N < Params.v1Modulus^5 → (𝔼 p, returnedMass k A stat pad n p) ≤
      capacityLoss N + N*((𝔼 p, stat p) + 2*(1/2^pad)) := by
  intro N room
  exact (expect_le_expect (s := univ) (fun p _ => returned_le k A stat lo hi pad n p)).trans
    (selected_transfer k A stat lo hi pad n S budget room)

open CheckpointZeroRound in
theorem returned_crossing (pad n roundPad roundTries S : ℕ) (budget : MixedBound A S) :
    let N := S + 2*rowCost k.app seed
    let loss := 25*(N*(1/((roundTries:ℝ)+1) + roundTries*(1/2^roundPad) + CheckpointRoundUniform.rootLoss N))
    N < Params.v1Modulus^5 →
    (𝔼 p, returnedMass k A (fun q => 𝔼 bits, missed k A q roundTries roundPad bits) pad n p) ≤
      capacityLoss N + N*(loss + 2*(1/2^pad)) := by
  intro N loss room
  let stat := fun q => 𝔼 bits, missed k A q roundTries roundPad bits
  have low q : 0 ≤ stat q := expect_nonneg fun _ _ => by unfold CheckpointZeroRound.missed; split <;> norm_num
  have high q : stat q ≤ 1 := Finset.expect_le Finset.univ_nonempty fun _ _ => by unfold CheckpointZeroRound.missed; split <;> norm_num
  refine (returned_transfer k A stat low high pad n S budget room).trans ?_
  apply add_le_add_right
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  exact add_le_add_left (original_crossing_loss k A roundTries roundPad S budget room) _

open CheckpointZeroRound in
theorem saved_returned_crossing (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → CheckpointHistoryReplay.Limits) (caps tries : ℕ → ℕ)
    (history : CheckpointCheckedSeeded.Coins limits tries) (pad n roundPad roundTries S : ℕ) (budget : MixedBound B S) :
    let P := CheckpointSavedSite.producer k B limits caps tries history
    let N := (S + ∑ j ∈ Finset.range 64, tries j * caps j) + 2*rowCost k.app seed
    let loss := 25*(N*(1/((roundTries:ℝ)+1) + roundTries*(1/2^roundPad) + CheckpointRoundUniform.rootLoss N))
    N < Params.v1Modulus^5 →
    (𝔼 p, returnedMass k P (fun q => 𝔼 bits, missed k P q roundTries roundPad bits) pad n p) ≤
      capacityLoss N + N*(loss + 2*(1/2^pad)) :=
  returned_crossing k _ pad n roundPad roundTries _ (CheckpointSavedSite.calls k B limits caps tries history S budget)

open CheckpointBlockLeaf CheckpointLambdaPoly CheckpointGamma CheckpointRealRound
open CheckpointZeroRound (firstReport)
open CheckpointPhysicalReport (checkBytes)
attribute [local instance] Circuit.fact_nonSquare_v1

def terminalDiscrepancy (t : Row) (q : Equiv.Perm Block) : Prop :=
  let H := leafOracle k.app seed q
  let uv := zeroCandidate k t
  ¬CheckpointScanResidual.finalEquation k t.1 q ∨
    (∃ i : Fin 5, t.1.proof.v1 i.castSucc ≠ CheckpointEndRead.readings k.app seed H t.1 1 uv.2 i.castSucc) ∨
    t.1.proof.v0 (Fin.last 5) ≠ CheckpointEndRead.readings k.app seed H t.1 (RqC.toRq t.1.running.u) uv.1 (Fin.last 5)

noncomputable def remaining (p : Equiv.Perm Block) (r : Row) (out : Option (Equiv.Perm Block))
    (roundTries roundPad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin roundPad) roundTries) : ℝ :=
  match out with
  | none => 1
  | some q => if ∃ t, returnsAt k A (rawInput k.app seed r.1 p) q t ∧
      (evidence k r t ∨ terminalDiscrepancy k t q ∨
        ∃ bs, firstReport k A q roundTries roundPad bits = some bs ∧ checkBytes k.app seed bs = true) then 0 else 1

private theorem after_return (p q : Equiv.Perm Block) (r : Row) (roundTries roundPad : ℕ)
    (bits : Retry.Tape (CheckpointFullTrial.Coin roundPad) roundTries) :
    remaining k A p r (some q) roundTries roundPad bits ≤ unexplained k A p r (some q) +
      CheckpointZeroRound.missed k A q roundTries roundPad bits := by
  unfold remaining unexplained CheckpointZeroRound.missed
  dsimp only
  split
  · split <;> split <;> norm_num
  next no =>
    split
    next got =>
      obtain ⟨t,atX,ev | bad⟩ := got
      · exact (no ⟨t,atX,.inl ev⟩).elim
      have pending : ¬terminalDiscrepancy k t q := fun z => no ⟨t,atX,.inr (.inl z)⟩
      have unreported := fun z => no ⟨t,atX,.inr (.inr z)⟩
      rcases bad with fin | rd | rd | ⟨j,cross,_⟩
      · exact (pending (.inl fin)).elim
      · exact (pending (.inr (.inl rd))).elim
      · exact (pending (.inr (.inr rd))).elim
      · rw [ite_eq_left (And.intro (show CheckpointZeroRound.hasCrossing k A q from ⟨t,atX.1,j,cross⟩) unreported)]
        norm_num
    next => split <;> norm_num

noncomputable def twoStageLoss (p : Equiv.Perm Block) (pad n roundPad roundTries : ℕ) : ℝ :=
  match (raw k A).run p with
  | none => 0
  | some r => if usable k A p r then
      𝔼 b, 𝔼 bits, remaining k A p r (retry k A p r pad n b) roundTries roundPad bits
    else 0

private theorem twoStage_le (p : Equiv.Perm Block) (pad n roundPad roundTries : ℕ) :
    twoStageLoss k A p pad n roundPad roundTries ≤ CheckpointZeroRetry.failure k A p pad n +
      returnedMass k A (fun q => 𝔼 bits, CheckpointZeroRound.missed k A q roundTries roundPad bits) pad n p := by
  unfold twoStageLoss CheckpointZeroRetry.failure returnedMass
  cases (raw k A).run p with
  | none => norm_num
  | some r =>
    by_cases orig : usable k A p r
    swap
    · simp only [ite_eq_right orig,add_zero,le_refl]
    simp only [ite_eq_left orig]
    rw [←expect_add_distrib]
    apply expect_le_expect
    intro b _
    cases retry k A p r pad n b with
    | none => simp [remaining]
    | some q =>
      simp only [Option.map_some,Option.getD_some]
      rw [←Fintype.expect_const (ι := Retry.Tape (CheckpointFullTrial.Coin roundPad) roundTries)
        (unexplained k A p r (some q)),←expect_add_distrib]
      exact expect_le_expect (fun bits _ => after_return k A p q r roundTries roundPad bits)

theorem original_two_stage (pad n roundPad roundTries S : ℕ) (budget : MixedBound A S) :
    let N := S + 2*rowCost k.app seed
    let initial := (capacityLoss N + N*(CheckpointAdaptiveReturn.retryBound pad n + CheckpointInitialAverage.capLoss N)) +
      (capacityLoss N + N*((27/(Params.v1Modulus:ℝ)^2 + 1/2^pad) + 1/2^pad))
    let rounds := 25*(N*(1/((roundTries:ℝ)+1) + roundTries*(1/2^roundPad) + CheckpointRoundUniform.rootLoss N))
    N < Params.v1Modulus^5 → (𝔼 p, twoStageLoss k A p pad n roundPad roundTries) ≤
      initial + (capacityLoss N + N*(rounds + 2*(1/2^pad))) := by
  intro N initial rounds room
  apply le_trans (expect_le_expect (s := univ) fun p _ => twoStage_le k A p pad n roundPad roundTries)
  rw [expect_add_distrib]
  exact add_le_add (original_stopped k A pad n S budget room)
    (returned_crossing k A pad n roundPad roundTries S budget room)

theorem saved_two_stage (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → CheckpointHistoryReplay.Limits) (caps tries : ℕ → ℕ)
    (history : CheckpointCheckedSeeded.Coins limits tries) (pad n roundPad roundTries S : ℕ) (budget : MixedBound B S) :
    let P := CheckpointSavedSite.producer k B limits caps tries history
    let N := (S + ∑ j ∈ Finset.range 64, tries j * caps j) + 2*rowCost k.app seed
    let initial := (capacityLoss N + N*(CheckpointAdaptiveReturn.retryBound pad n + CheckpointInitialAverage.capLoss N)) +
      (capacityLoss N + N*((27/(Params.v1Modulus:ℝ)^2 + 1/2^pad) + 1/2^pad))
    let rounds := 25*(N*(1/((roundTries:ℝ)+1) + roundTries*(1/2^roundPad) + CheckpointRoundUniform.rootLoss N))
    N < Params.v1Modulus^5 → (𝔼 p, twoStageLoss k P p pad n roundPad roundTries) ≤
      initial + (capacityLoss N + N*(rounds + 2*(1/2^pad))) :=
  original_two_stage k _ pad n roundPad roundTries _ (CheckpointSavedSite.calls k B limits caps tries history S budget)

end ProtogaLattice.Exec.IVC.CheckpointZeroDistribution
