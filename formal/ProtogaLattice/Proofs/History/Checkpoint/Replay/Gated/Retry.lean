import ProtogaLattice.Proofs.History.Checkpoint.Replay.Saved.Root
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Gated.Stacking

/-! # Finite stacking retries for a saved parent with a zero fresh commitment -/

namespace ProtogaLattice.Exec.IVC.CheckpointGatedRetry
open Math Protocols Protocols.IVC RoK LaneCost AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile
  HistoryFoldCollision CheckpointEndRead CheckpointBlockLeaf CheckpointBlockExposure CheckpointPermutation
  CheckpointZeroReplay CheckpointSavedPair CheckpointFullOutput CheckpointParentGate CheckpointLambdaPoly
  CheckpointJointSum CheckpointRoundCausal OracleComp OracleSpec
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
local notation "Row" => Submission k.app seed
variable (A : _root_.OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))
local notation "P" => checked k A
local notation "oracle(" p ")" => leafOracle k.app seed p


open CheckpointLambdaBlock CheckpointLambdaUniform CheckpointValueMix CheckpointPhysicalReport
  CheckpointVerifierBudget CheckpointBlockVisits CheckpointBlockWork CheckpointBlockVisit
  CheckpointEmbeddedSite SelectedCheckpoint PermQuery Finset Fintype CheckpointFullRetry CheckpointBlockChosen
open CheckpointNestedBlock (win)
open CheckpointZeroRound (reportBytes evidence_bytes)
local notation "Q" => Params.v1Modulus
local notation "G" => guarded k P

namespace SiteRetry

variable {α β : Type} (program : _root_.OracleComp PermSpec (Option α))
  (child : World → Option α) (address : α → World → Block) (root : World → α → Block → Bool)

noncomputable def crossing (x : Block) (h : Hist Block) (p : World) :=
  (child p).filter fun u => decide (root p u (p x) = true ∧
    ∃ s : Site Block (Option α), (inspect x (forward program) []).run (answer p) = .found s ∧ s.before = h)

noncomputable def initial (p : World) := (child p).filter fun u => root p u (p (address u p))

variable (report : ∀ {x : Block} {h : Hist Block}, x ∉ h.map Prod.fst →
  CheckpointFullOutput.Completion h → β → Option (List UInt8))

noncomputable def selected (p : World) (bits : β) := do
  let u ← initial child address root p
  let x := address u p
  match (inspect x (forward program) []).run (answer p) with
  | .found s =>
    if live : RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst then
      report live.2 ⟨p,live.1⟩ bits
    else none
  | _ => none

theorem selected_checked (check : List UInt8 → Bool)
    (valid : ∀ {x h} (fresh : x ∉ h.map Prod.fst) (p : CheckpointFullOutput.Completion h) bits bs,
      report fresh p bits = some bs → check bs = true)
    (p : World) (bits : β) (bs : List UInt8)
    (hit : selected program child address root report p bits = some bs) : check bs = true := by
  obtain ⟨u,_,out⟩ := Option.bind_eq_some_iff.mp hit
  dsimp only at out
  split at out <;> try contradiction
  split at out <;> try contradiction
  exact valid _ _ _ _ out

variable [Fintype β]

noncomputable def miss : Measure (Option α) :=
  fun x _ h fresh _ p =>
    win (CheckpointFullTrial.readAt address x (crossing program child root x h) p.val) -
      𝔼 bits, win (report fresh p bits)

theorem original_loss (N : ℕ) (rate : ℝ) (nonnegative : 0 ≤ rate)
    (bounded : (forward program).QueryBound N) (room : N < Q^5)
    (pos : ∀ x next h fr sz p, 0 ≤ miss program child address root report x next h fr sz p)
    (localBound : ∀ x next h fr sz, Nonempty (CheckpointFullOutput.Completion h) → h.length ≤ N →
      (𝔼 p, miss program child address root report x next h fr sz p) ≤ rate)
    (siteOf : ∀ p u, child p = some u →
      ∃ s : Site Block (Option α), (inspect (address u p) (forward program) []).run (answer p) = .found s ∧
        Agrees p s.before ∧ address u p ∉ s.before.map Prod.fst) :
    (𝔼 p : World, win (initial child address root p)) -
      (𝔼 p : World, 𝔼 bits, win (selected program child address root report p bits)) ≤ N*rate := by
  let m := miss program child address root report
  let spent := fun p : World => charges m (forward program) [] ⟨p,by simp [RoK.Agrees]⟩
  have total := charges_bound m rate nonnegative N room localBound (forward program) []
    (emptyCompletion.symm (Equiv.refl Block)) N bounded (by simp)
  have sum : (𝔼 p, spent p) ≤ N*rate :=
    (Fintype.expect_equiv emptyCompletion.symm spent (fun p => spent p.val) (fun _ => rfl)).le.trans total
  rw [←expect_sub_distrib]
  apply le_trans _ sum
  apply expect_le_expect
  intro p _
  cases orig : initial child address root p with
  | none =>
    simpa only [selected,orig,Bind.bind,Option.bind,win,Option.isSome_none,Bool.false_eq_true,ite_false,expect_const_zero,sub_self]
      using charges_nonneg m pos (forward program) [] (⟨p,by simp [RoK.Agrees]⟩ : CheckpointBlockVisit.Completion [])
  | some u =>
    obtain ⟨raw,good⟩ := Option.filter_eq_some_iff.mp orig
    let x := address u p
    obtain ⟨s,site,old,fresh⟩ := siteOf p u raw
    change (inspect x (forward program) []).run (answer p) = .found s at site
    have found : (locate x (forward program) []).run (answer p) = .found s := by
      simpa only [inspect,List.map_nil,List.not_mem_nil,ite_false] using site
    have len := found_length x program [] p s N bounded found
    have small : s.before.length < Q^5 := (show s.before.length ≤ N by simpa using len).trans_lt room
    change x ∉ s.before.map Prod.fst at fresh
    have bill := located_charge m pos x program [] (⟨p,by simp [RoK.Agrees]⟩ : CheckpointBlockVisit.Completion []) s old found
    have crosses : crossing program child root x s.before p = some u :=
      Option.filter_eq_some_iff.mpr ⟨raw,decide_eq_true ⟨good,s,site,rfl⟩⟩
    have rd := (CheckpointFullTrial.accepted address x _ p u).2 ⟨crosses,rfl⟩
    have picked (bits) : selected program child address root report p bits = report fresh ⟨p,old⟩ bits := by
      simp only [selected,orig,Bind.bind,Option.bind,←show x = address u p from rfl,site,dite_eq_left (And.intro old fresh)]
    simp_rw [picked]
    simpa only [spent,atQuery,dite_eq_left fresh,dite_eq_left small,m,miss,rd] using bill

end SiteRetry

noncomputable def comparison (p : World) (u : Row) := reference k.app seed oracle(p) u.1 (zeroCandidate k u)
noncomputable def root (p : World) (u : Row) (old : Block) : Bool :=
  let c := comparison k p u
  decide (c.advertised ≠ c.recovered ∧ mix k.app seed (triples old) c.advertised = mix k.app seed (triples old) c.recovered)

noncomputable def child (p : World) : Option Row :=
  ((raw k P).run p).filter fun r => decide (usable k P p r)

private theorem child_eq (p : World) (r : Row) : child k A p = some r ↔ usable k P p r := by
  simp only [child,Option.filter_eq_some_iff,decide_eq_true_eq]
  exact ⟨And.right,fun o => ⟨o.1,o⟩⟩

noncomputable abbrev address (u : Row) (p : World) := rawInput k.app seed u.1 p
variable {x : Block} {h : Hist Block} (fresh : x ∉ h.map Prod.fst)

noncomputable def crossing (x : Block) (h : Hist Block) (p : World) :=
  SiteRetry.crossing G (child k A) (root k) x h p

local notation "crossingAt" => crossing k A x h
noncomputable abbrev trial := CheckpointFullTrial.run (address k) (root k) fresh crossingAt

noncomputable def report (p : CheckpointFullOutput.Completion h) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) :=
  (trial k A fresh p n pad bits).bind fun out => (reportBytes k out.1 out.2.2).find? (checkBytes k.app seed)

theorem produces (p : CheckpointFullOutput.Completion h) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n)
    (u v : Row) (q : World) (hit : trial k A fresh p n pad bits = some (u,q,v)) :
    ∃ bs, report k A fresh p n pad bits = some bs ∧ checkBytes k.app seed bs = true := by
  obtain ⟨one,two,old,new,agree,noRoot⟩ := CheckpointFullTrial.run_result (address k) (root k) fresh crossingAt p n pad bits u v q hit
  simp only [crossing,SiteRetry.crossing,Option.filter_eq_some_iff,decide_eq_true_eq,child_eq] at one two
  obtain ⟨hu,atOld,s,site,before⟩ := one
  rw [←old] at site
  apply CheckpointStackingRetry.Sumcheck.report_of_mem _ _ _ (u,q,v) hit
  apply evidence_bytes

  rcases CheckpointGatedStacking.compatible_readings k A p.val q u v hu two.1 s site
    (before ▸ agree) (old.trans new.symm) with ev | fixed
  · exact ev
  · have eqn : comparison k p.val u = comparison k q v := by
      unfold comparison reference
      rw [(fixed true).1,(fixed true).2,(fixed false).1,(fixed false).2]
    unfold root at atOld noRoot
    rw [eqn] at atOld
    exact (Bool.false_ne_true (noRoot.symm.trans atOld)).elim

private theorem report_win (p : CheckpointFullOutput.Completion h) (n pad : ℕ) (bits) :
    win (report k A fresh p n pad bits) =
      win (trial k A fresh p n pad bits) := by
  cases out : trial k A fresh p n pad bits with
  | none => simp only [report,out,Option.bind_none]; rfl
  | some t =>
    obtain ⟨_,yes,_⟩ := produces k A fresh p n pad bits t.1 t.2.2 t.2.1 out
    rw [yes]; rfl

theorem loss_work (base : CheckpointFullOutput.Completion h) (N n pad : ℕ) (size : h.length ≤ N) (room : N < Q^16) :
    (𝔼 p : CheckpointFullOutput.Completion h, win (CheckpointFullTrial.readAt (address k) x crossingAt p.val)) -
      (𝔼 p : CheckpointFullOutput.Completion h, 𝔼 bits, win (report k A fresh p n pad bits)) ≤
        1/((n:ℝ)+1) + n*(1/2^pad) + rootLoss N ∧
    (𝔼 p : CheckpointFullOutput.Completion h, 𝔼 bits, ((CheckpointFullTrial.calls (address k) fresh crossingAt p n pad bits) : ℝ)) ≤
      1+CheckpointSampledWork.workBias n pad := by
  refine ⟨?_,CheckpointFullTrial.fixed_work (address k) fresh crossingAt base n pad⟩
  simp_rw [report_win k A fresh]
  apply CheckpointFullTrial.fixed_rate (address k) (root k) fresh crossingAt base n pad _ (by unfold rootLoss; positivity)
  intro q u _
  let c := comparison k q.val u
  by_cases same : c.advertised = c.recovered
  · change (𝔼 old : Unused h, flag (decide (c.advertised ≠ c.recovered ∧ _))) ≤ _
    simp only [same,ne_self_iff_false,false_and,decide_false,flag,Bool.false_eq_true,ite_false,Finset.expect_const_zero]
    unfold rootLoss
    positivity
  · simpa only [root,flag,←show c = comparison k q.val u from rfl,ne_eq,same,not_false_eq_true,true_and,decide_eq_true_eq] using
      unused_root k.app seed c.advertised c.recovered same h N size room

noncomputable def initial (p : World) : Option Row :=
  SiteRetry.initial (child k A) (address k) (root k) p

noncomputable def selected (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) :=
  SiteRetry.selected G (child k A) (address k) (root k) (fun fresh p => report k A fresh p n pad) p bits

noncomputable def miss (n pad : ℕ) : Measure (Option (Submission k.app seed)) :=
  SiteRetry.miss G (child k A) (address k) (root k) (fun fresh p => report k A fresh p n pad)

private theorem nonneg (n pad : ℕ) (x next h fresh fits p) :
    0 ≤ miss k A n pad x next h fresh fits p := by
  apply sub_nonneg.mpr
  apply Finset.expect_le Finset.univ_nonempty
  intro bits _
  rw [report_win k A fresh]
  exact sub_nonneg.mp ((CheckpointFullTrial.outcome (address k) (root k) fresh
    (crossing k A x h) p n pad bits).symm ▸ flag_lo _)

theorem original_loss (S n pad : ℕ) (budget : MixedBound A S) :
    let N := (S+33*rowCost k.app seed)+2*rowCost k.app seed
    N < Q^5 →
    (𝔼 p : World, win (initial k A p)) - (𝔼 p : World, 𝔼 bits, win (selected k A p n pad bits)) ≤
      N*(1/((n:ℝ)+1) + n*(1/2^pad) + rootLoss N) := by
  intro N room
  have bounded := mixed_bound k.app seed _ N (guard_budget k.app seed P _ (CheckpointParentGate.calls k A S budget))
  apply SiteRetry.original_loss G (child k A) (address k) (root k)
    (fun fresh p => report k A fresh p n pad) N _ (by unfold rootLoss; positivity)
    bounded room (nonneg k A n pad)
  · intro x _ h fresh _ live len
    simp only [SiteRetry.miss,expect_sub_distrib]
    exact (loss_work k A fresh (Classical.choice live) N n pad len
      (room.trans_le (Nat.pow_le_pow_right (by decide : 0 < Q) (by decide : 5 ≤ 16)))).1
  · intro p u raw
    have usableRow := (child_eq k A p u).1 raw
    obtain ⟨s,site,old,fresh,_,_,_⟩ := CheckpointAbsorbedSite.returned_history k.app seed
      (CheckpointLambdaBlock.absorbedOps k.app seed) (CheckpointLambdaBlock.tail k.app seed)
      (CheckpointLambdaBlock.file_ops k.app seed) (CheckpointLambdaBlock.query k.app seed) p P u
      ((CheckpointSavedPair.raw_value k P p).symm.trans usableRow.1) usableRow.2.2.1
    exact ⟨s,site,old,fresh⟩

def nonzeroRow (p : World) (u : Row) : Prop :=
  ∃ b : Bool, witnessRow k.app seed oracle(p) u.1 (if b then (zeroCandidate k u).2 else (zeroCandidate k u).1) b ≠ 0

theorem reading_case (p : World) (u : Row) (use : usable k P p u) (wrong : readingMismatch k u p) :
    nonzeroRow k p u ∨ initial k A p = some u := by
  by_cases bad : nonzeroRow k p u
  · exact .inl bad
  right
  apply Option.filter_eq_some_iff.mpr
  refine ⟨(child_eq k A p u).2 use,?_⟩
  have rows b : witnessRow k.app seed oracle(p) u.1 (if b then (zeroCandidate k u).2 else (zeroCandidate k u).1) b = 0 :=
    not_ne_iff.mp (fun ne => bad ⟨b,ne⟩)
  have projected b := CheckpointScanResidual.parent_projection k u.1 _ p ((returned k A p u).1 use.1).2 b (rows b)
  have mismatch : ∃ b, claim k.app seed u.1 b ≠ actual k.app seed oracle(p) u.1 (zeroCandidate k u) b := by
    obtain ⟨b,ne,_⟩ := CheckpointGatedStacking.selected_side k A p u use wrong
    exact ⟨b,ne⟩
  unfold root
  apply decide_eq_true
  refine ⟨reference_ne k.app seed _ _ _ mismatch,?_⟩
  rw [←file_challenge k.app seed u.1 p]
  unfold comparison reference CheckpointLambdaPoly.select
  split
  · exact projected true
  · exact projected false

theorem selected_checked (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) (bs : List UInt8)
    (hit : selected k A p n pad bits = some bs) : checkBytes k.app seed bs = true := by
  apply SiteRetry.selected_checked G (child k A) (address k) (root k)
    (fun fresh p => report k A fresh p n pad) _ _ p bits bs hit
  intro x h fresh q b bytes got
  obtain ⟨_,_,read⟩ := Option.bind_eq_some_iff.mp got
  exact List.find?_some read

noncomputable def missed (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) : ℝ :=
  if (initial k A p).isSome ∧ (selected k A p n pad bits).isNone then 1 else 0

theorem missed_eq (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) :
    missed k A p n pad bits = win (initial k A p) - win (selected k A p n pad bits) := by
  cases orig : initial k A p with
  | none =>
    unfold initial at orig
    simp [missed,selected,initial,SiteRetry.selected,orig,win]
  | some u => cases ret : selected k A p n pad bits <;> simp [missed,orig,ret,win]

theorem returned_loss (S n pad firstTries firstPad : ℕ) (budget : MixedBound A S) :
    let N := (S+33*rowCost k.app seed)+2*rowCost k.app seed
    let rate := N*(1/((n:ℝ)+1) + n*(1/2^pad) + rootLoss N)
    N < Q^5 →
    (𝔼 p, CheckpointZeroDistribution.returnedMass k P (fun q => 𝔼 bits, missed k A q n pad bits) firstPad firstTries p) ≤
      capacityLoss N + N*(rate + 2*(1/2^firstPad)) := by
  intro N rate room
  let stat := fun q => 𝔼 bits, missed k A q n pad bits
  have low q : 0 ≤ stat q := expect_nonneg fun _ _ => by unfold missed; split <;> norm_num
  have high q : stat q ≤ 1 := Finset.expect_le Finset.univ_nonempty fun _ _ => by unfold missed; split <;> norm_num
  refine (CheckpointZeroDistribution.returned_transfer k P stat low high firstPad firstTries _ (calls k A S budget) room).trans ?_
  apply add_le_add_right
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  apply add_le_add_left
  simp_rw [stat,missed_eq,Finset.expect_sub_distrib,Fintype.expect_const]
  exact original_loss k A S n pad budget room

open CheckpointZeroDistribution CheckpointZeroRetry

noncomputable def remaining (p : World) (r : Row) (out : Option World)
    (nr pr ns ps : ℕ) (rb : Retry.Tape (CheckpointFullTrial.Coin pr) nr)
    (sb : Retry.Tape (CheckpointFullTrial.Coin ps) ns) : ℝ :=
  match out with
  | none => 1
  | some q => if ∃ t, returnsAt k P (CheckpointInitialBlock.rawInput k.app seed r.1 p) q t ∧
      ((∃ bs ∈ reportBytes k r t, checkBytes k.app seed bs = true) ∨ ((fileStatement k.app seed r.1 = fileStatement k.app seed t.1 ∧ r.2 = t.2) ∧ nonzeroRow k q t) ∨
       (∃ bs, CheckpointZeroRound.firstReport k P q nr pr rb = some bs ∧ checkBytes k.app seed bs = true) ∨
        ∃ bs, selected k A q ns ps sb = some bs ∧ checkBytes k.app seed bs = true) then 0 else 1

private theorem after_return (p q : World) (r : Row) (nr pr ns ps : ℕ) (rb sb)
    (linked : ∀ t, returnsAt k P (CheckpointInitialBlock.rawInput k.app seed r.1 p) q t →
      evidence k r t ∨ (fileStatement k.app seed r.1 = fileStatement k.app seed t.1 ∧ r.2 = t.2)) :
    remaining k A p r (some q) nr pr ns ps rb sb ≤ unresolved k A p r (some q) nr pr rb + missed k A q ns ps sb := by
  unfold remaining unresolved missed
  dsimp only
  split
  · split <;> split <;> norm_num
  next no =>
    split
    next got =>
      obtain ⟨t,atX,ev | wrong | report⟩ := got
      · exact (no ⟨t,atX,.inl (evidence_bytes k r t ev)⟩).elim
      · rcases reading_case k A q t atX.1 wrong with row | init
        · rcases linked t atX with ev | same
          · exact (no ⟨t,atX,.inl (evidence_bytes k r t ev)⟩).elim
          · exact (no ⟨t,atX,.inr (.inl ⟨same,row⟩)⟩).elim
        · cases hit : selected k A q ns ps sb with
          | none => simp [init]
          | some bs => exact (no ⟨t,atX,.inr (.inr (.inr ⟨bs,hit,selected_checked k A q ns ps sb bs hit⟩))⟩).elim
      · exact (no ⟨t,atX,.inr (.inr (.inl report))⟩).elim
    next => split <;> norm_num

noncomputable def extractionLoss (p : World) (n pad nr pr ns ps : ℕ) : ℝ :=
  match (raw k A).run p with
  | none => 0
  | some r => if openingEligible k r then
      if usable k P p r then
        𝔼 b, 𝔼 rb, 𝔼 sb, remaining k A p r (retry k P p r pad n b) nr pr ns ps rb sb
      else 1
    else 0

theorem extraction_le (p : World) (n pad nr pr ns ps : ℕ) :
    extractionLoss k A p n pad nr pr ns ps ≤ originalLoss k A p pad n pr nr +
      returnedMass k P (fun q => 𝔼 sb, missed k A q ns ps sb) pad n p := by
  let stat := fun q => 𝔼 sb, missed k A q ns ps sb
  have positive := returnedMass_nonneg k P stat (fun q => expect_nonneg fun _ _ => by unfold missed; split <;> norm_num) pad n p
  unfold extractionLoss originalLoss
  cases got : (raw k A).run p with
  | none => exact le_add_of_nonneg_right positive
  | some r =>
    by_cases active : openingEligible k r
    swap
    · simpa only [ite_eq_right active] using (le_add_of_nonneg_right positive (a := (0:ℝ)))
    by_cases use : usable k P p r
    swap
    · simpa only [ite_eq_left active,ite_eq_right use] using (le_add_of_nonneg_right positive (a := (1:ℝ)))
    simp only [ite_eq_left active,ite_eq_left use,returnedMass,use.1]
    rw [←expect_add_distrib]
    apply expect_le_expect
    intro b _
    cases hit : retry k P p r pad n b with
    | none => simp [remaining,unresolved]
    | some q =>
      simp only [Option.map_some,Option.getD_some]
      rw [←Fintype.expect_const (ι := Retry.Tape (CheckpointFullTrial.Coin pr) nr) (𝔼 sb, missed k A q ns ps sb),
        ←expect_add_distrib]
      apply expect_le_expect
      intro rb _
      rw [←Fintype.expect_const (ι := Retry.Tape (CheckpointFullTrial.Coin ps) ns) (unresolved k A p r (some q) nr pr rb),
        ←expect_add_distrib]
      obtain ⟨_,u,atU,ev⟩ := CheckpointZeroRetry.returned_bound k P p q r use pad n b hit
      apply expect_le_expect
      intro sb _
      apply after_return
      intro t atT
      have eq := Option.some.inj (atU.1.1.symm.trans atT.1.1)
      subst t
      exact ev.imp_right And.left

theorem extraction_bound (pad n roundPad roundTries stackPad stackTries S : ℕ) (budget : MixedBound A S) :
    let R := rowCost k.app seed
    let N := (S + 33*R) + 2*R
    let initial := (capacityLoss N + N*(CheckpointAdaptiveReturn.retryBound pad n + CheckpointInitialAverage.capLoss N)) +
      (capacityLoss N + N*((27/(Params.v1Modulus:ℝ)^2 + 1/2^pad) + 1/2^pad))
    let rounds := 25*(N*(1/((roundTries:ℝ)+1) + roundTries*(1/2^roundPad) + CheckpointRoundUniform.rootLoss N))
    let stacking := N*(1/((stackTries:ℝ)+1) + stackTries*(1/2^stackPad) + rootLoss N)
    N < Params.v1Modulus^5 → (𝔼 p, extractionLoss k A p n pad roundTries roundPad stackTries stackPad) ≤
      ((𝔼 p, gateLoss k A p) + capacityLoss N) + (initial + (capacityLoss N + N*(rounds + 2*(1/2^pad)))) +
        (capacityLoss N + N*(stacking + 2*(1/2^pad))) := by
  intro R N initial rounds stacking room
  apply (expect_le_expect (s := univ) (fun p _ => extraction_le k A p n pad roundTries roundPad stackTries stackPad)).trans
  rw [expect_add_distrib]
  exact add_le_add (accounted_bound k A pad n roundPad roundTries S budget room)
    (returned_loss k A S stackTries stackPad n pad budget room)

theorem saved_extraction (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → CheckpointHistoryReplay.Limits) (caps tries : ℕ → ℕ)
    (history : CheckpointCheckedSeeded.Coins limits tries) (pad n roundPad roundTries stackPad stackTries S : ℕ) (budget : MixedBound B S) :
    let producer := CheckpointSavedSite.producer k B limits caps tries history
    let R := rowCost k.app seed
    let N := ((S + ∑ j ∈ Finset.range 64, tries j * caps j) + 33*R) + 2*R
    let initial := (capacityLoss N + N*(CheckpointAdaptiveReturn.retryBound pad n + CheckpointInitialAverage.capLoss N)) +
      (capacityLoss N + N*((27/(Params.v1Modulus:ℝ)^2 + 1/2^pad) + 1/2^pad))
    let rounds := 25*(N*(1/((roundTries:ℝ)+1) + roundTries*(1/2^roundPad) + CheckpointRoundUniform.rootLoss N))
    let stacking := N*(1/((stackTries:ℝ)+1) + stackTries*(1/2^stackPad) + rootLoss N)
    N < Params.v1Modulus^5 → (𝔼 p, extractionLoss k producer p n pad roundTries roundPad stackTries stackPad) ≤
      ((𝔼 p, gateLoss k producer p) + capacityLoss N) + (initial + (capacityLoss N + N*(rounds + 2*(1/2^pad)))) +
        (capacityLoss N + N*(stacking + 2*(1/2^pad))) :=
  extraction_bound k (CheckpointSavedSite.producer k B limits caps tries history) pad n roundPad roundTries stackPad stackTries _
    (CheckpointSavedSite.calls k B limits caps tries history S budget)

open CheckpointScanResidual in
private theorem verified_checks (p : Equiv.Perm Block) (r : Submission k.app seed)
    (yes : (raw k (verified k.app seed A)).run p = some r) : ParentChecks k r.1 p := by
  rw [raw_value] at yes
  have accepted := ((verified_row k.app seed p A r).1 yes).2
  let X := LaneReplyFork.withOracle (k.app.lane seed).xof (leafOracle k.app seed p)
  have dec := (HistoryJointOracle.decision_iff k.app seed r.1 r.2 X).2 accepted
  simp only [HistoryJointOracle.decision,Bool.and_eq_true] at dec
  apply (test_value k p r).1
  rw [CheckpointParentGate.test,evalWithAnswerFn_map]
  have run := HistoryChallengeSchedule.run_eq X (fileStatement k.app seed r.1) r.1.proof
  rw [LaneReplyFork.withOracle_reads] at run
  change holds k r (evalWithAnswerFn (HistoryAddressResume.answer (leafOracle k.app seed p)) (HistoryChallengeSchedule.run X _ _)) = true
  rw [run]
  exact dec.1.2

theorem verified_gate_loss (p : Equiv.Perm Block) : gateLoss k (verified k.app seed A) p = 0 := by
  apply ite_eq_right
  rintro ⟨r,hit,_,bad⟩
  exact bad (verified_checks k A p r hit)

theorem verified_extraction (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → CheckpointHistoryReplay.Limits) (caps tries : ℕ → ℕ)
    (history : CheckpointCheckedSeeded.Coins limits tries) (pad n roundPad roundTries stackPad stackTries S : ℕ) (budget : MixedBound B S) :
    let source := CheckpointSavedRoot.producer k B limits caps tries history
    let producer := CheckpointBlockExposure.verified k.app seed source
    let R := rowCost k.app seed
    let N := ((S + ∑ j ∈ Finset.range 64, tries j * caps j + 33*R) + 33*R) + 2*R
    let initial := (capacityLoss N + N*(CheckpointAdaptiveReturn.retryBound pad n + CheckpointInitialAverage.capLoss N)) +
      (capacityLoss N + N*((27/(Params.v1Modulus:ℝ)^2 + 1/2^pad) + 1/2^pad))
    let rounds := 25*(N*(1/((roundTries:ℝ)+1) + roundTries*(1/2^roundPad) + CheckpointRoundUniform.rootLoss N))
    let stacking := N*(1/((stackTries:ℝ)+1) + stackTries*(1/2^stackPad) + rootLoss N)
    N < Params.v1Modulus^5 → (𝔼 p, extractionLoss k producer p n pad roundTries roundPad stackTries stackPad) ≤
      capacityLoss N + (initial + (capacityLoss N + N*(rounds + 2*(1/2^pad)))) +
        (capacityLoss N + N*(stacking + 2*(1/2^pad))) := by
  intro source producer R N initial rounds stacking room
  have bound := extraction_bound k producer pad n roundPad roundTries stackPad stackTries _
    (verified_budget k.app seed source _ (CheckpointSavedRoot.calls k B limits caps tries history S budget)) room
  simpa only [producer,verified_gate_loss,Fintype.expect_const,zero_add] using bound

theorem rooted_extraction (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → CheckpointHistoryReplay.Limits) (caps tries : ℕ → ℕ)
    (history : CheckpointCheckedSeeded.Coins limits tries) (pad n roundPad roundTries stackPad stackTries S : ℕ) (budget : MixedBound B S) :
    let producer := CheckpointSavedRoot.producer k B limits caps tries history
    let R := rowCost k.app seed
    let N := ((S + ∑ j ∈ Finset.range 64, tries j * caps j) + 33*R) + 2*R
    let initial := (capacityLoss N + N*(CheckpointAdaptiveReturn.retryBound pad n + CheckpointInitialAverage.capLoss N)) +
      (capacityLoss N + N*((27/(Params.v1Modulus:ℝ)^2 + 1/2^pad) + 1/2^pad))
    let rounds := 25*(N*(1/((roundTries:ℝ)+1) + roundTries*(1/2^roundPad) + CheckpointRoundUniform.rootLoss N))
    let stacking := N*(1/((stackTries:ℝ)+1) + stackTries*(1/2^stackPad) + rootLoss N)
    N < Params.v1Modulus^5 → (𝔼 p, extractionLoss k producer p n pad roundTries roundPad stackTries stackPad) ≤
      ((𝔼 p, gateLoss k producer p) + capacityLoss N) + (initial + (capacityLoss N + N*(rounds + 2*(1/2^pad)))) +
        (capacityLoss N + N*(stacking + 2*(1/2^pad))) :=
  extraction_bound k (CheckpointSavedRoot.producer k B limits caps tries history) pad n roundPad roundTries stackPad stackTries _
    (CheckpointSavedRoot.calls k B limits caps tries history S budget)

theorem rooted_parent_binding (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → CheckpointHistoryReplay.Limits) (caps tries : ℕ → ℕ) (p : Equiv.Perm Block) (history : CheckpointCheckedSeeded.Coins limits tries)
    (r : HistoryAdaptiveFork.ChosenFile.Submission k.app (List.ofFn k.seed))
    (returned : (CheckpointSavedPair.raw k (CheckpointParentGate.checked k
      (CheckpointSavedRoot.producer k B limits caps tries history))).run p = some r) :
    ∃ (a : CheckpointSavedOpening.Saved k) (x : HashInput k.lane.types),
      (CheckpointParentTarget.replayFrame k p B limits caps tries history).2 = some a ∧
      CheckpointSavedSite.submission k a = r ∧ a.1.Extracted (k.app.relation (List.ofFn k.seed)) (.inl a.2) ∧
      x.running = a.1.running ∧
      let io := (k.app.relation (List.ofFn k.seed)).read a.2.2
      a.1.running = io.2.runningNext ∨ (spongePair k.lane x (io.1.next io.2)).Wins := by
  have rawReturn := ((CheckpointParentGate.returned k _ p r).mp returned).1
  obtain ⟨saved,checked⟩ := (CheckpointSavedRoot.returned k B limits caps tries p history r).mp rawReturn
  exact CheckpointParentTarget.saved_site_binding k p B limits caps tries history r saved
      (CheckpointSavedRoot.linked k _ checked)

end ProtogaLattice.Exec.IVC.CheckpointGatedRetry
