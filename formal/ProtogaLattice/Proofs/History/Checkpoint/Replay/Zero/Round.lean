import ProtogaLattice.Proofs.History.Checkpoint.Replay.Zero.RetryEvidence
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Stacking.Retry

/-! # Sumcheck replay for a saved opening with zero fresh commitment -/

namespace ProtogaLattice.Exec.IVC.CheckpointZeroRound
open Math Protocols Protocols.IVC RoK LaneCost AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile
  HistoryFoldCollision CheckpointEndRead CheckpointRealRound CheckpointTrueRound CheckpointBlockLeaf
  CheckpointRoundBlock CheckpointBlockChosen CheckpointBlockExposure CheckpointPermutation CheckpointFullOutput
  CheckpointZeroReplay CheckpointSavedPair CheckpointFullRetry CheckpointPairRound CheckpointGamma OracleComp OracleSpec
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
local notation "Row" => Submission k.app seed
variable (A : _root_.OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))
local notation "oracle(" p ")" => leafOracle k.app seed p

theorem round_agreement (j : Fin 25) (p q : Equiv.Perm Block) (r t : Row)
    (one : usable k A p r) (two : usable k A q t) (s : SelectedCheckpoint.Site Block (Option Row))
    (found : (SelectedCheckpoint.inspect (rawInput k.app seed j r.1 p)
      (forward (CheckpointEmbeddedSite.guarded k A)) []).run (PermQuery.answer p) = .found s)
    (agree : Agrees q s.before) (same : rawInput k.app seed j r.1 p = rawInput k.app seed j t.1 q) :
    evidence k r t ∨ discrepancy k.app seed oracle(p) r.1 (zeroCandidate k r) j =
      discrepancy k.app seed oracle(q) t.1 (zeroCandidate k t) j := by
  obtain ⟨ops,alpha,beta,gamma,prior,_,st | collision⟩ := returned_matching k.app seed j A p q r t s
    ((raw_value k A p).symm.trans one.1) ((raw_value k A q).symm.trans two.1)
    one.2.2.1 two.2.2.1 one.2.1 two.2.1 found agree same
  swap
  · exact .inl (.inl (CheckpointReplayMatch.checked_digest k.app seed r.1 t.1 collision))
  have run : r.1.running = t.1.running := congrArg (fun z => z.acc) st
  by_cases eq : r.2 = t.2
  swap
  · exact .inl (.inr (CheckpointAdaptiveRow.different k _ 16384 (by decide) r.2 t.2 one.2.2.2.2
      (run ▸ two.2.2.2.2) eq))
  have pub : r.1.fresh.2 = t.1.fresh.2 := congrArg (fun z => z.state) st
  have key : CheckpointRound.addr k.app seed r.1 j = CheckpointRound.addr k.app seed t.1 j := by
    rw [at_address,at_address,ops]
  have targetEq : recoveredTarget k.app seed oracle(p) r.1 (zeroCandidate k r) =
      recoveredTarget k.app seed oracle(q) t.1 (zeroCandidate k t) := by
    simp only [recoveredTarget,CheckpointTrueRound.target,lane,run,pub,zeroCandidate,eq]
    rw [alpha,beta,gamma]
  right
  apply congrArg₂ (· - ·) (common_message k.app seed _ _ _ _ j key st beta gamma prior)
  rw [targetEq]
  apply congrArg ((honest _) j)
  funext i
  exact prior ⟨i.val,by omega⟩ i.isLt

section RetryReport
open CheckpointNestedBlock (win)
open CheckpointPhysicalReport CheckpointVerifierBudget CheckpointBlockVisits CheckpointBlockWork CheckpointBlockVisit
  CheckpointEmbeddedSite SelectedCheckpoint PermQuery Finset Fintype CheckpointRoundCausal
local notation "Q" => Params.v1Modulus
local notation "G" => guarded k A
variable (j : Fin 25)

noncomputable def root (p : World) (r : Row) (y : Block) : Bool :=
  let d := discrepancy k.app seed oracle(p) r.1 (zeroCandidate k r) j
  decide (d ≠ 0 ∧ d.eval (CheckpointRoundUniform.scalar y) = 0)

noncomputable def child (p : World) : Option Row :=
  ((raw k A).run p).filter fun r => decide (usable k A p r)

private theorem child_eq (p : World) (r : Row) : child k A p = some r ↔ usable k A p r := by
  simp only [child,Option.filter_eq_some_iff,decide_eq_true_eq]
  exact ⟨And.right,fun o => ⟨o.1,o⟩⟩

noncomputable abbrev address (u : Row) (p : World) := rawInput k.app seed j u.1 p
variable {x : Block} {h : Hist Block} (fresh : x ∉ h.map Prod.fst)

noncomputable def crossing (x : Block) (h : Hist Block) (p : World) :=
  (child k A p).filter fun u => decide (root k j p u (p x) = true ∧
    ∃ s : Site Block (Option Row), (inspect x (forward G) []).run (answer p) = .found s ∧ s.before = h)

local notation "crossingAt" => crossing k A j x h
noncomputable abbrev trial := CheckpointFullTrial.run (address k j) (root k j) fresh crossingAt

def reportBytes (r t : Row) : List (List UInt8) :=
  [CheckpointReplayMatch.digestBytes k.app seed r.1 t.1,encode (.msis (fun i => r.2 i - t.2 i))]

theorem evidence_bytes (r t : Row) (ev : evidence k r t) :
    ∃ bs ∈ reportBytes k r t, checkBytes k.app seed bs = true := by
  rcases ev with dig | ker
  · exact ⟨_,List.mem_cons_self,dig⟩
  · let v := fun i => r.2 i - t.2 i
    obtain ⟨z,read,sol⟩ := ker
    change (readOctets (seedBits (RqC.encodeVec v))).bind _ = some z at read
    rw [vectorRoundtrip (q := Q) (by decide)] at read
    cases Option.some.inj read
    exact ⟨_,List.mem_cons_of_mem _ List.mem_cons_self,
      (checkBytes_encode k.app seed (.msis v)).trans ((msis_iff k.app seed v).2 ((v1Break_eq k.app seed v).symm ▸ sol))⟩

noncomputable def report (p : CheckpointFullOutput.Completion h) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) :=
  (trial k A j fresh p n pad bits).bind fun out => (reportBytes k out.1 out.2.2).find? (checkBytes k.app seed)

theorem produces (p : CheckpointFullOutput.Completion h) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n)
    (u v : Row) (q : World) (hit : trial k A j fresh p n pad bits = some (u,q,v)) :
    ∃ bs, report k A j fresh p n pad bits = some bs ∧ checkBytes k.app seed bs = true := by
  obtain ⟨one,two,old,new,agree,noRoot⟩ := CheckpointFullTrial.run_result (address k j) (root k j) fresh crossingAt p n pad bits u v q hit
  simp only [crossing,Option.filter_eq_some_iff,decide_eq_true_eq,child_eq] at one two
  obtain ⟨hu,atOld,s,site,before⟩ := one
  rw [←old] at site
  apply CheckpointStackingRetry.Sumcheck.report_of_mem _ _ _ (u,q,v) hit
  apply evidence_bytes
  rcases round_agreement k A j p.val q u v hu two.1 s site (before ▸ agree) (old.trans new.symm) with ev | eqn
  · exact ev
  · unfold root at atOld noRoot
    rw [eqn] at atOld
    exact (Bool.false_ne_true (noRoot.symm.trans atOld)).elim

theorem loss_work (base : CheckpointFullOutput.Completion h) (N n pad : ℕ) (size : h.length ≤ N) (room : N < Q^16) :
    (𝔼 p : CheckpointFullOutput.Completion h, win (CheckpointFullTrial.readAt (address k j) x crossingAt p.val)) -
      (𝔼 p : CheckpointFullOutput.Completion h, 𝔼 bits, win (report k A j fresh p n pad bits)) ≤
        1/((n:ℝ)+1) + n*(1/2^pad) + CheckpointRoundUniform.rootLoss N ∧
    (𝔼 p : CheckpointFullOutput.Completion h, 𝔼 bits, ((CheckpointFullTrial.calls (address k j) fresh crossingAt p n pad bits) : ℝ)) ≤
      1+CheckpointSampledWork.workBias n pad := by
  refine ⟨?_,CheckpointFullTrial.fixed_work (address k j) fresh crossingAt base n pad⟩
  have eqn (p : CheckpointFullOutput.Completion h) (bits) : win (report k A j fresh p n pad bits) =
      win (trial k A j fresh p n pad bits) := by
    cases out : trial k A j fresh p n pad bits with
    | none => simp only [report,out,Option.bind_none]; rfl
    | some t =>
      obtain ⟨_,yes,_⟩ := produces k A j fresh p n pad bits t.1 t.2.2 t.2.1 out
      rw [yes]; rfl
  simp_rw [eqn]
  apply CheckpointFullTrial.fixed_rate (address k j) (root k j) fresh crossingAt base n pad _ (by unfold CheckpointRoundUniform.rootLoss; positivity)
  intro q u _
  change (𝔼 y : Unused h, flag (decide ((discrepancy k.app seed oracle(q.val) u.1 (zeroCandidate k u) j) ≠ 0 ∧ _))) ≤ _
  by_cases zero : (discrepancy k.app seed oracle(q.val) u.1 (zeroCandidate k u) j) = 0
  · simp only [zero,ne_self_iff_false,false_and,decide_false,flag,Bool.false_eq_true,ite_false,expect_const_zero]
    unfold CheckpointRoundUniform.rootLoss
    positivity
  · simpa only [flag,ne_eq,zero,not_false_eq_true,true_and,decide_eq_true_eq] using
      CheckpointRoundUniform.unused_root ((discrepancy k.app seed oracle(q.val) u.1 (zeroCandidate k u) j)) zero (round_degree ..) h N size room

noncomputable def initial (p : World) : Option Row :=
  (child k A p).filter fun u => root k j p u (p (address k j u p))

noncomputable def selected (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) := do
  let u ← initial k A j p
  let x := address k j u p
  match (inspect x (forward G) []).run (answer p) with
  | .found s =>
    if live : RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst then
      report k A j live.2 ⟨p,live.1⟩ n pad bits
    else none
  | _ => none

noncomputable def miss (n pad : ℕ) : Measure (Option (Submission k.app seed)) :=
  fun x _ h fresh _ p =>
    win (CheckpointFullTrial.readAt (address k j) x (crossing k A j x h) p.val) -
      𝔼 bits, win (report k A j fresh p n pad bits)

private theorem nonneg (n pad : ℕ) (x next h fresh fits p) :
    0 ≤ miss k A j n pad x next h fresh fits p := by
  apply sub_nonneg.mpr
  apply Finset.expect_le Finset.univ_nonempty
  intro bits _
  cases got : trial k A j fresh p n pad bits with
  | none =>
    simp only [report,got,Option.bind_none,win,Option.isSome_none,Bool.false_eq_true,ite_false]; split <;> norm_num
  | some val =>
    obtain ⟨u,q,v⟩ := val
    obtain ⟨_,hit,_⟩ := produces k A j fresh p n pad bits u v q got
    obtain ⟨orig,_,addr,_⟩ := CheckpointFullTrial.run_result (address k j) (root k j) fresh (crossing k A j x h) p n pad bits u v q got
    rw [(CheckpointFullTrial.accepted (address k j) x (crossing k A j x h) p.val u).2 ⟨orig,addr⟩,hit]
    exact le_rfl

theorem original_loss (S n pad : ℕ) (budget : MixedBound A S) :
    let N := S+2*rowCost k.app seed
    N < Q^5 →
    (𝔼 p : World, win (initial k A j p)) - (𝔼 p : World, 𝔼 bits, win (selected k A j p n pad bits)) ≤
      N*(1/((n:ℝ)+1) + n*(1/2^pad) + CheckpointRoundUniform.rootLoss N) := by
  intro N room
  let m := miss k A j n pad
  let rate : ℝ := 1/((n:ℝ)+1) + n*(1/2^pad) + CheckpointRoundUniform.rootLoss N
  have bounded := mixed_bound k.app seed _ N (guard_budget k.app seed A S budget)
  let base := emptyCompletion.symm (Equiv.refl Block)
  have total := charges_bound m rate (by unfold rate CheckpointRoundUniform.rootLoss; positivity) N room
    (fun x _ h fresh _ live len => by
      simp only [m,miss]
      rw [expect_sub_distrib]
      exact (loss_work k A j fresh (Classical.choice live) N n pad len
        (room.trans_le (Nat.pow_le_pow_right (by decide : 0 < Q) (by decide : 5 ≤ 16)))).1)
    _ [] base N bounded (by simp)
  let spent := fun p : World => charges m (forward G) [] ⟨p,by simp [RoK.Agrees]⟩
  have sum : (𝔼 p, spent p) ≤ N*rate :=
    (Fintype.expect_equiv emptyCompletion.symm spent (fun p => spent p.val) (fun _ => rfl)).le.trans total
  rw [←expect_sub_distrib]
  apply le_trans _ sum
  apply expect_le_expect
  intro p _
  have pos := nonneg k A j n pad
  cases orig : initial k A j p with
  | none =>
    simpa only [selected,orig,Bind.bind,Option.bind,win,Option.isSome_none,Bool.false_eq_true,ite_false,expect_const_zero,sub_self]
      using charges_nonneg m pos (forward G) [] (⟨p,by simp [RoK.Agrees]⟩ : CheckpointBlockVisit.Completion [])
  | some u =>
    obtain ⟨raw,good⟩ := Option.filter_eq_some_iff.mp orig
    have usableRow := (child_eq k A p u).1 raw
    have got := usableRow.1
    have clean := usableRow.2.2.1
    let x := address k j u p
    obtain ⟨s,site,old,fresh,_,_,_⟩ := CheckpointAbsorbedSite.returned_history k.app seed
      (CheckpointRoundBlock.absorbedOps k.app seed j) (CheckpointRoundBlock.tail k.app seed j)
      (CheckpointRoundBlock.file_ops k.app seed j) (CheckpointRoundBlock.query k.app seed j) p A u
      ((CheckpointSavedPair.raw_value k A p).symm.trans got) clean
    change (inspect x (forward G) []).run (answer p) = .found s at site
    have found : (locate x (forward G) []).run (answer p) = .found s := by simpa only [inspect,List.map_nil,List.not_mem_nil,ite_false] using site
    have len := found_length x G [] p s N bounded found
    have small : s.before.length < Q^5 := (show s.before.length ≤ N by simpa using len).trans_lt room
    have bill := located_charge m pos x G [] (⟨p,by simp [RoK.Agrees]⟩ : CheckpointBlockVisit.Completion []) s old found
    have crosses : crossing k A j x s.before p = some u :=
      Option.filter_eq_some_iff.mpr ⟨raw,decide_eq_true ⟨good,s,site,rfl⟩⟩
    have rd := (CheckpointFullTrial.accepted (address k j) x _ p u).2 ⟨crosses,rfl⟩
    change x ∉ s.before.map Prod.fst at fresh
    have picked (bits) : selected k A j p n pad bits =
        report k A j fresh ⟨p,old⟩ n pad bits := by
      simp only [selected,orig,Bind.bind,Option.bind,←show x = address k j u p from rfl,site,dite_eq_left (And.intro old fresh)]
    simp_rw [picked]
    simpa only [atQuery,dite_eq_left fresh,dite_eq_left small,m,miss,rd] using bill

noncomputable def crossingIndex (p : World) : Option (Fin 25) := do
  let r ← child k A p
  (List.finRange 25).find? fun j => root k j p r (p (address k j r p))

noncomputable def firstReport (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) :=
  (crossingIndex k A p).bind fun j => selected k A j p n pad bits

theorem crossingIndex_iff (p : World) :
    (crossingIndex k A p).isSome ↔ ∃ r, usable k A p r ∧ ∃ j, Crosses k.app seed oracle(p) r.1 (zeroCandidate k r) j := by
  have per (r : Row) (j : Fin 25) : root k j p r (p (address k j r p)) = true ↔
      Crosses k.app seed oracle(p) r.1 (zeroCandidate k r) j := by
    unfold root Crosses
    rw [decide_eq_true_eq,file_challenge k.app seed j r.1 p]
    rfl
  simp_rw [←child_eq k A p]
  cases got : child k A p with
  | none => simp [crossingIndex,got]
  | some r =>
    simp only [crossingIndex,got,Bind.bind,Option.bind,Option.some.injEq,exists_eq_left']
    cases chosen : (List.finRange 25).find? (fun j => root k j p r (p (address k j r p))) with
    | some j => exact ⟨fun _ => ⟨j,(per r j).mp (List.find?_some (p := fun j => root k j p r (p (address k j r p))) chosen)⟩,fun _ => rfl⟩
    | none =>
      constructor
      · intro no; cases no
      · rintro ⟨j,yes⟩
        exact ((List.find?_eq_none.mp chosen j (List.mem_finRange j)) ((per r j).mpr yes)).elim

theorem first_checked (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) (bs : List UInt8)
    (hit : firstReport k A p n pad bits = some bs) : checkBytes k.app seed bs = true := by
  obtain ⟨j,_,used⟩ := Option.bind_eq_some_iff.mp hit
  unfold selected at used
  obtain ⟨u,_,out⟩ := Option.bind_eq_some_iff.mp used
  dsimp only at out
  split at out
  next s _ =>
    split at out
    next live =>
      unfold report at out
      obtain ⟨v,_,read⟩ := Option.bind_eq_some_iff.mp out
      exact List.find?_some (p := checkBytes k.app seed) read
    next => contradiction
  next => contradiction

theorem all_round_loss (S n pad : ℕ) (budget : MixedBound A S) :
    let N := S+2*rowCost k.app seed
    N < Q^5 →
    (𝔼 p : World, win (crossingIndex k A p)) -
      (𝔼 p : World, 𝔼 bits, win (firstReport k A p n pad bits)) ≤
      25*(N*(1/((n:ℝ)+1) + n*(1/2^pad) + CheckpointRoundUniform.rootLoss N)) := by
  intro N room
  let cost (j : Fin 25) (p : World) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) :=
    win (initial k A j p) - win (selected k A j p n pad bits)
  have pos (j p bits) : 0 ≤ cost j p bits := by
    unfold cost
    cases first : initial k A j p with
    | none => simp only [selected,first,Bind.bind,Option.bind,win,Option.isSome_none,Bool.false_eq_true,ite_false,sub_self,le_refl]
    | some u => simp only [win,Option.isSome_some,ite_true]; split <;> norm_num
  have per (p : World) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) :
      win (crossingIndex k A p) - win (firstReport k A p n pad bits) ≤ ∑ j, cost j p bits := by
    cases atIndex : crossingIndex k A p with
    | none => simpa only [firstReport,atIndex,Option.bind_none,win,Option.isSome_none,Bool.false_eq_true,ite_false,sub_self] using sum_nonneg (fun j _ => pos j p bits)
    | some j =>
      have first : ∃ u, initial k A j p = some u := by
        cases got : child k A p with
        | none => simp [crossingIndex,got] at atIndex
        | some u =>
          simp only [crossingIndex,got,Bind.bind,Option.bind] at atIndex
          exact ⟨u,Option.filter_eq_some_iff.mpr ⟨got,List.find?_some (p := fun j => root k j p u (p (address k j u p))) atIndex⟩⟩
      obtain ⟨u,ok⟩ := first
      apply le_trans _ (single_le_sum (f := fun j => cost j p bits) (fun l _ => pos l p bits) (mem_univ j))
      simp only [firstReport,atIndex,Option.bind_some,cost,ok,win,Option.isSome_some,ite_true,le_refl]
  have total := expect_le_expect (s := univ) (fun p _ => expect_le_expect (s := univ) (fun bits _ => per p bits))
  simp_rw [expect_sub_distrib,Fintype.expect_const,expect_sum_comm] at total
  apply total.trans
  have each (j : Fin 25) : (𝔼 p : World, 𝔼 bits, cost j p bits) ≤
      N*(1/((n:ℝ)+1)+n*(1/2^pad)+CheckpointRoundUniform.rootLoss N) := by
    simp only [cost,expect_sub_distrib,Fintype.expect_const]
    exact original_loss k A j S n pad budget room
  simpa only [Finset.sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,Nat.cast_ofNat] using sum_le_sum (s := (univ : Finset (Fin 25))) (fun j _ => each j)

def hasCrossing (p : World) : Prop :=
  ∃ r, usable k A p r ∧ ∃ j, Crosses k.app seed oracle(p) r.1 (zeroCandidate k r) j

noncomputable def missed (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) : ℝ :=
  if hasCrossing k A p ∧ ¬∃ bs, firstReport k A p n pad bits = some bs ∧ checkBytes k.app seed bs = true then 1 else 0

theorem missed_eq (p : World) (n pad : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin pad) n) :
    missed k A p n pad bits = win (crossingIndex k A p) - win (firstReport k A p n pad bits) := by
  have iff : (crossingIndex k A p).isSome ↔ hasCrossing k A p := crossingIndex_iff k A p
  cases choice : crossingIndex k A p with
  | none =>
    have no : ¬hasCrossing k A p := fun hit => by simpa only [choice,Option.isSome_none,Bool.false_eq_true] using iff.mpr hit
    simp [missed,no,firstReport,choice,win]
  | some j =>
    have yes : hasCrossing k A p := iff.mp (by rw [choice]; rfl)
    cases result : firstReport k A p n pad bits with
    | none => simp [missed,yes,result,win]
    | some bs =>
      have checked : ∃ v, firstReport k A p n pad bits = some v ∧ checkBytes k.app seed v = true :=
        ⟨bs,result,first_checked k A p n pad bits bs result⟩
      simp only [missed,checked,not_true_eq_false,and_false,ite_false,win,Option.isSome_some,ite_true,sub_self]

theorem original_crossing_loss (n pad S : ℕ) (budget : MixedBound A S) :
    let N := S + 2*rowCost k.app seed
    N < Q^5 → (𝔼 p, 𝔼 bits, missed k A p n pad bits) ≤
      25*(N*(1/((n:ℝ)+1) + n*(1/2^pad) + CheckpointRoundUniform.rootLoss N)) := by
  intro N room
  simp_rw [missed_eq,Finset.expect_sub_distrib,Fintype.expect_const]
  exact all_round_loss k A S n pad budget room

theorem saved_crossing_loss (B : _root_.OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → CheckpointHistoryReplay.Limits) (caps tries : ℕ → ℕ)
    (history : CheckpointCheckedSeeded.Coins limits tries) (n pad S : ℕ) (budget : MixedBound B S) :
    let P := CheckpointSavedSite.producer k B limits caps tries history
    let N := (S + ∑ j ∈ Finset.range 64, tries j * caps j) + 2*rowCost k.app seed
    N < Q^5 → (𝔼 p, 𝔼 bits, missed k P p n pad bits) ≤
      25*(N*(1/((n:ℝ)+1) + n*(1/2^pad) + CheckpointRoundUniform.rootLoss N)) :=
  original_crossing_loss k _ n pad _ (CheckpointSavedSite.calls k B limits caps tries history S budget)

end RetryReport

end ProtogaLattice.Exec.IVC.CheckpointZeroRound
