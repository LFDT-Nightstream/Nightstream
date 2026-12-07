import ProtogaLattice.Proofs.History.Checkpoint.Replay.Digest.Projection
import ProtogaLattice.Proofs.History.Checkpoint.Replay.FinalEvidence

/-! # Selected packet retries and comparable final returns -/

namespace ProtogaLattice.Exec.IVC.CheckpointScanComparison
open CheckpointDeciderLine LaneCost Protocols.IVC CheckpointFullOutput CheckpointOriginalFoldTrace CheckpointOriginalInitial
  CheckpointPermutation CheckpointRoundOrder CheckpointOriginalOwner CheckpointOriginalChallenge CheckpointFinalBlock
  CheckpointTerminalStatement CheckpointFinalEvidence CheckpointStatementVisit CheckpointSelectionLaw
  AdaptiveFoldGame.Kind14History AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile RoK RoK.PermQuery Finset
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Params.v1Modulus readFold CheckpointOriginalVerifier.inspect checkDigest

open CheckpointSetupProjection in
private theorem site_mem (j : Stage) (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    let x := j.site k f p
    (x,p x) ∈ foldTrace k f (CheckpointComputeTrace.finalSuffix k f) p :=
  (stage_prefix j k f p).subset (List.mem_append_right _ (.head []))

section
open CheckpointFirstSumcheck CheckpointSetupFold

private theorem first_read {α : Type} {A : SelectedCheckpoint.Program Block α} (h : CheckpointPairOracle.Forward A)
    (p : Equiv.Perm Block) (x : Block) (read : (.inl x,p x) ∈ A.trace (answer p)) :
    SelectedCheckpoint.First x A p = some true := by
  induction h with
  | pure => simp [RoK.OracleComp.trace] at read
  | ask y next _ ih =>
    by_cases eq : y = x
    · simp [SelectedCheckpoint.First,eq]
    · simpa only [SelectedCheckpoint.First,ite_eq_right eq] using ih (p y)
        (by simpa [RoK.OracleComp.trace,PermQuery.answer,Ne.symm eq] using read)

noncomputable def packetSite (s : CheckpointStatementVisit.Stage) (k : KeyInput) (allowance : ℕ)
    (bs : List Bool) (p : Equiv.Perm Block) : Option Block := do
  let f ← (openedPacket k bs allowance).run p
  if f.folds < 64 then return s.site k f p else none

attribute [local irreducible] limited compute openedPacket CheckpointPending.readPacket CheckpointStatementVisit.Stage.site in
theorem packet_site_iff (s : CheckpointStatementVisit.Stage) (k : KeyInput) (allowance : ℕ)
    (bs : List Bool) (p : Equiv.Perm Block) (x : Block) :
    packetSite s k allowance bs p = some x ↔ ∃ f u, CheckpointPending.readPacket k bs = some f ∧
      (limited k f allowance).run p = some u ∧ (k.app.relation (List.ofFn k.seed)).running (f.folds+1) u f.witness ∧
      f.folds < 64 ∧ s.site k f p = x := by
  simp only [packetSite,Option.bind_eq_bind,Option.bind_eq_some_iff,openedPacket_iff]
  constructor
  · rintro ⟨f,⟨rd,cap,u,out,ok⟩,hit⟩
    split at hit
    next depth => exact ⟨f,u,rd,by rw [limited_run,ite_eq_left cap,out],ok,depth,Option.some.inj hit⟩
    next => cases hit
  · rintro ⟨f,u,rd,out,ok,depth,whereAt⟩
    rw [limited_run] at out
    split at out
    next cap => exact ⟨f,⟨rd,cap,u,out,ok⟩,by simp [depth,whereAt]⟩
    next => cases out

private theorem packet_located (s : CheckpointStatementVisit.Stage) (k : KeyInput) (stage : CheckpointReachedPair.Stage k)
    (allowance : ℕ) (p : Equiv.Perm Block) (x : Block)
    (hit : packetSite s k allowance ((checkedStage k stage allowance).run (answer p)) p = some x) :
    ∃ cp, (SelectedCheckpoint.inspect x (checkedStage k stage allowance) []).run (answer p) = .found cp := by
  rw [show (checkedStage k stage allowance).run (answer p) = stageBytes k stage p from checkedStage_value ..] at hit
  obtain ⟨f,u,rd,ok,_,_,eq⟩ := (packet_site_iff ..).mp hit
  subst x
  have seen := stage_read k stage p f allowance rd ok
    (CheckpointComputeTrace.compute_final_trace k f p _ (site_mem s k f p))
  exact SelectedCheckpoint.first_found _ (checkedStage k stage allowance) [] p (by simp)
    (first_read (checkedStage_forward k stage allowance) p _ seen)

theorem packet_site_retry (s : CheckpointStatementVisit.Stage) (k : KeyInput) (stage : CheckpointReachedPair.Stage k)
    (queries allowance tries : ℕ) (budget : (packetProgram k stage).QueryBound queries)
    (room : queries+allowance < Params.v1Modulus^5) :
    let choose := packetSite s k allowance
    let A := checkedStage k stage allowance
    (𝔼 p, selected choose A [] tries false p) ≤ (queries+allowance : ℕ) / ((tries : ℝ)+1) ∧
    (𝔼 p, selected choose A [] tries true p) ≤ (queries+allowance : ℕ) := by
  intro choose A
  have available (p : Completion []) : unavailable choose A [] p = 0 := by
    unfold unavailable
    cases hit : choose (A.run (answer p.val)) p.val with
    | none => rfl
    | some x =>
      obtain ⟨cp,found⟩ := packet_located s k stage allowance p.val x hit
      simp only [A,found]
  let ref : Completion ([] : Hist Block) := ⟨Equiv.refl Block,by simp [Agrees]⟩
  have bound := fun work => selected_bound choose A [] ref (queries+allowance) tries work
    (stage_calls k stage allowance queries budget) (by simpa using room)
  exact ⟨by simpa only [Bool.false_eq_true,ite_false,available,Finset.expect_const_zero,zero_add,div_eq_mul_inv,one_mul] using bound false,
    by simpa only [ite_true,Finset.expect_const_zero,zero_add,mul_one] using bound true⟩

open CheckpointFullTrial CheckpointBlockVisits CheckpointNestedBlock in
private noncomputable def retryAt (choose : List Bool → Equiv.Perm Block → Option Block)
    (x : Block) (next : Block → Producer) (h : Hist Block) (fresh : x ∉ h.map Prod.fst)
    (p : Completion h) (n slack : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin slack) n) :=
  counted (fun b _ => b) (fun _ _ _ => false) fresh (fun w => choose ((next (w x)).run (answer w)) w) p n slack bits

open CheckpointFullTrial CheckpointFullRetry CheckpointBlockSampling in
private theorem retryAt_score (choose : List Bool → Equiv.Perm Block → Option Block) (score : Equiv.Perm Block → ℝ)
    (x : Block) (next : Block → Producer) (h : Hist Block) (fresh : x ∉ h.map Prod.fst)
    (p : Completion h) (n slack : ℕ) :
    let free := unused fresh p
    let test := fun q : Completion h => accepts choose x next h q.val
    let alt := proposal blockCodec h fresh free p
    (𝔼 bits, ((retryAt choose x next h fresh p n slack bits).1.map (fun v => score v.2.1)).getD 0) =
      if test p then 𝔼 bs, ((Retry.search (test ∘ alt) n (mapTape (draw blockCodec h free (padding h slack)) n bs)).1.map
        (fun y => score (alt y).val)).getD 0 else 0 := by
  intro free test alt
  let read := readAt (fun (b : Block) (_ : Equiv.Perm Block) => b) x (fun w => choose ((next (w x)).run (answer w)) w)
  have value (q : Completion h) : read q.val = if test q then some x else none := by
    cases got : choose ((next (q.val x)).run (answer q.val)) q.val with
    | none => simp [read,readAt,test,accepts,got]
    | some v => by_cases eq : v = x <;> simp [read,readAt,test,accepts,got,eq,Option.filter]
  let check := probe blockCodec fresh free read ((CheckpointFullOutput.split fresh (anchor blockCodec h free) p).1)
  have probeAt (y : Unused h) : check y = if test (alt y) then some (alt y,x) else none := by
    change (read (alt y).val).map _ = _
    rw [value]; split <;> rfl
  have found (ys : Retry.Tape (Unused h) n) :
      (CheckpointPathProbe.firstValue check n ys).1 = (Retry.search (test ∘ alt) n ys).1.map (fun y => (alt y,x)) := by
    have result := CheckpointPathProbe.firstValue_eq check (fun y => (alt y,x)) (by
      intro y v hv
      rw [probeAt] at hv
      split at hv <;> simpa using hv.symm) n ys
    have passes : (fun y => (check y).isSome) = test ∘ alt := by
      funext y
      rw [probeAt,Function.comp_apply]
      cases test (alt y) <;> rfl
    exact congrArg Prod.fst (passes ▸ result)
  have point (bits : Retry.Tape (Coin slack) n) :
      ((retryAt choose x next h fresh p n slack bits).1.map (fun v => score v.2.1)).getD 0 =
        if test p then ((Retry.search (test ∘ alt) n (mapTape (draw blockCodec h free (padding h slack)) n
          (coins h free n slack bits))).1.map (fun y => score (alt y).val)).getD 0 else 0 := by
    unfold retryAt
    rw [counted_result]
    unfold CheckpointFullTrial.run CheckpointFullTrial.attempts pairRun
    simp only [show readAt (fun (b : Block) (_ : Equiv.Perm Block) => b) x (fun w => choose ((next (w x)).run (answer w)) w) = read from rfl]
    rw [value]
    cases yes : test p
    · rfl
    · simp only [ite_true,CheckpointFullRetry.chosen]
      simp only [show probe blockCodec fresh free read ((CheckpointFullOutput.split fresh (anchor blockCodec h free) p).1) = check from rfl]
      rw [found]
      cases (Retry.search (test ∘ alt) n _).1 <;> rfl
  simp_rw [point]
  cases test p <;> simp only [Bool.false_eq_true,ite_false,ite_true,Finset.expect_const_zero]
  exact Fintype.expect_equiv (coins h free n slack) _ _ (fun _ => rfl)

open CheckpointFullTrial in
noncomputable def finitePacketRetry (j : CheckpointStatementVisit.Stage) (k : KeyInput) (stage : CheckpointReachedPair.Stage k)
    (allowance n slack : ℕ) (p : Equiv.Perm Block) (bits : Retry.Tape (CheckpointFullTrial.Coin slack) n) :=
  let A := checkedStage k stage allowance
  let choose := packetSite j k allowance
  match choose (A.run (answer p)) p with
  | none => (none,0)
  | some x =>
    match (SelectedCheckpoint.inspect x A []).run (answer p) with
    | .found cp => if ok : Agrees p cp.before ∧ x ∉ cp.before.map Prod.fst then
        let out := retryAt choose x cp.next cp.before ok.2 ⟨p,ok.1⟩ n slack bits
        (out.1.map (fun (pair : Block × Equiv.Perm Block × Block) => pair.2.1),out.2) else (none,0)
    | _ => (none,0)

open CheckpointFullTrial in
theorem finite_packet_return (j : CheckpointStatementVisit.Stage) (k : KeyInput) (stage : CheckpointReachedPair.Stage k)
    (allowance n slack : ℕ) (p q : Equiv.Perm Block) (bits : Retry.Tape (CheckpointFullTrial.Coin slack) n)
    (hit : (finitePacketRetry j k stage allowance n slack p bits).1 = some q) :
    ∃ x, packetSite j k allowance (stageBytes k stage p) p = some x ∧
      packetSite j k allowance (stageBytes k stage q) q = some x ∧
      ∃ cp, (SelectedCheckpoint.inspect x (checkedStage k stage allowance) []).run (answer p) = .found cp ∧ Agrees q cp.before := by
  let A := checkedStage k stage allowance
  let choose := packetSite j k allowance
  unfold finitePacketRetry at hit
  dsimp only at hit
  split at hit <;> try contradiction
  next z choice =>
    split at hit <;> try contradiction
    next cp found =>
      split at hit <;> try contradiction
      next valid =>
        obtain ⟨⟨x,q,y⟩,returned,rfl⟩ := Option.map_eq_some_iff.mp hit
        have accepted := run_result (fun b _ => b) (fun _ _ _ => false) valid.2
          (fun w => choose ((cp.next (w z)).run (answer w)) w) ⟨p,valid.1⟩ n slack bits x y q returned
        obtain ⟨_,replayed,rfl,eq,agree,_⟩ := accepted
        have located : (SelectedCheckpoint.locate x A []).run (answer p) = .found cp :=
          by simpa [SelectedCheckpoint.inspect,A] using found
        have path := (SelectedCheckpoint.located x A [] p (by simp [Agrees]) (by simp) cp located).2.2 q agree
        refine ⟨x,?_,?_,cp,found,agree⟩
        · simpa only [checkedStage_value] using choice
        · rw [←checkedStage_value k stage allowance q]
          exact (congrArg (fun bs => choose bs q) path.1).trans (replayed.trans (congrArg some eq))

open CheckpointFullTrial CheckpointBlockVisits CheckpointNestedBlock in
theorem finite_packet_retry_rate (j : CheckpointStatementVisit.Stage) (k : KeyInput)
    (stage : CheckpointReachedPair.Stage k) (queries allowance n slack : ℕ)
    (budget : (packetProgram k stage).QueryBound queries) (room : queries+allowance < Params.v1Modulus^5) (work : Bool) :
    let A := checkedStage k stage allowance
    let choose := packetSite j k allowance
    (𝔼 p : Completion ([] : Hist Block), 𝔼 bits, let out := finitePacketRetry j k stage allowance n slack p.val bits
      if work then (out.2 : ℝ) else win (choose (A.run (answer p.val)) p.val) - win out.1) ≤
        (queries+allowance : ℕ) * (if work then 1 + CheckpointSampledWork.workBias n slack else 1/((n:ℝ)+1) + n*(1/2^slack)) := by
  intro A choose
  let addr := fun (b : Block) (_ : Equiv.Perm Block) => b
  let keep := fun (_ : Equiv.Perm Block) (_ _ : Block) => false
  let child := fun x (next : Block → Producer) (w : Equiv.Perm Block) => choose ((next (w x)).run (answer w)) w
  let m : Measure (List Bool) := fun x next h fresh _ p =>
    if work then 𝔼 bits, ((calls addr fresh (child x next) p n slack bits) : ℝ)
    else win (readAt addr x (child x next) p.val) - (𝔼 bits, win (CheckpointFullTrial.run addr keep fresh (child x next) p n slack bits))
  have pos : ∀ x next h fresh sz p, 0 ≤ m x next h fresh sz p := by
    intro x next h fresh sz p
    dsimp only [m]
    split
    · exact expect_nonneg fun _ _ => Nat.cast_nonneg _
    · apply sub_nonneg.mpr
      apply expect_le Finset.univ_nonempty
      intro bits _
      cases out : CheckpointFullTrial.run addr keep fresh (child x next) p n slack bits with
      | none => change 0 ≤ win _; unfold win; split <;> norm_num
      | some pair =>
        obtain ⟨a,q,b⟩ := pair
        obtain ⟨read,_,key,_⟩ := run_result addr keep fresh (child x next) p n slack bits a b q out
        rw [(accepted addr ..).mpr ⟨read,key⟩]
        rfl
  let ref : Completion ([] : Hist Block) := ⟨Equiv.refl _,by simp [Agrees]⟩
  have N := stage_calls k stage allowance queries budget
  apply le_trans _ (charges_bound m _ (by split <;> first | positivity | linarith [CheckpointSampledWork.workBias_nonneg n slack])
    (queries+allowance) room _ A [] ref _ N (by simp))
  · apply expect_le_expect
    intro p _
    have nn := CheckpointBlockChosen.charges_nonneg m pos A [] p
    cases chosen : choose (A.run (answer p.val)) p.val with
    | none =>
      simpa only [finitePacketRetry,show checkedStage k stage allowance = A from rfl,
        show packetSite j k allowance = choose from rfl,chosen,win,Option.isSome_none,Bool.false_eq_true,ite_false,sub_self,
        Nat.cast_zero,ite_self,Finset.expect_const_zero] using nn
    | some x =>
      have ⟨cp,found⟩ := packet_located j k stage allowance p.val x chosen
      change (SelectedCheckpoint.inspect x A []).run (answer p.val) = .found cp at found
      have loc : (SelectedCheckpoint.locate x A []).run (answer p.val) = .found cp := by simpa [SelectedCheckpoint.inspect] using found
      have ⟨old,fresh,same⟩ := SelectedCheckpoint.located x A [] p.val p.property (by simp) cp loc
      have ⟨sz,bill⟩ := CheckpointPresetRetry.located_cost m pos x A [] p cp old _ N loc
      have fits : cp.before.length < Params.v1Modulus^5 := by simpa using sz.trans_lt (by simpa using room)
      have read : readAt addr x (child x cp.next) p.val = some x := (accepted addr ..).mpr ⟨(congrArg (fun bs => choose bs p.val) (same p.val old).1).symm.trans chosen,rfl⟩
      simp only [atQuery,dite_eq_left fresh,dite_eq_left fits,m,read] at bill
      cases work <;> simpa only [finitePacketRetry,show checkedStage k stage allowance = A from rfl,
        show packetSite j k allowance = choose from rfl,chosen,found,dite_eq_left (And.intro old fresh),retryAt,
        counted_calls,counted_result,Bool.false_eq_true,ite_false,ite_true,Finset.expect_sub_distrib,Fintype.expect_const,m,addr,child,keep,win,Option.isSome_map] using bill
  · intro x next h fresh _ live _
    cases work
    · simpa only [m,Bool.false_eq_true,ite_false,Finset.expect_sub_distrib,add_zero] using
        fixed_rate addr keep fresh (child x next) live.some n slack 0 le_rfl
          (fun _ _ _ => by simp [keep,CheckpointFullRetry.flag])
    · exact fixed_work addr fresh (child x next) live.some n slack

open CheckpointBlockVisits CheckpointFullTrial in
theorem finite_packet_distribution (j : CheckpointStatementVisit.Stage) (k : KeyInput)
    (stage : CheckpointReachedPair.Stage k) (queries allowance n slack : ℕ)
    (budget : (packetProgram k stage).QueryBound queries) (room : queries+allowance < Params.v1Modulus^5)
    (score : Equiv.Perm Block → ℝ) (lo : ∀ p, 0 ≤ score p) (hi : ∀ p, score p ≤ 1) :
    (𝔼 p : Completion ([] : Hist Block), 𝔼 bits, ((finitePacketRetry j k stage allowance n slack p.val bits).1.map score).getD 0) ≤
      (𝔼 p : Completion ([] : Hist Block), score p.val) + n*(1/2^slack) := by
  let A := checkedStage k stage allowance
  let choose := packetSite j k allowance
  let ref : Completion ([] : Hist Block) := ⟨Equiv.refl _,by simp [Agrees]⟩
  let _ : Nonempty (Completion ([] : Hist Block)) := ⟨ref⟩
  have law := finite_selected_padded_weight choose score A [] ref n slack (fun h => padding h slack)
    (fun h => Nat.le_add_left ..) lo hi
  let m : Measure (List Bool) := fun x next h fresh _ p =>
    let free := unused fresh p
    let alt := proposal blockCodec h fresh free p
    let test := fun q : Completion h => accepts choose x next h q.val
    if test p then 𝔼 bits, ((Retry.search (test ∘ alt) n (CheckpointBlockSampling.mapTape
      (draw blockCodec h free (padding h slack)) n bits)).1.map (fun y => score (alt y).val)).getD 0 else 0
  have pos : ∀ x next h fresh sz p, 0 ≤ m x next h fresh sz p := by
    intro x next h fresh sz p
    dsimp only [m]
    split
    · apply expect_nonneg
      intro bits _
      cases (Retry.search _ n _).1 <;> simp [lo]
    · rfl
  apply le_trans _ (le_trans law _)
  · apply expect_le_expect
    intro p _
    change _ ≤ charges m A [] p
    have nn := CheckpointBlockChosen.charges_nonneg m pos A [] p
    simp only [finitePacketRetry,show checkedStage k stage allowance = A from rfl,show packetSite j k allowance = choose from rfl]
    cases chosen : choose (A.run (answer p.val)) p.val with
    | none => simpa only [Option.map_none,Option.getD_none,Finset.expect_const_zero] using nn
    | some x =>
      obtain ⟨cp,found⟩ := packet_located j k stage allowance p.val x chosen
      change (SelectedCheckpoint.inspect x A []).run (answer p.val) = .found cp at found
      have loc : (SelectedCheckpoint.locate x A []).run (answer p.val) = .found cp := by simpa [SelectedCheckpoint.inspect] using found
      obtain ⟨old,fresh,_⟩ := SelectedCheckpoint.located x A [] p.val p.property (by simp) cp loc
      obtain ⟨size,paid⟩ := CheckpointPresetRetry.located_cost m pos x A [] p cp old _ (stage_calls k stage allowance queries budget) loc
      have fits : cp.before.length < Params.v1Modulus^5 := by simpa using size.trans_lt (by simpa using room)
      simp only [atQuery,dite_eq_left fresh,dite_eq_left fits] at paid
      simp only [found,dite_eq_left (And.intro old fresh),Option.map_map,Function.comp_def]
      exact (retryAt_score choose score x cp.next cp.before fresh ⟨p.val,old⟩ n slack).le.trans paid
  · rw [←Fintype.expect_const (ι := Completion ([] : Hist Block)) (n*(1/(2:ℝ)^slack)),←Finset.expect_add_distrib]
    apply expect_le_expect
    intro p _
    split
    · simp only [Fintype.expect_const,le_refl]
    · exact add_nonneg (lo _) (by positivity)

private theorem first_mapped_le {R S : Type} [Fintype R] [Nonempty R] (draw : R → S) (test : S → Bool)
    (score : S → ℝ) (pos : ∀ y, 0 ≤ score y) (n : ℕ) :
    (𝔼 bits, ((Retry.search test n (CheckpointBlockSampling.mapTape draw n bits)).1.map score).getD 0) ≤
      n*(𝔼 b, score (draw b)) := by
  induction n with
  | zero => simp [Retry.search]
  | succ n ih =>
    rw [Retry.mean_step]
    have per (b : R) : (𝔼 bs : Retry.Tape R n, ((Retry.search test (n+1)
        (CheckpointBlockSampling.mapTape draw (n+1) (b,bs))).1.map score).getD 0) ≤ score (draw b) + n*(𝔼 c, score (draw c)) := by
      cases step : test (draw b)
      · simpa only [CheckpointBlockSampling.mapTape,Retry.search,step,Bool.false_eq_true,ite_false] using
          ih.trans (le_add_of_nonneg_left (pos (draw b)))
      · simpa only [CheckpointBlockSampling.mapTape,Retry.search,step,ite_true,Option.map_some,Option.getD_some,Fintype.expect_const] using
          le_add_of_nonneg_right (mul_nonneg (Nat.cast_nonneg n) (expect_nonneg fun b _ => pos (draw b))) (a := score (draw b))
    exact (expect_le_expect (fun b _ => per b)).trans_eq (by rw [Finset.expect_add_distrib,Fintype.expect_const,Nat.cast_succ,add_mul,one_mul,add_comm])

private noncomputable def visitScore (j : CheckpointStatementVisit.Stage) (k : KeyInput) (stage : CheckpointReachedPair.Stage k)
    (allowance : ℕ) (score : Block → Hist Block → Equiv.Perm Block → Equiv.Perm Block → ℝ) (p q : Equiv.Perm Block) : ℝ :=
  match packetSite j k allowance ((checkedStage k stage allowance).run (answer p)) p with
  | none => 0
  | some x => match (SelectedCheckpoint.inspect x (checkedStage k stage allowance) []).run (answer p) with
    | .found cp => score x cp.before p q
    | _ => 0

open CheckpointFullTrial CheckpointBlockVisits in
attribute [local irreducible] checkedStage stageBytes packetSite proposal draw blockCodec retryAt in
private theorem finite_visit_charge (j : CheckpointStatementVisit.Stage) (k : KeyInput) (stage : CheckpointReachedPair.Stage k)
    (queries allowance n slack : ℕ) (budget : (packetProgram k stage).QueryBound queries)
    (room : queries+allowance < Params.v1Modulus^5) (score : Block → Hist Block → Equiv.Perm Block → Equiv.Perm Block → ℝ)
    (pos : ∀ x h p q, 0 ≤ score x h p q) (loss : ℝ) (nn : 0 ≤ loss)
    (localRate : ∀ x h (p₀ : Completion h) (fresh : x ∉ h.map Prod.fst), h.length ≤ queries+allowance →
      let free := unused fresh p₀
      (𝔼 p : Completion h, 𝔼 bits, score x h p.val (proposal blockCodec h fresh free p
          (draw blockCodec h free (padding h slack) bits)).val) ≤ loss) :
    (𝔼 p : Completion ([] : Hist Block), 𝔼 bits, ((finitePacketRetry j k stage allowance n slack p.val bits).1.map
      (fun q => visitScore j k stage allowance score p.val q)).getD 0) ≤ (queries+allowance : ℕ)*(n*loss) := by
  let A := checkedStage k stage allowance
  let choose := packetSite j k allowance
  let m : Measure (List Bool) := fun x _ h fresh _ p =>
    let free := unused fresh p
    n*(𝔼 bits, score x h p.val (proposal blockCodec h fresh free p (draw blockCodec h free (padding h slack) bits)).val)
  have nonneg : ∀ x next h fresh sz p, 0 ≤ m x next h fresh sz p :=
    fun _ _ _ _ _ _ => mul_nonneg (Nat.cast_nonneg _) (expect_nonneg fun _ _ => pos ..)
  let ref : Completion ([] : Hist Block) := ⟨Equiv.refl _,by simp [Agrees]⟩
  apply le_trans _ (charges_bound m _ (mul_nonneg (Nat.cast_nonneg n) nn) _ room _ A [] ref _ (stage_calls k stage allowance queries budget) (by simp))
  · apply expect_le_expect
    intro p _
    simp only [finitePacketRetry,visitScore,show checkedStage k stage allowance = A from rfl,show packetSite j k allowance = choose from rfl]
    cases sel : choose (A.run (answer p.val)) p.val with
    | none => simpa only [Option.map_none,Option.getD_none,Finset.expect_const_zero] using CheckpointBlockChosen.charges_nonneg m nonneg A [] p
    | some x =>
      obtain ⟨cp,found⟩ := packet_located j k stage allowance p.val x sel
      change (SelectedCheckpoint.inspect x A []).run (answer p.val) = .found cp at found
      have loc : (SelectedCheckpoint.locate x A []).run (answer p.val) = .found cp := by simpa [SelectedCheckpoint.inspect] using found
      obtain ⟨old,fresh,_⟩ := SelectedCheckpoint.located x A [] p.val p.property (by simp) cp loc
      obtain ⟨size,bill⟩ := CheckpointPresetRetry.located_cost m nonneg x A [] p cp old _ (stage_calls k stage allowance queries budget) loc
      have fits : cp.before.length < Params.v1Modulus^5 := by simpa using size.trans_lt (by simpa using room)
      simp only [atQuery,dite_eq_left fresh,dite_eq_left fits] at bill
      apply le_trans _ bill
      simp only [found,dite_eq_left (And.intro old fresh),Option.map_map,Function.comp_def]
      rw [retryAt_score choose (score x cp.before p.val) x cp.next cp.before fresh ⟨p.val,old⟩ n slack]
      split
      · exact first_mapped_le _ _ _ (fun _ => pos ..) n
      · exact nonneg x cp.next _ fresh fits _
  · intro x next h fresh _ live len
    simp only [m,←Finset.mul_expect]
    exact mul_le_mul_of_nonneg_left (localRate x h live.some fresh len) (Nat.cast_nonneg _)

noncomputable def finitePrefix (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (allowance slack : ℕ)
    (tries : CheckpointStatementVisit.Stage → ℕ) (score : Equiv.Perm Block → ℝ) :
    List CheckpointStatementVisit.Stage → Equiv.Perm Block → ℝ
  | [], p => score p
  | j::js, p => 𝔼 bits, ((finitePacketRetry j k stage allowance (tries j) slack p bits).1.map
      (finitePrefix k stage allowance slack tries score js)).getD 0

theorem finite_prefix_distribution (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (queries allowance slack : ℕ)
    (tries : CheckpointStatementVisit.Stage → ℕ) (score : Equiv.Perm Block → ℝ)
    (lo : ∀ p, 0 ≤ score p) (hi : ∀ p, score p ≤ 1)
    (budget : (packetProgram k stage).QueryBound queries) (room : queries+allowance < Params.v1Modulus^5)
    (js : List CheckpointStatementVisit.Stage) :
    (𝔼 p : Completion ([] : Hist Block), finitePrefix k stage allowance slack tries score js p.val) ≤
      (𝔼 p : Completion ([] : Hist Block), score p.val) + (js.map tries).sum*(1/2^slack) := by
  let path := finitePrefix k stage allowance slack tries score
  have range (stages) (p) : 0 ≤ path stages p ∧ path stages p ≤ 1 := by
    induction stages generalizing p with
    | nil => exact ⟨lo p,hi p⟩
    | cons j js ih =>
      have each bits : let out := (finitePacketRetry j k stage allowance (tries j) slack p bits).1
                       0 ≤ (out.map (path js)).getD 0 ∧ (out.map (path js)).getD 0 ≤ 1 := by
        dsimp only
        cases (finitePacketRetry j k stage allowance (tries j) slack p bits).1 with
        | none => exact ⟨le_rfl,zero_le_one⟩
        | some q => exact ih q
      exact ⟨expect_nonneg (fun b _ => (each b).1),expect_le univ_nonempty (fun b _ => (each b).2)⟩
  induction js with
  | nil => simp only [finitePrefix,List.map_nil,List.sum_nil,Nat.cast_zero,zero_mul,add_zero,le_refl]
  | cons j js ih =>
    have step := finite_packet_distribution j k stage queries allowance (tries j) slack budget room
      (path js) (fun p => (range js p).1) (fun p => (range js p).2)
    calc
      _ ≤ (𝔼 p : Completion ([] : Hist Block), path js p.val) + (tries j)*(1/2^slack) := step
      _ ≤ _ := by
        simp only [List.map_cons,List.sum_cons,Nat.cast_add,add_mul]
        change (𝔼 p : Completion ([] : Hist Block), path js p.val) ≤ _ at ih
        linarith

open CheckpointNestedBlock in
private theorem live_site (j : CheckpointStatementVisit.Stage) (k : KeyInput) (bs : List Bool)
    (p : Equiv.Perm Block) (allowance : ℕ) :
    win (packetSite j k allowance bs p) = win ((openedPacket k bs allowance).run p |>.filter (fun f => decide (f.folds < 64))) := by
  unfold packetSite
  cases h : (openedPacket k bs allowance).run p with
  | none => rfl
  | some f => by_cases d : f.folds < 64 <;> simp [d,win,Option.filter]

open CheckpointNestedBlock in
theorem finite_prefix_exhaustion (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (queries allowance slack : ℕ)
    (tries : CheckpointStatementVisit.Stage → ℕ) (js : List CheckpointStatementVisit.Stage)
    (budget : (packetProgram k stage).QueryBound queries) (room : queries+allowance < Params.v1Modulus^5) :
    let live := fun p => win (((openedPacket k (stageBytes k stage p) allowance).run p).filter (fun f => decide (f.folds < 64)))
    (𝔼 p : Completion ([] : Hist Block), (live p.val - finitePrefix k stage allowance slack tries live js p.val)) ≤
      (js.map (fun j => (queries+allowance : ℕ)*(1/((tries j : ℝ)+1) + tries j*(1/2^slack)) + tries j*(1/2^slack))).sum := by
  intro live
  let retry := fun j p => finitePacketRetry j k stage allowance (tries j) slack p
  let path := finitePrefix k stage allowance slack tries live
  have live01 (p) : live p = 0 ∨ live p = 1 := by dsimp only [live,win]; split <;> simp
  have sites (j p) : win (packetSite j k allowance (stageBytes k stage p) p) = live p := live_site ..
  have both {j p q bits} (hit : (retry j p bits).1 = some q) : live p = 1 ∧ live q = 1 := by
    obtain ⟨x,orig,alt,_⟩ := finite_packet_return _ _ _ _ _ _ _ _ _ hit
    exact ⟨(sites j p).symm.trans (by rw [orig]; rfl),(sites j q).symm.trans (by rw [alt]; rfl)⟩
  have range (stages p) : 0 ≤ path stages p ∧ path stages p ≤ live p := by
    induction stages generalizing p with
    | nil => change 0 ≤ live p ∧ live p ≤ live p; exact ⟨(live01 p).elim (fun h => h.ge) (fun h => h ▸ zero_le_one),le_rfl⟩
    | cons j js ih =>
      have each bits : 0 ≤ ((retry j p bits).1.map (path js)).getD 0 ∧ ((retry j p bits).1.map (path js)).getD 0 ≤ live p := by
        cases hit : (retry j p bits).1 with
        | none => exact ⟨le_rfl,(live01 p).elim (fun h => h.ge) (fun h => h ▸ zero_le_one)⟩
        | some q => exact ⟨(ih q).1,(ih q).2.trans_eq ((both hit).2.trans (both hit).1.symm)⟩
      exact ⟨expect_nonneg (fun b _ => (each b).1),expect_le univ_nonempty (fun b _ => (each b).2)⟩
  induction js with
  | nil => simp only [finitePrefix,sub_self,Finset.expect_const_zero,List.map_nil,List.sum_nil,le_refl]
  | cons j js ih =>
    let loss := fun p => live p - path js p
    have step := finite_packet_retry_rate j k stage queries allowance (tries j) slack budget room false
    simp only [Bool.false_eq_true,ite_false,checkedStage_value,sites] at step
    have tail := finite_packet_distribution j k stage queries allowance (tries j) slack budget room loss
      (fun p => sub_nonneg.mpr (range js p).2)
      (fun p => (sub_le_self _ (range js p).1).trans ((live01 p).elim (fun h => h ▸ zero_le_one) (fun h => h.le)))
    have eq (p : Completion ([] : Hist Block)) : live p.val - path (j::js) p.val =
        (𝔼 b, (live p.val - win (retry j p.val b).1)) + (𝔼 b, ((retry j p.val b).1.map loss).getD 0) := by
      rw [←Finset.expect_add_distrib,←Fintype.expect_const (ι := Retry.Tape (CheckpointFullTrial.Coin slack) (tries j)) (live p.val),
        show path (j::js) p.val = 𝔼 b, ((retry j p.val b).1.map (path js)).getD 0 from rfl,←Finset.expect_sub_distrib]
      apply Finset.expect_congr rfl
      intro b _
      cases hit : (retry j p.val b).1 with
      | none => simp [win]
      | some q => simp [win,loss,(both hit).2]
    change (𝔼 p : Completion ([] : Hist Block), (live p.val - path (j::js) p.val)) ≤ _
    simp_rw [eq]
    rw [Finset.expect_add_distrib,List.map_cons,List.sum_cons]
    change (𝔼 p : Completion ([] : Hist Block), loss p.val) ≤ _ at ih
    apply (add_le_add step tail).trans
    linarith

end

section
open CheckpointFirstSumcheck CheckpointTargetCheck CheckpointDigestProjection

theorem packet_digest_recorded (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (allowance : ℕ)
    (f g : FoldClaim k.lane.types) (p : Equiv.Perm Block) (x : Block) (cp : SelectedCheckpoint.Site Block (List Bool))
    (found : (SelectedCheckpoint.inspect x (checkedStage k stage allowance) []).run (answer p) = .found cp)
    (logged : ∀ e ∈ (digest f.running).trace p, e ∈ cp.before) (q : Completion cp.before)
    (opened : (openedPacket k (stageBytes k stage q.val) allowance).run q.val = some g)
    (hit : (checkDigest (CheckpointPhysicalReport.encode (.digest f.running g.running))).run q.val = true) :
    RecordedCollision (checkedStage k stage allowance) q.val := by
  let A := checkedStage k stage allowance
  have loc : (SelectedCheckpoint.locate x A []).run (answer p) = .found cp := by
    simpa [SelectedCheckpoint.inspect,A] using found
  have again : (SelectedCheckpoint.inspect x A []).run (answer q.val) = .found cp := by
    simpa [SelectedCheckpoint.inspect] using (CheckpointReplayPrefix.locate_again x A [] p q.val cp loc q.property).1
  obtain ⟨pre,rest,split,hist,_⟩ := CheckpointOriginalSite.cut [] q.val x A cp again
  obtain ⟨rd,fits,u,replayed,_⟩ := (openedPacket_iff ..).mp opened
  have ok : (CheckpointSetupFold.limited k g allowance).run q.val = some u := by
    simpa only [CheckpointSetupFold.limited_run,ite_eq_left fits] using replayed
  obtain ⟨ne,eq⟩ := (checked_pair ..).mp hit
  refine ⟨_,_,ne,eq,fun e he => ?_⟩
  rcases List.mem_append.mp he with orig | alt
  · have tr := (CheckpointFinalBlock.replay_trace (digest f.running) p q.val (fun e he => q.property e (logged e he))).2
    change e ∈ known [] (A.trace (answer q.val))
    rw [split]; exact mem_known_append (hist ▸ logged e (tr ▸ orig))
  · exact stage_log k stage [] q.val g allowance rd ok (CheckpointOriginalDigest.digest_log .running k g q.val e alt)

theorem packet_digest_retry_rate (s : Stage) (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (queries allowance tries : ℕ)
    (budget : (packetProgram k stage).QueryBound queries) (room : queries+allowance < Params.v1Modulus^5) :
    let A := checkedStage k stage allowance
    (𝔼 p, successful (packetSite s k allowance) (fun q => if RecordedCollision A q then (1:ℝ) else 0) A [] tries p) ≤
      (permEscapeSum (fun i => (3*i+2)*Params.v1Modulus^12) (Fintype.card Block) 0 (queries+allowance) : ℚ) := by
  intro A
  have calls := stage_calls k stage allowance queries budget
  apply le_trans (original_distribution _ _ A [] ⟨Equiv.refl Block,by simp [Agrees]⟩ tries _ calls (by simpa using room)
    (fun q => by split <;> norm_num))
  rw [CheckpointPresetRetry.mass_indicator]
  simp only [Agrees,List.not_mem_nil,false_implies,forall_const,true_and,Finset.filter_true,Finset.card_univ]
  have rate := (Rat.cast_le (K := ℝ)).mpr (recorded_collision_rate A _ calls)
  push_cast at rate
  exact rate

end

theorem packet_report_loss (k : KeyInput) (root f g : FoldClaim k.lane.types) (original replay : Equiv.Perm Block)
    (kept : CheckpointFirstSumcheck.Preserves k root f) (ev : Evidence k f g replay)
    (lost : (report k root g).run original = none) :
    let bytes := CheckpointPhysicalReport.encode (.digest f.running g.running)
    (checkDigest bytes).run replay = true ∧ (checkDigest bytes).run original = false := by
  have acc : f.running = root.running := congrArg (fun s => s.acc) kept.statement
  have no : ¬ Evidence k root g original := by
    intro yes
    have := (report_found k root g original).mpr yes
    rw [lost] at this
    exact Bool.false_ne_true this
  obtain kernel | digest := ev
  · exact (no (.inl (kept.saved ▸ kernel))).elim
  · exact ⟨digest,Bool.eq_false_iff.mpr (fun hit => no (.inr (acc ▸ hit)))⟩

section
open CheckpointFirstSumcheck CheckpointReachedPair CheckpointPhysicalReport CheckpointDeployedWorld
variable (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (allowance : ℕ) (tries : Stage → ℕ)
    (coins : ∀ j (cp : SelectedCheckpoint.Site Block (List Bool)), Completion cp.before → Retry.Tape (Completion cp.before) (tries j))

noncomputable def packetScan (original : Equiv.Perm Block) : Option (List UInt8) := do
  let root ← CheckpointPending.readPacket k (stageBytes k stage original)
  scanWith (checkedStage k stage allowance) [] tries (fun j => packetSite j k allowance)
    (fun _ _ bs => (CheckpointPending.readPacket k bs).bind fun g => (report k root g).run original)
    id (fun j cp p run => run (coins j cp p)) (.initial :: foldStages) original

private theorem report_checked (f g : FoldClaim k.lane.types) (bytes : List UInt8)
    (found : (report k f g).run world = some bytes) : checkBytes k.app (List.ofFn k.seed) bytes = true := by
  rcases report_sound k f g world bytes found with ⟨rfl,kernel⟩ | ⟨rfl,digest⟩
  · rw [checkBytes_encode]
    exact (msis_iff ..).mpr kernel
  · exact (deployed_pair k _ _).symm.trans digest

theorem packet_scan_checked (bytes : List UInt8) (hit : packetScan k stage allowance tries coins world = some bytes) :
    CheckpointPhysicalReport.checkBytes k.app (List.ofFn k.seed) bytes = true := by
  unfold packetScan at hit
  obtain ⟨root,_,out⟩ := Option.bind_eq_some_iff.mp hit
  obtain ⟨_,_,_,_,_,_,_,_,_,got⟩ := scan_return _ _ tries coins _ _ _ _ bytes out
  obtain ⟨g,_,found⟩ := Option.bind_eq_some_iff.mp got
  exact report_checked k root g bytes found

end

open AdaptiveFoldGame CheckpointChainOrigin CheckpointSetupProjection in
private theorem recorded_site (j : Stage) (k : KeyInput) (f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (allowance total : ℕ) (p : Equiv.Perm Block) (read : readFold k.seed (A.run (answer p)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p)) allowance total).run p = true)
    (ordered : ¬ Unordered h k.seed A allowance p) :
    ∃ cp, (SelectedCheckpoint.inspect (j.site k f p) (withFoldCheck k.seed A allowance) h).run (answer p) = .found cp := by
  apply CheckpointPresetRetry.found_of_new _ _ _ _ (p (j.site k f p))
  have tr : (withFoldCheck k.seed A allowance).trace (answer p) = (program k.seed A allowance).trace (answer p) := by
    simp only [withFoldCheck,program,RoK.OracleComp.trace_bind,RoK.OracleComp.trace_map]
  rw [tr]
  apply List.Sublist.subset _ (site_mem j k f p)
  obtain ⟨z,app⟩ := k
  simp only [readFold,Option.bind_eq_bind,Option.bind_eq_some_iff] at read
  obtain ⟨s,dec,c,parsed,r,has,eq⟩ := read
  split at eq
  · contradiction
  next nz =>
    have folded := ((CheckpointOriginalVerifier.positive_replay z _ s allowance total c r p dec parsed has
      (Nat.pos_of_ne_zero nz)).mp pass).2.2
    cases Option.some.inj eq
    by_contra missing
    exact ordered ⟨folded,s,c,r,dec,parsed,has,missing⟩

theorem checked_unavailable (j : Stage) (acceptsApp : AdaptiveFoldGame.Application → Bool) (z : Seed) (A : Producer)
    (h : Hist Block) (allowance total : ℕ) (p : Completion h) :
    unavailable (address j acceptsApp z allowance total) (withFoldCheck z A allowance) h p ≤
      if Unordered h z A allowance p.val then (1:ℝ) else 0 := by
  unfold unavailable
  rw [withFoldCheck_run]
  cases hit : address j acceptsApp z allowance total (A.run (answer p.val)) p.val with
  | none => change (0:ℝ) ≤ _; split <;> norm_num
  | some x =>
    obtain ⟨k,f,rd,_,ok,rfl⟩ := (address_iff ..).mp hit
    have seed := readFold_seed rd
    subst z
    change (match (SelectedCheckpoint.inspect (j.site k f p.val) (withFoldCheck k.seed A allowance) h).run (answer p.val) with
      | .found _ => (0:ℝ) | _ => 1) ≤ _
    by_cases order : Unordered h k.seed A allowance p.val
    · rw [ite_eq_left order]; split <;> norm_num
    · obtain ⟨cp,found⟩ := recorded_site j k f h A allowance total p.val rd ok order
      rw [found,ite_eq_right order]

theorem checked_missing_rate (acceptsApp : AdaptiveFoldGame.Application → Bool) (A : Seed → Producer)
    (h : Hist Block) (ref : Completion h) (queries allowance total : ℕ) (bound : ∀ z, (A z).QueryBound queries) :
    let n := queries + allowance
    let P := (dom h).card
    let M := Fintype.card Block
    (𝔼 z : Seed, 𝔼 p : Completion h, if ∃ j : Stage, 0 < unavailable (address j acceptsApp z allowance total)
      (withFoldCheck z (A z) allowance) h p then (1:ℝ) else 0) ≤ (P:ℝ)/2^256 +
      ((permEscapeSum (fun i => (2*i+1+Params.v1Modulus^2)*Params.v1Modulus^12) M P n +
        permEscapeSum (fun _ => P*Params.v1Modulus^12) M P n : ℚ) : ℝ) := by
  intro n P M
  have point (z : Seed) (p : Completion h) :
      (if ∃ j : Stage, 0 < unavailable (address j acceptsApp z allowance total) (withFoldCheck z (A z) allowance) h p then (1:ℝ) else 0) ≤
        if Unordered h z (A z) allowance p.val then 1 else 0 := by
    split
    next hit =>
      obtain ⟨j,positive⟩ := hit
      have charge := positive.trans_le (checked_unavailable j acceptsApp z (A z) h allowance total p)
      split at charge <;> simp_all
    next => split <;> norm_num
  apply (expect_le_expect (fun z _ => expect_le_expect (fun p _ => point z p))).trans
  simp only [CheckpointPresetRetry.mass_indicator]
  have count := (Rat.cast_le (K := ℝ)).mpr (CheckpointOriginalFoldTrace.order_rate h ref.val ref.property A queries allowance bound)
  rw [Fintype.expect_eq_sum_div_card] at count ⊢
  push_cast at count ⊢
  exact count

section
variable (app : AdaptiveFoldGame.Application) (z : Seed) (A : Producer) (h : Hist Block) (allowance total trials : ℕ)

noncomputable def lostReport (p q : Equiv.Perm Block) : ℝ :=
  match readFold z (A.run (answer p)) with
  | none => 0
  | some ⟨k,f⟩ =>
    let test := reportFrom k f (A.run (answer q))
    if (test.run q).isSome ∧ ∃ world : Equiv.Perm Block, test.run world = none then 1 else 0

noncomputable def parentCollision (p q : Equiv.Perm Block) : ℝ :=
  match readFold z (A.run (answer p)) with
  | none => 0
  | some ⟨k,f⟩ =>
    let wire := (reportFrom k f (A.run (answer q))).run p
    if wire.any (fun bytes => (checkDigest bytes).run p) then 1 else 0

private theorem lost_le (p q : Equiv.Perm Block) :
    lostReport z A p q ≤ reportDrift z A p q + parentCollision z A p q := by
  dsimp only [lostReport,reportDrift,parentCollision]
  split
  next miss => simp [miss]
  next k f orig =>
    simp only [orig]
    split
    next lost =>
      obtain ⟨someReport,world,empty⟩ := lost
      split
      next same =>
        rw [←same] at someReport
        cases rd : readFold k.seed (A.run (answer q)) with
        | none => simp only [reportFrom,rd] at someReport; cases someReport
        | some packet =>
          obtain ⟨l,g⟩ := packet
          by_cases key : l = k
          · subst l
            simp only [reportFrom,rd,dite_true] at someReport empty ⊢
            dsimp only [report] at someReport empty ⊢
            split at empty
            next => cases empty
            next no =>
              simp only [ite_eq_right no,RoK.OracleComp.run_map] at someReport ⊢
              split at someReport
              next hit => simp only [Option.any_some,hit,ite_true,zero_add,le_refl]
              next => cases someReport
          · simp only [reportFrom,rd,dite_eq_right key] at someReport; cases someReport
      next => split <;> norm_num
    next => split <;> split <;> norm_num

theorem scan_lost_rate (ref : Completion h) (tries : Stage → ℕ) (N : ℕ) (bound : A.QueryBound N)
    (room : h.length+N < Params.v1Modulus^5) (stages : List Stage := foldStages) :
    let select := fun j => CheckpointStatementVisit.address j (fun a => decide (a = app)) z allowance total
    let picked := fun (score : Equiv.Perm Block → Equiv.Perm Block → ℝ) j (p : Completion h) =>
      successful (select j) (score p.val) A h (tries j) p
    let risk := 𝔼 p : Completion h, if Unordered h z A allowance p.val ∨
      CheckpointOriginalDigest.Changed .running h z A allowance p.val then (1:ℝ) else 0
    (𝔼 p : Completion h, schedule select A h tries (picked (lostReport z A)) (fun _ => 0) stages p.val) ≤
      (stages.map (fun j => 2*risk + 𝔼 p : Completion h, picked (parentCollision z A) j p)).sum := by
  intro select picked risk
  have pos (j p) : 0 ≤ picked (lostReport z A) j p := by
    apply successful_nonneg
    intro q
    dsimp only [lostReport]
    split
    · rfl
    · split <;> norm_num
  have each (j p) : picked (lostReport z A) j p ≤ picked (reportDrift z A) j p + picked (parentCollision z A) j p := by
    dsimp only [picked,successful]
    split
    · norm_num
    · split
      next cp _ =>
        rw [←expect_add_distrib]
        apply expect_le_expect
        intro bits _
        cases (sample _ _ cp (tries j) bits).1 with
        | none => simp
        | some q => exact lost_le z A p.val q.val
      next => norm_num
  have localRate (j) := stage_drift_rate app z A h allowance total (tries j) j ref N bound room
  have sum := schedule_bound select A h tries _ (fun _ => 0) pos (fun _ => le_rfl)
    stages ref N bound room (fun j => 2*risk + 𝔼 p : Completion h, picked (parentCollision z A) j p) (by
      intro j
      apply (expect_le_expect (fun p _ => each j p)).trans
      rw [expect_add_distrib]
      exact add_le_add_left (localRate j) _)
  simpa only [Finset.expect_const_zero,add_zero] using sum

end

section
variable (k : KeyInput) (root : FoldClaim k.lane.types) (original : Equiv.Perm Block) (A : Producer)
    (h : Hist Block) (allowance total : ℕ) (tries : Stage → ℕ)

noncomputable def comparableReport (p q : Equiv.Perm Block) (raw : List Bool) : Option (List UInt8) := do
  let ⟨l,f⟩ ← readFold k.seed (A.run (answer p))
  if l = k ∧ f.running = root.running ∧ f.witness = root.witness then (reportFrom k root raw).run q else none

private theorem reportFrom_aligned (k : KeyInput) (f root : FoldClaim k.lane.types) (raw : List Bool)
    (acc : f.running = root.running) (w : f.witness = root.witness) : reportFrom k f raw = reportFrom k root raw := by
  unfold reportFrom
  split
  · split
    · simp only [report,acc,w]
    · rfl
  · rfl

theorem comparableReport_eq (f : FoldClaim k.lane.types) (acc : f.running = root.running)
    (w : f.witness = root.witness) : comparableReport k f A = comparableReport k root A := by
  funext p q raw
  simp only [comparableReport,acc,w,reportFrom_aligned k f root raw acc w]

private theorem comparable_lost (p q : Equiv.Perm Block) (raw : List Bool) (same : A.run (answer q) = raw)
    (reported : (comparableReport k root A p q raw).isSome = true)
    (empty : (reportFrom k root raw).run original = none) : lostReport k.seed A p q = 1 := by
  cases read : readFold k.seed (A.run (answer p)) with
  | none => simp only [comparableReport,read] at reported; cases reported
  | some pack =>
    obtain ⟨l,f⟩ := pack
    simp only [comparableReport,read,Option.bind_eq_bind,Option.bind_some] at reported
    split at reported
    next ok =>
      obtain ⟨rfl,acc,w⟩ := ok
      simp only [lostReport,read,same,reportFrom_aligned l f root raw acc w]
      exact ite_eq_left ⟨reported,original,empty⟩
    next => cases reported

noncomputable abbrev scanMissWith (A : Producer) (h : Hist Block) (tries : Stage → ℕ)
    (choose : Stage → List Bool → Equiv.Perm Block → Option Block)
    (check : Equiv.Perm Block → Equiv.Perm Block → List Bool → Option (List UInt8)) :=
  scanWith A h tries choose check (fun out => if out.isNone then (1:ℝ) else 0)
    (fun _ _ _ run => 𝔼 tape, run tape)

noncomputable abbrev scanMiss (check : Equiv.Perm Block → Equiv.Perm Block → List Bool → Option (List UInt8)) :=
  scanMissWith A h tries (fun j => CheckpointStatementVisit.address j (fun a => decide (a = k.app)) k.seed allowance total) check

open AdaptiveFoldGame in
def scanOpening (out : Option (List UInt8)) : Opening (2^19) :=
  (out.bind readOpening).getD (.inr 0)

theorem opening_miss (stages : List Stage) (p : Equiv.Perm Block) :
    let check := fun (_ _ : Equiv.Perm Block) raw => (reportFrom k root raw).run original
    let score := fun finish => scanWith A h tries (fun j => CheckpointStatementVisit.address j (fun a => decide (a = k.app)) k.seed allowance total) check finish
      (fun _ _ _ run => 𝔼 tape, run tape) stages p
    score (fun out => if root.Extracted (k.app.relation (List.ofFn k.seed)) (scanOpening out) then 0 else (1:ℝ)) ≤
      scanMiss k A h allowance total tries check stages p +
        score (fun out => if out.any (fun bs => (checkDigest bs).run original) then 1 else 0) := by
  have empty : (if root.Extracted (k.app.relation (List.ofFn k.seed)) (scanOpening none) then (0:ℝ) else 1) ≤ 1 + 0 := by split <;> norm_num
  induction stages generalizing p with
  | nil => exact empty
  | cons j rest ih =>
    dsimp only
    unfold scanMiss scanMissWith
    simp only [scanWith]
    split
    · exact empty
    · split
      next cp _ =>
        split
        next saved =>
          rw [← expect_add_distrib]
          apply expect_le_expect
          intro tape _
          split
          · exact empty
          next q _ =>
            split
            next bs hit =>
              rcases reportFrom_opening k root _ original bs hit with ⟨o,read,valid⟩ | digest
              · simp only [scanOpening,Option.bind_some,read,Option.getD_some,ite_eq_left valid]; dsimp; split <;> norm_num
              · simp [digest]; split <;> norm_num
            next => exact ih q.val
        next => exact empty
      next => exact empty

private theorem scanMissWith_bounds (A : Producer) (h : Hist Block) (tries : Stage → ℕ)
    (choose : Stage → List Bool → Equiv.Perm Block → Option Block)
    (check : Equiv.Perm Block → Equiv.Perm Block → List Bool → Option (List UInt8))
    (stages : List Stage) (p : Equiv.Perm Block) :
    let r := scanMissWith A h tries choose check stages p
    0 ≤ r ∧ r ≤ 1 := by
  induction stages generalizing p with
  | nil => exact ⟨zero_le_one,le_rfl⟩
  | cons j rest ih =>
    unfold scanMissWith
    rw [scanWith]
    dsimp only
    split
    · exact ⟨zero_le_one,le_rfl⟩
    · split
      next cp _ =>
        split
        next saved =>
          let _ : Nonempty (Completion cp.before) := ⟨⟨p,saved⟩⟩
          constructor
          · apply expect_nonneg
            intro tape _
            split
            · exact zero_le_one
            next q _ => split; exact le_rfl; exact (ih q.val).1
          · apply expect_le univ_nonempty
            intro tape _
            split
            · exact le_rfl
            next q _ => split; exact zero_le_one; exact (ih q.val).2
        next => exact ⟨zero_le_one,le_rfl⟩
      next => exact ⟨zero_le_one,le_rfl⟩

theorem scanMiss_bounds (check : Equiv.Perm Block → Equiv.Perm Block → List Bool → Option (List UInt8))
    (stages : List Stage) (p : Equiv.Perm Block) :
    let r := scanMiss k A h allowance total tries check stages p
    0 ≤ r ∧ r ≤ 1 :=
  scanMissWith_bounds A h tries
    (fun j => CheckpointStatementVisit.address j (fun a => decide (a = k.app)) k.seed allowance total) check stages p

theorem scan_schedule (A : Producer) (h : Hist Block) (tries : Stage → ℕ)
    (choose : Stage → List Bool → Equiv.Perm Block → Option Block)
    (check : Equiv.Perm Block → Equiv.Perm Block → List Bool → Option (List UInt8))
    (now : Stage → Completion h → ℝ) (last : Equiv.Perm Block → ℝ)
    (good : List Stage → Completion h → Prop) (suffix : List Stage)
    (nowPos : ∀ j p, 0 ≤ now j p) (lastPos : ∀ p, 0 ≤ last p)
    (done : ∀ p, good [] p → scanMissWith A h tries choose check suffix p.val ≤ last p.val)
    (missing : ∀ j rest (p : Completion h), good (j :: rest) p →
      (∀ x cp, choose j (A.run (answer p.val)) p.val = some x →
        (SelectedCheckpoint.inspect x A h).run (answer p.val) ≠ .found cp) → 1 ≤ now j p)
    (step : ∀ j rest (p : Completion h), good (j :: rest) p →
      ∀ x cp, choose j (A.run (answer p.val)) p.val = some x →
      (SelectedCheckpoint.inspect x A h).run (answer p.val) = .found cp →
      ∃ bad : Completion cp.before → Bool,
        (𝔼 tape, Retry.miss bad (sample (choose j) x cp (tries j) tape).1) ≤ now j p ∧
        ∀ tape q, (sample (choose j) x cp (tries j) tape).1 = some q →
          check p.val q.val ((cp.next (q.val x)).run (answer q.val)) = none → bad q = false →
          ∀ old : Agrees q.val h, good rest ⟨q.val,old⟩)
    (stages : List Stage) (p : Completion h) (ok : good stages p) :
    scanMissWith A h tries choose check (stages ++ suffix) p.val ≤ schedule choose A h tries now last stages p.val := by
  have nonneg := schedule_nonneg choose A h tries now last nowPos lastPos
  induction stages generalizing p with
  | nil => exact done p ok
  | cons j rest ih =>
    simp only [List.cons_append,scanMissWith,scanWith,schedule,dite_eq_left p.property,Subtype.coe_eta]
    unfold successful
    cases addr : choose j (A.run (answer p.val)) p.val with
    | none =>
      simp only [add_zero]
      exact missing j rest p ok (by intro x cp eq; rw [addr] at eq; cases eq)
    | some x =>
      cases found : (SelectedCheckpoint.inspect x A h).run (answer p.val) with
      | absent | previous | inverse =>
        simp only [found,add_zero]
        apply missing j rest p ok
        intro y cp eq
        rw [addr] at eq
        cases Option.some.inj eq
        rw [found]
        intro eq
        cases eq
      | found cp =>
        obtain ⟨old,_,resume⟩ := SelectedCheckpoint.inspected p.property found
        simp only [found,dite_eq_left old]
        obtain ⟨bad,price,more⟩ := step j rest p ok x cp addr found
        apply le_trans _ (add_le_add price le_rfl)
        rw [←expect_add_distrib]
        apply expect_le_expect
        intro tape _
        cases hit : (sample (choose j) x cp (tries j) tape).1 with
        | none => simp [Retry.miss]
        | some q =>
          let raw := (cp.next (q.val x)).run (answer q.val)
          let tail := schedule choose A h tries now last rest q.val
          change (match check p.val q.val raw with
            | some _ => 0
            | none => scanMissWith A h tries choose check (rest ++ suffix) q.val) ≤
              Retry.miss bad (some q) + tail
          cases output : check p.val q.val raw with
          | some bs =>
            cases b : bad q with
            | false => simpa [Retry.miss,b,tail] using nonneg rest q.val
            | true => simpa [Retry.miss,b,tail] using add_nonneg zero_le_one (nonneg rest q.val)
          | none =>
            cases b : bad q with
            | false =>
              let prev := (resume q.val q.property).2
              have next := ih ⟨q.val,prev⟩ (more tape q hit output b prev)
              simpa only [Retry.miss,b,Bool.false_eq_true,ite_false,zero_add,tail] using next
            | true =>
              simp only [Retry.miss,b,ite_true]
              exact (scanMissWith_bounds A h tries choose check _ _).2.trans (le_add_of_nonneg_right (nonneg rest q.val))

theorem scanMiss_compare (stages : List Stage) (p : Completion h) :
    let verify := fun _ _ raw => (reportFrom k root raw).run original
    let localCheck := comparableReport k root A
    let select := fun j => CheckpointStatementVisit.address j (fun a => decide (a = k.app)) k.seed allowance total
    let loss := fun j (w : Completion h) => successful (select j) (lostReport k.seed A w.val) A h (tries j) w
    scanMiss k A h allowance total tries verify stages p.val ≤
      scanMiss k A h allowance total tries localCheck stages p.val + schedule select A h tries loss (fun _ => 0) stages p.val := by
  intro verify localCheck select loss
  have pos (j w) : 0 ≤ loss j w := by
    apply successful_nonneg
    intro q
    dsimp only [lostReport]
    split
    · rfl
    · split <;> norm_num
  have tailPos := schedule_nonneg select A h tries loss (fun _ => 0) pos (fun _ => le_rfl)
  induction stages generalizing p with
  | nil => simp only [scanMiss,scanMissWith,scanWith,schedule,add_zero,le_refl]
  | cons j rest ih =>
    unfold scanMiss scanMissWith
    simp only [scanWith,schedule,dite_eq_left p.property,Subtype.coe_eta]
    dsimp only [loss,successful]
    cases addr : select j (A.run (answer p.val)) p.val with
    | none => simp only [select] at addr; simp only [addr,add_zero,le_refl]
    | some x =>
      have sel := addr
      dsimp only [select] at sel
      simp only [sel]
      cases found : (SelectedCheckpoint.inspect x A h).run (answer p.val) with
      | absent | previous | inverse => simp only [add_zero,le_refl]
      | found cp =>
        obtain ⟨old,_,resume⟩ := SelectedCheckpoint.inspected p.property found
        simp only [dite_eq_left old]
        rw [←expect_add_distrib,←expect_add_distrib]
        apply expect_le_expect
        intro tape _
        cases hit : (sample (select j) x cp (tries j) tape).1 with
        | none => simp only [Option.map_none,Option.getD_none,add_zero,le_refl]
        | some q =>
          simp only [Option.map_some,Option.getD_some]
          let raw := (cp.next (q.val x)).run (answer q.val)
          have loc := resume q.val q.property
          have lostPos : 0 ≤ lostReport k.seed A p.val q.val := by
            dsimp only [lostReport]; split; exact le_rfl; split <;> norm_num
          have later := tailPos rest q.val
          let restMiss := fun check => scanMiss k A h allowance total tries check rest q.val
          change (match verify p.val q.val raw with | some _ => 0 | none => restMiss verify) ≤
            (match localCheck p.val q.val raw with | some _ => 0 | none => restMiss localCheck) +
            (lostReport k.seed A p.val q.val + schedule select A h tries loss (fun _ => 0) rest q.val)
          cases first : verify p.val q.val raw with
          | some bytes =>
            cases localCheck p.val q.val raw with
            | some => exact add_nonneg le_rfl (add_nonneg lostPos later)
            | none => exact add_nonneg (scanMiss_bounds k A h allowance total tries localCheck rest q.val).1 (add_nonneg lostPos later)
          | none =>
            cases second : localCheck p.val q.val raw with
            | some bytes =>
              have paid := comparable_lost k root original A p.val q.val raw loc.1
                (show (localCheck p.val q.val raw).isSome = true by rw [second]; rfl) first
              simp only [paid,zero_add]
              exact (scanMiss_bounds k A h allowance total tries verify rest q.val).2.trans (le_add_of_nonneg_right later)
            | none =>
              exact (ih ⟨q.val,loc.2⟩).trans (add_le_add_right (le_add_of_nonneg_left lostPos) _)

noncomputable def originalMiss (keep : FoldClaim k.lane.types → Equiv.Perm Block → Prop) (p : Completion h) (stages : List Stage := foldStages) : ℝ × ℝ :=
  let bytes := A.run (answer p.val)
  match readFold k.seed bytes with
  | none => (0,0)
  | some ⟨l,f⟩ =>
    if eq : l = k then
      let f := eq ▸ f
      if (CheckpointOriginalVerifier.inspect k.seed bytes allowance total).run p.val = true ∧ keep f p.val then
        let miss := fun check => scanMiss k A h allowance total tries check stages p.val
        (miss (fun _ _ raw => (reportFrom k f raw).run p.val),miss (comparableReport k f A))
      else (0,0)
    else (0,0)

theorem original_miss_rate (keep : FoldClaim k.lane.types → Equiv.Perm Block → Prop)
    (ref : Completion h) (N : ℕ) (bound : A.QueryBound N) (room : h.length+N < Params.v1Modulus^5) (stages : List Stage := foldStages) :
    let scores := fun p => originalMiss k A h allowance total tries keep p stages
    let select := fun j => CheckpointStatementVisit.address j (fun a => decide (a = k.app)) k.seed allowance total
    let risk := 𝔼 p : Completion h, if Unordered h k.seed A allowance p.val ∨
      CheckpointOriginalDigest.Changed .running h k.seed A allowance p.val then (1:ℝ) else 0
    (𝔼 p : Completion h, (scores p).1) ≤ (𝔼 p : Completion h, (scores p).2) +
      (stages.map (fun j => 2*risk + 𝔼 p : Completion h,
        successful (select j) (parentCollision k.seed A p.val) A h (tries j) p)).sum := by
  intro scores select risk
  let charge := fun j (p : Completion h) => successful (select j) (lostReport k.seed A p.val) A h (tries j) p
  have pos (j p) : 0 ≤ charge j p := by
    apply successful_nonneg
    intro q
    dsimp only [lostReport]; split; rfl; split <;> norm_num
  have point (p : Completion h) : (scores p).1 ≤ (scores p).2 +
      schedule select A h tries charge (fun _ => 0) stages p.val := by
    have cost := schedule_nonneg select A h tries charge (fun _ => 0) pos (fun _ => le_rfl) stages p.val
    dsimp only [scores,originalMiss]
    split
    next => simpa only [zero_add] using cost
    next l f read =>
      split
      next eq =>
        subst l
        split
        · exact scanMiss_compare k f p.val A h allowance total tries stages p
        · simpa only [zero_add] using cost
      next => simpa only [zero_add] using cost
  apply (expect_le_expect (fun p _ => point p)).trans
  rw [expect_add_distrib]
  exact add_le_add_right (scan_lost_rate k.app k.seed A h allowance total ref tries N bound room stages) _

end

theorem comparable_found (k : KeyInput) (root f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (allowance total : ℕ) (tries : Stage → ℕ) (p : Completion h) (j : Stage) (rest : List Stage)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (acc : f.running = root.running) (saved : f.witness = root.witness) (cp : SelectedCheckpoint.Site Block (List Bool))
    (found : (SelectedCheckpoint.inspect (j.site k f p.val) A h).run (answer p.val) = .found cp) :
    let x := j.site k f p.val
    let select := CheckpointStatementVisit.address j (fun a => decide (a = k.app)) k.seed allowance total
    scanMiss k A h allowance total tries (comparableReport k root A) (j :: rest) p.val =
      𝔼 bits, match (sample select x cp (tries j) bits).1 with
        | none => (1:ℝ)
        | some q => if (outputAt k f x cp q).isSome then 0 else scanMiss k A h allowance total tries (comparableReport k root A) rest q.val := by
  intro x select
  have addr : select (A.run (answer p.val)) p.val = some x :=
    (address_iff ..).mpr ⟨k,f,read,decide_eq_true rfl,pass,rfl⟩
  change (SelectedCheckpoint.inspect x A h).run (answer p.val) = .found cp at found
  have old := (SelectedCheckpoint.inspected p.property found).1
  unfold scanMiss scanMissWith
  rw [scanWith]
  dsimp only [select] at addr
  simp only [addr,found,dite_eq_left old]
  apply expect_congr rfl
  intro bits _
  cases ret : (sample select x cp (tries j) bits).1 with
  | none => rfl
  | some q =>
    let raw := (cp.next (q.val x)).run (answer q.val)
    have equal := reportFrom_aligned k f root raw acc saved
    change (match comparableReport k root A p.val q.val raw with | some _ => (0:ℝ) | none => _) =
      if ((reportFrom k f raw).run q.val).isSome then 0 else _
    simp only [comparableReport,read,Option.bind_eq_bind,Option.bind_some,acc,saved,and_self,ite_true,equal]
    cases (reportFrom k root raw).run q.val <;> rfl

theorem comparable_final (k : KeyInput) (root f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (queries allowance total : ℕ) (tries : Stage → ℕ) (p : Completion h)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (zero : f.fresh.1 = 0) (live : (equation k f p.val).Nonzero)
    (acc : f.running = root.running) (saved : f.witness = root.witness) :
    scanMiss k A h allowance total tries (comparableReport k root A) [.final] p.val ≤
      (CheckpointFinalEvidence.original h k.seed A queries allowance total (tries .final) p).1 := by
  have upper := (scanMiss_bounds k A h allowance total tries (comparableReport k root A) [.final] p.val).2
  dsimp only [CheckpointFinalEvidence.original]
  rw [read]
  simp only [ite_eq_left (And.intro pass (And.intro zero live))]
  split
  next cp found =>
    split
    next good =>
      let x := site k f p.val
      rw [comparable_found k root f h A allowance total tries p .final [] read pass acc saved cp found]
      apply expect_le_expect
      intro bits _
      unfold terminalOutput
      let found := (Retry.search (acceptAt k x cp allowance total) (tries .final) bits).1
      change (match found with | none => (1:ℝ) | some q => if (outputAt k f x cp q).isSome then 0 else 1) ≤
        if (found.bind (outputAt k f x cp)).isNone then 1 else 0
      cases found with
      | none => exact le_rfl
      | some q =>
        change (if (outputAt k f x cp q).isSome then (0:ℝ) else 1) ≤ if (outputAt k f x cp q).isNone then 1 else 0
        cases (outputAt k f x cp q) <;> exact le_rfl
    next => exact upper
  next => exact upper

end ProtogaLattice.Exec.IVC.CheckpointScanComparison
