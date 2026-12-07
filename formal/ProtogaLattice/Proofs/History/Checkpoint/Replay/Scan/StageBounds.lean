import ProtogaLattice.Proofs.History.Checkpoint.Replay.Scan.PacketRetry
import Batteries.Tactic.OpenPrivate

/-! # Stage retry bounds for the finite checkpoint scan -/

namespace ProtogaLattice.Exec.IVC.CheckpointScanComparison
open CheckpointDeciderLine LaneCost Protocols.IVC CheckpointFullOutput CheckpointOriginalFoldTrace CheckpointOriginalInitial
  CheckpointPermutation CheckpointRoundOrder CheckpointOriginalOwner CheckpointOriginalChallenge CheckpointFinalBlock
  CheckpointTerminalStatement CheckpointFinalEvidence CheckpointStatementVisit CheckpointSelectionLaw
  AdaptiveFoldGame.Kind14History AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile RoK RoK.PermQuery Finset
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Params.v1Modulus readFold CheckpointOriginalVerifier.inspect checkDigest

open private visitScore finite_visit_charge from ProtogaLattice.Proofs.History.Checkpoint.Replay.Scan.PacketRetry

section
open CheckpointFirstSumcheck CheckpointReachedPair CheckpointSetupFold CheckpointTargetCheck
  CheckpointOriginalDigest CheckpointDigestPrefix CheckpointDigestTiming CheckpointDeployedWorld CheckpointOriginalStack

private theorem escape_suffix (g : ℕ → ℕ) (M k n : ℕ) (hk : k ≤ n) :
    permEscapeSum g M k n ≤ permEscapeSum g M 0 (n+n) := by
  have shift (a b : ℕ) : permEscapeSum g M (a+b) n ≤ permEscapeSum g M a (b+n) := by
    induction b generalizing a with
    | zero => simp
    | succ b ih =>
      rw [Nat.succ_add,permEscapeSum_succ,show a+(b+1) = (a+1)+b by omega]
      exact (ih (a+1)).trans (le_add_of_nonneg_left (by positivity))
  exact (by simpa only [Nat.zero_add] using shift 0 k : permEscapeSum g M k n ≤ permEscapeSum g M 0 (k+n)).trans
    ((monotone_nat_of_le_succ (fun m => permEscapeSum_le_succ g M 0 m)) (Nat.add_le_add_right hk n))

variable (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (allowance : ℕ) (j : CheckpointStatementVisit.Stage)

abbrev StageCondition (k : KeyInput) := FoldClaim k.lane.types → Equiv.Perm Block → Prop
abbrev StageResult (k : KeyInput) := FoldClaim k.lane.types → Equiv.Perm Block → StageCondition k

private def MissedResult (progress : StageResult k) (f : FoldClaim k.lane.types) (p q : Equiv.Perm Block) : Prop :=
  ¬ ∃ g, (openedPacket k (stageBytes k stage q) allowance).run q = some g ∧ (Evidence k f g q ∨ progress f p g q)

noncomputable def packetStageMiss (enter : StageCondition k) (progress : StageResult k)
    (tries : ℕ) (p : Completion ([] : Hist Block)) : ℝ :=
  match (openedPacket k (stageBytes k stage p.val) allowance).run p.val with
  | none => 0
  | some f =>
    if f.folds < 64 ∧ f.fresh.1 = 0 ∧ enter f p.val then
      let x := j.site k f p.val
      match (SelectedCheckpoint.inspect x (checkedStage k stage allowance) []).run (answer p.val) with
      | .found cp =>
        𝔼 bits, (((sample (packetSite j k allowance) x cp tries bits).1.map
          (fun q => if MissedResult k stage allowance progress f p.val q.val then (1:ℝ) else 0)).getD 0)
      | _ => 0
    else 0

private def PrefixBad (source : DigestSource) (p : Equiv.Perm Block) : Prop :=
  ∃ (f : FoldClaim k.lane.types) (u : k.lane.types.Running) (cp : SelectedCheckpoint.Site Block (List Bool)),
    CheckpointPending.readPacket k (stageBytes k stage p) = some f ∧ (limited k f allowance).run p = some u ∧
    (SelectedCheckpoint.inspect (j.site k f p) (checkedStage k stage allowance) []).run (answer p) = .found cp ∧
    (¬ ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} cp.before ∨
      ∃ e ∈ (computation source k f).trace p ++ priorCalls j k f p, e ∉ cp.before)

noncomputable def prefixLoss (N : ℕ) : ℚ :=
  permEscapeSum (fun i => (2*i+1+roots.card)*Params.v1Modulus^12) (Fintype.card Block) 0 N +
    permEscapeSum (fun i => (i+1)*Params.v1Modulus^12) (Fintype.card Block) 0 N

private theorem prefix_rate (src : DigestSource) (queries : ℕ) (budget : (packetProgram k stage).QueryBound queries) :
    (𝔼 p : Completion ([] : Hist Block), if PrefixBad k stage allowance j src p.val then (1:ℝ) else 0) ≤
      (prefixLoss (queries+allowance) : ℝ) := by
  have rate := (Rat.cast_le (K := ℝ)).mpr (packet_selected_prefix_rate j src k stage queries allowance budget)
  rw [CheckpointPresetRetry.mass_indicator]
  unfold prefixLoss
  push_cast at rate ⊢
  simpa only [Agrees,List.not_mem_nil,false_implies,forall_const,true_and,Finset.filter_true,
    Finset.card_univ,PrefixBad] using rate

theorem finite_prefix_recording (src : DigestSource) (queries slack : ℕ) (tries : CheckpointStatementVisit.Stage → ℕ)
    (js : List CheckpointStatementVisit.Stage) (budget : (packetProgram k stage).QueryBound queries)
    (room : queries+allowance < Params.v1Modulus^5) :
    (𝔼 p : Completion ([] : Hist Block), finitePrefix k stage allowance slack tries
      (fun q => if PrefixBad k stage allowance j src q then 1 else 0) js p.val) ≤
      (prefixLoss (queries+allowance) : ℝ) + (js.map tries).sum*(1/2^slack) :=
  (finite_prefix_distribution k stage queries allowance slack tries _ (fun _ => by split <;> norm_num)
    (fun _ => by split <;> norm_num) budget room js).trans (add_le_add_left (prefix_rate k stage allowance j src queries budget) _)

noncomputable def packetReplayDigest (k : KeyInput) (stage : CheckpointReachedPair.Stage k)
    (p q : Equiv.Perm Block) : ℝ :=
  match CheckpointPending.readPacket k (stageBytes k stage p), CheckpointPending.readPacket k (stageBytes k stage q) with
  | some f,some g => if (checkDigest (CheckpointPhysicalReport.encode (.digest f.running g.running))).run q then 1 else 0
  | _,_ => 0

attribute [local irreducible] packetSite checkedStage openedPacket CheckpointPending.readPacket in
set_option maxRecDepth 8192 in
theorem packet_replay_digest_rate (queries tries : ℕ) (budget : (packetProgram k stage).QueryBound queries)
    (room : queries+allowance < Params.v1Modulus^5) :
    let A := checkedStage k stage allowance
    let choose := packetSite j k allowance
    (𝔼 p : Completion [], successful choose (packetReplayDigest k stage p.val) A [] tries p) ≤
      (prefixLoss (queries+allowance) : ℝ) +
        (permEscapeSum (fun i => (3*i+2)*Params.v1Modulus^12) (Fintype.card Block) 0 (queries+allowance) : ℚ) := by
  intro A choose
  let bad := PrefixBad k stage allowance j .running
  let recorded q := if CheckpointDigestProjection.RecordedCollision A q then (1:ℝ) else 0
  have pos (q) : 0 ≤ recorded q := by dsimp only [recorded]; split <;> norm_num
  have point (p : Completion ([] : Hist Block)) : successful choose (packetReplayDigest k stage p.val) A [] tries p ≤
      (if bad p.val then 1 else 0) + successful choose recorded A [] tries p := by
    unfold successful
    cases old : choose (A.run (answer p.val)) p.val with
    | none => simpa only [add_zero] using (show (0:ℝ) ≤ if bad p.val then 1 else 0 by split <;> norm_num)
    | some x =>
      cases found : (SelectedCheckpoint.inspect x A []).run (answer p.val) with
      | previous | inverse | absent => simp only [found,add_zero]; split <;> norm_num
      | found cp =>
        simp only [found]
        obtain ⟨agree,_,replays⟩ := SelectedCheckpoint.inspected p.property found
        let _ : Nonempty (Completion cp.before) := ⟨⟨p.val,agree⟩⟩
        rw [←Fintype.expect_const (ι := Retry.Tape (Completion cp.before) tries) (if bad p.val then (1:ℝ) else 0),←expect_add_distrib]
        apply expect_le_expect
        intro bits _
        cases hit : (sample choose x cp tries bits).1 with
        | none => simp only [Option.map_none,Option.getD_none,add_zero]; split <;> norm_num
        | some q =>
          simp only [Option.map_some,Option.getD_some]
          obtain ⟨f,u,rd,ok,_,_,addr⟩ := (packet_site_iff ..).mp old
          rw [show A.run (answer p.val) = stageBytes k stage p.val from checkedStage_value ..] at rd
          have next := CheckpointStatementVisit.returned _ _ cp tries bits q hit
          rw [←(replays q.val q.property).1] at next
          obtain ⟨g,v,rg,pass,opened,_,_⟩ := (packet_site_iff ..).mp next
          rw [show A.run (answer q.val) = stageBytes k stage q.val from checkedStage_value ..] at rg
          simp only [packetReplayDigest,rd,rg]
          split
          next collision =>
            by_cases defect : bad p.val
            · simpa only [ite_eq_left defect,le_add_iff_nonneg_right] using pos q.val
            have logged (e) (he : e ∈ (digest f.running).trace p.val) : e ∈ cp.before := by
              by_contra no
              exact defect ⟨f,u,cp,rd,ok,addr ▸ found,.inr ⟨e,List.mem_append_left _ he,no⟩⟩
            have gate : (openedPacket k (stageBytes k stage q.val) allowance).run q.val = some g := by
              rw [limited_run] at pass
              split at pass
              next fits => exact (openedPacket_iff ..).mpr ⟨rg,fits,v,pass,opened⟩
              next => cases pass
            have seen : CheckpointDigestProjection.RecordedCollision A q.val :=
              packet_digest_recorded k stage allowance f g p.val x cp found logged q gate collision
            simp only [ite_eq_right defect,recorded,ite_eq_left seen,zero_add,le_refl]
          next => exact add_nonneg (by split <;> norm_num) (pos q.val)
  have total := Finset.expect_le_expect (s := Finset.univ) (fun p _ => point p)
  rw [Finset.expect_add_distrib] at total
  exact total.trans (add_le_add (prefix_rate k stage allowance j .running queries budget)
    (packet_digest_retry_rate j k stage queries allowance tries budget room))

attribute [local irreducible] checkedStage openedPacket stageBytes packetSite finitePacketRetry in
private theorem finite_digest_rate (queries n slack : ℕ) (budget : (packetProgram k stage).QueryBound queries)
    (room : queries+allowance < Params.v1Modulus^5) :
    let N := queries+allowance
    (𝔼 p : Completion ([] : Hist Block), 𝔼 b, ((finitePacketRetry j k stage allowance n slack p.val b).1.map
      (packetReplayDigest k stage p.val)).getD 0) ≤ (prefixLoss N : ℝ) +
      (permEscapeSum (fun i => (3*i+2)*Params.v1Modulus^12) (Fintype.card Block) 0 N : ℚ) + n*(1/2^slack) := by
  intro N
  let A := checkedStage k stage allowance
  let bad := PrefixBad k stage allowance j .running
  let recorded q := if CheckpointDigestProjection.RecordedCollision A q then (1:ℝ) else 0
  have transfer := finite_packet_distribution j k stage queries allowance n slack budget room recorded
    (fun _ => by dsimp only [recorded]; split <;> norm_num) (fun _ => by dsimp only [recorded]; split <;> norm_num)
  have cap := (Rat.cast_le (K := ℝ)).mpr (CheckpointDigestProjection.recorded_collision_rate A N (stage_calls k stage allowance queries budget))
  have mass : (𝔼 q : Completion ([] : Hist Block), recorded q.val) ≤ (permEscapeSum (fun i => (3*i+2)*Params.v1Modulus^12) (Fintype.card Block) 0 N : ℚ) := by
    rw [CheckpointPresetRetry.mass_indicator]
    simp only [Agrees,List.not_mem_nil,false_implies,forall_const,true_and,Finset.filter_true,Finset.card_univ]
    push_cast at cap
    exact cap
  rw [add_assoc]
  apply le_trans _ (add_le_add (prefix_rate k stage allowance j .running queries budget) (transfer.trans (add_le_add mass le_rfl)))
  rw [←Finset.expect_add_distrib]
  apply expect_le_expect
  intro p _
  rw [←Fintype.expect_const (ι := Retry.Tape (CheckpointFullTrial.Coin slack) n) (if bad p.val then (1:ℝ) else 0),←Finset.expect_add_distrib]
  apply expect_le_expect
  intro b _
  cases hit : (finitePacketRetry j k stage allowance n slack p.val b).1 with
  | none => simp only [Option.map_none,Option.getD_none,add_zero]; split <;> norm_num
  | some q =>
    obtain ⟨x,orig,alt,cp,found,agree⟩ := finite_packet_return _ _ _ _ _ _ _ _ _ hit
    obtain ⟨f,u,rd,ok,_,_,addr⟩ := (packet_site_iff ..).mp orig
    obtain ⟨g,v,rg,pass,opened,_,_⟩ := (packet_site_iff ..).mp alt
    simp only [Option.map_some,Option.getD_some,packetReplayDigest,rd,rg]
    have pos : 0 ≤ recorded q := by dsimp only [recorded]; split <;> norm_num
    split
    next collision =>
      by_cases defect : bad p.val
      · simpa only [ite_eq_left defect] using le_add_of_nonneg_right pos (a := 1)
      have logged e (mem : e ∈ (digest f.running).trace p.val) : e ∈ cp.before :=
        Classical.byContradiction (fun no => defect ⟨f,u,cp,rd,ok,addr ▸ found,.inr ⟨e,List.mem_append_left _ mem,no⟩⟩)
      have gate : (openedPacket k (stageBytes k stage q) allowance).run q = some g := by
        rw [limited_run] at pass
        split at pass
        next fits => exact (openedPacket_iff ..).mpr ⟨rg,fits,v,pass,opened⟩
        next => cases pass
      have seen : CheckpointDigestProjection.RecordedCollision A q := packet_digest_recorded k stage allowance f g p.val x cp found logged ⟨q,agree⟩ gate collision
      simp only [ite_eq_right defect,recorded,ite_eq_left seen,zero_add,le_refl]
    next => exact add_nonneg (by split <;> norm_num) pos

noncomputable def replayLoss (N : ℕ) : ℚ :=
  permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block) 0 (N+N)

attribute [local irreducible] Evidence CheckpointFirstSumcheck.address openedPacket
  checkedStage packetProgram packetSite CheckpointPending.readPacket limited compute in
set_option maxRecDepth 8192 in
private theorem stage_retry (setup : Bool) (enter : StageCondition k) (progress : StageResult k)
    (queries tries : ℕ) (budget : (packetProgram k stage).QueryBound queries) (room : queries+allowance < Params.v1Modulus^5)
    (mask : ℝ) (mn : 0 ≤ mask)
    (step : ∀ (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) (out : k.lane.types.Running),
      evalWithAnswerFn (answers p) (compute k f) = some out →
      (k.app.relation (List.ofFn k.seed)).running (f.folds+1) out f.witness →
      f.fresh.1 = 0 → f.folds < 64 → enter f p →
      ∀ (h : Hist Block) (_ref : Completion h), ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h →
      (∀ src, (src = .running ∨ setup = true) → ∀ e ∈ (computation src k f).trace p ++ priorCalls j k f p, e ∈ h) →
      j.site k f p ∉ h.map Prod.fst → h.length ≤ queries+allowance →
      (𝔼 q : Completion h, if ∃ g, (openedPacket k (stageBytes k stage q.val) allowance).run q.val = some g ∧
        g.folds < 64 ∧ j.site k g q.val = j.site k f p ∧ ¬ Evidence k f g q.val ∧ ¬ progress f p g q.val then (1:ℝ) else 0) ≤
        (permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block) (dom h).card (queries+allowance) : ℚ) + mask) :
    let N := queries+allowance
    let choose := packetSite j k allowance
    let A := checkedStage k stage allowance
    (𝔼 p, (selected choose A [] tries false p + packetStageMiss k stage allowance j enter progress tries p)) ≤
      N/((tries:ℝ)+1) + ((if setup then 2 else 1) * (prefixLoss N : ℝ)) + N*((replayLoss N : ℝ)+mask) := by
  intro N choose A
  let cap : ℝ := (replayLoss N : ℝ) + mask
  have cap0 : 0 ≤ cap := add_nonneg (Rat.cast_nonneg.mpr (permEscapeSum_nonneg ..)) mn
  let prefixBad := PrefixBad k stage allowance j
  let defect p := prefixBad .running p ∨ setup = true ∧ prefixBad .setup p
  have work0 (p : Completion []) : 0 ≤ selected choose A [] tries true p := by
    unfold CheckpointStatementVisit.selected
    split
    · exact le_rfl
    · split <;> first | exact le_rfl | exact expect_nonneg (fun _ _ => Nat.cast_nonneg _)
  have point (p : Completion []) : packetStageMiss k stage allowance j enter progress tries p ≤
      (if defect p.val then 1 else 0) + selected choose A [] tries true p * cap := by
    have nn := mul_nonneg (work0 p) cap0
    have nonneg : 0 ≤ (if defect p.val then (1:ℝ) else 0) + selected choose A [] tries true p * cap :=
      add_nonneg (by split <;> norm_num) nn
    unfold packetStageMiss
    split
    next => exact nonneg
    next f orig =>
      split
      next good =>
        let x := j.site k f p.val
        dsimp only
        cases found : (SelectedCheckpoint.inspect x A []).run (answer p.val) with
        | previous | inverse | absent => exact nonneg
        | found cp =>
          let hit := fun q : Completion cp.before => accepts choose x cp.next cp.before q.val
          let bad := fun q : Completion cp.before => MissedResult k stage allowance progress f p.val q.val
          have loc : (SelectedCheckpoint.locate x A []).run (answer p.val) = .found cp := by
            simpa only [SelectedCheckpoint.inspect,List.map_nil,List.not_mem_nil,ite_false] using found
          obtain ⟨old,fresh,replays⟩ := SelectedCheckpoint.located x A [] p.val p.property (by simp) cp loc
          let ref : Completion cp.before := ⟨p.val,old⟩
          let _ : Nonempty (Completion cp.before) := ⟨ref⟩
          by_cases defective : defect p.val
          · rw [ite_eq_left defective]
            apply le_trans _ (le_add_of_nonneg_right nn)
            apply Finset.expect_le Finset.univ_nonempty
            intro bits _
            cases res : (sample choose x cp tries bits).1 with
            | none => exact zero_le_one
            | some q => change (if MissedResult k stage allowance progress f p.val q.val then (1:ℝ) else 0) ≤ 1; split <;> norm_num
          rw [ite_eq_right defective,zero_add]
          obtain ⟨rd,fits,out,computed,opened⟩ := (openedPacket_iff ..).mp orig
          have checked : (limited k f allowance).run p.val = some out := by rw [limited_run,ite_eq_left fits,computed]
          have healthy (src : DigestSource) (used : src = .running ∨ setup = true) : ¬prefixBad src p.val := by
            cases src with
            | running => exact fun b => defective (.inl b)
            | setup => exact fun b => defective (.inr ⟨used.resolve_left (fun e => nomatch e),b⟩)
          have unique := Classical.byContradiction (fun no => healthy .running (.inl rfl) ⟨f,out,cp,rd,checked,found,.inl no⟩)
          have logged (src) (used) (e) (he : e ∈ (computation src k f).trace p.val ++ priorCalls j k f p.val) :
              e ∈ cp.before := Classical.byContradiction (fun no => healthy src used ⟨f,out,cp,rd,checked,found,.inr ⟨e,he,no⟩⟩)
          have length := (CheckpointPresetRetry.located_cost (fun _ _ _ _ _ _ => (0:ℝ)) (fun _ _ _ _ _ _ => le_rfl)
            x A [] p cp old N (stage_calls k stage allowance queries budget) loc).1
          have sz : (dom cp.before).card ≤ N := by
            simpa [dom] using (List.toFinset_card_le (l := cp.before.map Prod.fst)).trans
              ((List.length_map ..).le.trans (by simpa using length))
          have one := step f p.val out computed opened good.2.1 good.1 good.2.2 cp.before ref unique logged fresh (by simpa using length)
          have mass : (𝔼 q : Completion cp.before, if hit q then (if bad q then (1:ℝ) else 0) else 0) ≤ cap := by
            apply le_trans _ (one.trans (add_le_add_left (Rat.cast_le.mpr (escape_suffix _ _ _ _ sz)) _))
            apply expect_le_expect
            intro q _
            split
            next matchSite =>
              split
              next drift =>
                have same := (replays q.val q.property).1
                rw [show A.run (answer q.val) = stageBytes k stage q.val from checkedStage_value ..] at same
                have atSite := of_decide_eq_true (show decide (choose ((cp.next (q.val x)).run (answer q.val)) q.val = some x) = true from matchSite)
                rw [←same] at atSite
                change packetSite j k allowance (stageBytes k stage q.val) q.val = some x at atSite
                simp only [packetSite,Option.bind_eq_bind,Option.bind_eq_some_iff] at atSite
                obtain ⟨g,gate,addr⟩ := atSite
                split at addr
                next depth =>
                  have quiet := fun good => drift ⟨g,gate,good⟩
                  split
                  · exact le_rfl
                  next no => exact (no ⟨g,gate,depth,Option.some.inj addr,fun h => quiet (.inl h),fun h => quiet (.inr h)⟩).elim
                next => cases addr
              next => split <;> norm_num
            · split <;> norm_num
          have accepted : choose (A.run (answer p.val)) p.val = some x := by
            exact (packet_site_iff ..).mpr ⟨f,out,checkedStage_value k stage allowance p.val ▸ rd,checked,opened,good.1,rfl⟩
          simp only [CheckpointStatementVisit.selected,accepted,found,ite_true]
          rw [show (𝔼 bits, ((sample choose x cp tries bits).2 : ℝ)) = Retry.calls (Retry.rejects hit) tries from Retry.cost hit tries]
          have eq := CheckpointSelectionLaw.first_score hit (fun q => if bad q then (1:ℝ) else 0) tries
          change (𝔼 bits, (((Retry.search hit tries bits).1.map (fun q => if MissedResult k stage allowance progress f p.val q.val then (1:ℝ) else 0)).getD 0)) ≤ _
          simpa only [bad,mul_comm cap] using eq.le.trans (mul_le_mul_of_nonneg_right mass
            (Retry.calls_nonneg (expect_nonneg (fun _ _ => by split <;> norm_num)) tries))
      next => exact nonneg
  have defects : (𝔼 p : Completion ([] : Hist Block), if defect p.val then (1:ℝ) else 0) ≤
      (if setup then 2 else 1)*(prefixLoss N : ℝ) := by
    cases setup
    · simpa [defect] using prefix_rate k stage allowance j .running queries budget
    · have each (p : Completion ([] : Hist Block)) : (if defect p.val then (1:ℝ) else 0) ≤
          (if prefixBad .running p.val then 1 else 0) + (if prefixBad .setup p.val then 1 else 0) := by
        dsimp only [defect]; split_ifs <;> grind
      have both := expect_le_expect (s := univ) (fun p _ => each p)
      rw [expect_add_distrib] at both
      simpa only [ite_true,two_mul] using both.trans (add_le_add (prefix_rate k stage allowance j .running queries budget) (prefix_rate k stage allowance j .setup queries budget))
  have ⟨miss,work⟩ := packet_site_retry j k stage queries allowance tries budget room
  have all := (expect_le_expect (s := univ) (fun p _ => point p))
  rw [expect_add_distrib,← expect_mul] at all
  rw [expect_add_distrib]
  linarith [mul_le_mul_of_nonneg_right work cap0]

def packetEntry (k : KeyInput) (j : CheckpointStatementVisit.Stage) (side : Bool) : StageCondition k :=
  fun f p => match j with
  | .initial => True
  | .round i => Pending k f p i.val
  | .stacking => (if side then f.proof.v1 else f.proof.v0) ≠ sideReadings k f p side
  | .sigma => candidateRow k f p side ≠ 0
  | .final => (equation k f p).Nonzero

def packetProgress (k : KeyInput) (j : CheckpointStatementVisit.Stage) (side : Bool) : StageResult k :=
  fun f p g q => match j with
  | .initial => Preserves k f g ∧ Pending k g q 0
  | .round i => RoundPrefix k f g p q i ∧ Pending k g q (i.val+1)
  | .stacking => Preserves k f g ∧ candidateRow k g q side ≠ 0
  | .sigma => Preserves k f g ∧ (equation k g q).Nonzero
  | .final => False

private def follows : CheckpointStatementVisit.Stage → Option CheckpointStatementVisit.Stage → Bool
  | .initial, some (.round j) => j.val == 0
  | .round i, some (.round j) => i.val+1 == j.val
  | .round i, some .stacking => i.val+1 == 25
  | .stacking, some .sigma | .sigma, some .final | .final, none => true
  | _, _ => false

private def ordered : List CheckpointStatementVisit.Stage → Bool
  | [] => true
  | j::rest => follows j rest.head? && ordered rest

private theorem ordered_schedule : ordered (.initial :: foldStages) = true := by decide

set_option maxRecDepth 8192 in
private theorem next_packet (k : KeyInput) (j : CheckpointStatementVisit.Stage) (next : Option CheckpointStatementVisit.Stage) (side : Bool) (f g : FoldClaim k.lane.types)
    (p q : Equiv.Perm Block) (fold : FoldChecks k g q) (go : packetProgress k j side f p g q)
    (ok : follows j next = true) :
    Preserves k f g ∧ ∃ s, next.any (fun n => decide (packetEntry k n s g q)) = true := by
  cases next with
  | none => cases j <;> simp_all [follows,packetProgress]
  | some n =>
    cases j <;> cases n <;> simp only [follows,beq_iff_eq,Bool.false_eq_true] at ok
    case initial.round i =>
      refine ⟨go.1,false,?_⟩
      simpa [packetEntry,ok] using go.2
    case round.round i n =>
      exact ⟨⟨go.1.statement.symm,go.1.saved.symm⟩,false,by simpa [packetEntry,←ok] using go.2⟩
    case round.stacking i =>
      have wrong := pending_end k g q fold (ok ▸ go.2)
      refine ⟨⟨go.1.statement.symm,go.1.saved.symm⟩,decide (g.proof.v1 ≠ sideReadings k g q true),?_⟩
      simpa only [Option.any_some,packetEntry,decide_eq_true_eq] using CheckpointTerminalStatement.discrepant_side k g q wrong
    case stacking.sigma => exact ⟨go.1,side,by simpa [packetEntry] using go.2⟩
    case sigma.final => exact ⟨go.1,false,by simpa [packetEntry] using go.2⟩

def usesSetup : CheckpointStatementVisit.Stage → Bool
  | .initial | .stacking => true
  | _ => false

noncomputable def packetMask (j : CheckpointStatementVisit.Stage) (n : ℕ) : ℝ :=
  match j with
  | .initial => 27/(Params.v1Modulus:ℝ)^2 + CheckpointInitialAverage.capLoss n
  | .round _ => CheckpointRoundUniform.rootLoss n
  | .stacking => CheckpointLambdaUniform.rootLoss n
  | .sigma => CheckpointPairRing.affineLoss n
  | .final => rootLoss n

private theorem mask_mono (j : CheckpointStatementVisit.Stage) (a b : ℕ) (ab : a ≤ b) (room : b < Params.v1Modulus^16) :
    packetMask j a ≤ packetMask j b := by
  have denom : ((Params.v1Modulus:ℝ)^16 / (Params.v1Modulus^16-a : ℕ)) ≤
      (Params.v1Modulus:ℝ)^16 / (Params.v1Modulus^16-b : ℕ) :=
    div_le_div_of_nonneg_left (by positivity) (Nat.cast_pos.mpr (Nat.sub_pos_of_lt room)) (Nat.cast_le.mpr (Nat.sub_le_sub_left ab _))
  cases j with
  | initial =>
    simp only [packetMask,CheckpointInitialAverage.capLoss]
    gcongr
  | round _ | stacking | sigma | final =>
    exact mul_le_mul_of_nonneg_left denom (by first | positivity | unfold atom; positivity)

private noncomputable def stageMask (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (allowance : ℕ)
    (j : CheckpointStatementVisit.Stage) (side : Bool)
    (x : Block) (h : Hist Block) (p q : Equiv.Perm Block) : ℝ :=
  let packet := fun w => (openedPacket k (stageBytes k stage w) allowance).run w
  match packet p with
  | none => 0
  | some f => if ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h ∧
      f.folds < 64 ∧ f.fresh.1 = 0 ∧ packetEntry k j side f p ∧ j.site k f p = x ∧
      (∀ src, (src = .running ∨ usesSetup j = true) → ∀ e ∈ (computation src k f).trace p ++ priorCalls j k f p, e ∈ h) then
      if ∃ g, packet q = some g ∧ g.folds < 64 ∧ j.site k g q = x ∧ ¬ (Evidence k f g q ∨ packetProgress k j side f p g q) then 1 else 0
    else 0

open CheckpointOriginalDigest CheckpointFullTrial in
private abbrev FiniteStageMaskBound (j : CheckpointStatementVisit.Stage) (side : Bool) : Prop :=
  ∀ (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) (out : k.lane.types.Running),
    evalWithAnswerFn (answers p) (compute k f) = some out →
    (k.app.relation (List.ofFn k.seed)).running (f.folds+1) out f.witness →
    f.fresh.1 = 0 → f.folds < 64 → packetEntry k j side f p →
    ∀ (h : Hist Block) (ref : Completion h), ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} h →
    (∀ src, (src = .running ∨ usesSetup j = true) → ∀ e ∈ (computation src k f).trace p ++ priorCalls j k f p, e ∈ h) →
    ∀ (fresh : j.site k f p ∉ h.map Prod.fst), h.length < Params.v1Modulus^16 → ∀ slack : ℕ,
    let free := unused fresh ref
    let sample := fun bits => proposal blockCodec h fresh free ref (draw blockCodec h free slack bits)
    (𝔼 bits, let q := sample bits; if ∃ g,
      (openedPacket k (stageBytes k stage q.val) allowance).run q.val = some g ∧ g.folds < 64 ∧
      j.site k g q.val = j.site k f p ∧ ¬ (Evidence k f g q.val ∨ packetProgress k j side f p g q)
      then (1:ℝ) else 0) ≤
      (𝔼 bits, @ite ℝ (PermEscapes (capEsc {Duplex.rootOf (tag k.app (List.ofFn k.seed))})
        (checkedStage k stage allowance) h (sample bits).val) (Classical.propDecidable _) 1 0) +
        (packetMask j h.length + 1/2^slack)

private theorem packet_mask_nonneg (j : CheckpointStatementVisit.Stage) (n : ℕ) : 0 ≤ packetMask j n := by
  cases j <;> dsimp [packetMask,CheckpointInitialAverage.capLoss,CheckpointRoundUniform.rootLoss,
    CheckpointLambdaUniform.rootLoss,CheckpointPairRing.affineLoss,rootLoss,atom] <;> positivity

section
open CheckpointBlockVisits RoK.PermutationVisits
open CheckpointBlockVisit (expect_partition)
private theorem original_observation_mean {α : Type} (A : Run α) (N : ℕ) (budget : A.QueryBound N)
    (score : α → Equiv.Perm Block → ℝ) (loss : ℝ) (h : History) (ref : Completion h)
    (bound : ∀ a (t : History) (_ : Completion t), h ⊆ t → t.length ≤ h.length+N →
      (𝔼 p : Completion t, score a p.val) ≤ loss) :
    (𝔼 p : Completion h, score (A.run (answer p.val)) p.val) ≤ loss := by
  induction budget generalizing h with
  | pure a n => exact bound a h ref (fun _ he => he) (by omega)
  | @query u next n _ ih =>
    let _ : Nonempty (Completion h) := ⟨ref⟩
    apply expect_partition (fun p : Completion h => answer p.val u) _ _
    intro b live
    let e := afterEquiv u h b
    apply (Fintype.expect_equiv e _ (fun q => score ((next b).run (answer q.val)) q.val) ?_).le.trans
    · apply ih b _ (e live.some)
      intro a t qt inc size
      exact bound a t qt (fun _ mem => inc (List.mem_cons_of_mem _ mem)) (by simpa [Nat.add_assoc,Nat.add_comm,Nat.add_left_comm] using size)
    · rintro ⟨p,rfl⟩; rfl

private theorem original_observation_at {α : Type} (A : Run α) (N : ℕ) (budget : A.QueryBound N)
    (x : Block) (score : α → Equiv.Perm Block → ℝ) (loss : ℝ) (h : History) (ref : Completion h)
    (bound : ∀ a old (t : History) (_ : Completion t), h ⊆ t → (x,old) ∈ t → t.length ≤ h.length+1+N →
      (𝔼 p : Completion t, score a p.val) ≤ loss) :
    (𝔼 p : Completion h, score (A.run (answer p.val)) p.val) ≤ loss := by
  let _ : Nonempty (Completion h) := ⟨ref⟩
  apply expect_partition (fun p : Completion h => answer p.val (.inl x)) _ _
  intro old live
  let e := afterEquiv (.inl x) h old
  apply (Fintype.expect_equiv e _ (fun q => score (A.run (answer q.val)) q.val) (fun _ => rfl)).le.trans
  apply original_observation_mean A N budget _ _ _ (e live.some)
  intro a t qt inc size
  exact bound a old t qt (fun _ mem => inc (List.mem_cons_of_mem _ mem)) (inc (List.mem_cons_self ..)) size

open CheckpointFullTrial CheckpointOriginalDigest CheckpointBlockVisits in
attribute [local irreducible] checkedStage openedPacket stageBytes CheckpointPending.readPacket proposal blockCodec draw in
private theorem original_packet_score (queries allowance pad : ℕ) (budget : (packetProgram k stage).QueryBound queries)
    (x : Block) (h : Hist Block) (ref : Completion h) (fresh : x ∉ h.map Prod.fst)
    (score : FoldClaim k.lane.types → Equiv.Perm Block → ℝ) (loss : ℝ) (nn : 0 ≤ loss)
    (bound : ∀ f old (t : Hist Block) (_qt : Completion t) (sub : h ⊆ t), (x,old) ∈ t →
      t.length ≤ h.length+1+(queries+allowance) →
      (𝔼 p : Completion t, 𝔼 b, score f (proposal blockCodec h fresh (unused fresh ref)
        ⟨p.val,fun e he => p.property e (sub he)⟩ (draw blockCodec h (unused fresh ref) pad b)).val) ≤ loss) :
    (𝔼 p : Completion h, match CheckpointPending.readPacket k (stageBytes k stage p.val) with
      | none => 0
      | some f => 𝔼 b, score f (proposal blockCodec h fresh (unused fresh ref) p
          (draw blockCodec h (unused fresh ref) pad b)).val) ≤ loss := by
  let value (bs : List Bool) (p : Equiv.Perm Block) : ℝ :=
    if ok : Agrees p h then match CheckpointPending.readPacket k bs with
      | none => 0
      | some f => 𝔼 b, score f (proposal blockCodec h fresh (unused fresh ref) ⟨p,ok⟩
          (draw blockCodec h (unused fresh ref) pad b)).val
    else 0
  have law := original_observation_at (checkedStage k stage allowance) _ (stage_calls k stage allowance queries budget) x value loss h ref
  apply le_trans _ (law ?_)
  · apply expect_le_expect
    intro p _
    simp only [value,dite_eq_left p.property,checkedStage_value,le_refl]
  · intro bs old t qt sub seen size
    let _ : Nonempty (Completion t) := ⟨qt⟩
    cases got : CheckpointPending.readPacket k bs with
    | none =>
      apply expect_le univ_nonempty
      intro p _
      simp only [value,dite_eq_left (show Agrees p.val h from fun e he => p.property e (sub he)),got]
      exact nn
    | some f =>
      apply le_trans _ (bound f old t qt sub seen size)
      apply expect_le_expect
      intro p _
      simp only [value,dite_eq_left (show Agrees p.val h from fun e he => p.property e (sub he)),got,le_refl]

private theorem initial_trace_loss_le (t N : ℕ) (size : t ≤ N+1+N) :
    ((12*t+42 : ℕ) : ℝ) / Fintype.card Block ≤ CheckpointInitialAverage.capLoss N := by
  let Q := Params.v1Modulus
  have pos : 0 < (Q^4-1 : ℕ) := by decide +kernel
  have denom : 2*(Q^4-1 : ℕ) ≤ Fintype.card Block := by
    rw [CheckpointLambdaUniform.block_card]
    decide +kernel
  have num : 12*t+42 ≤ 2*(36+12*N) := by omega
  rw [CheckpointInitialAverage.capLoss]
  apply (div_le_div_iff₀ (Nat.cast_pos.mpr (lt_of_lt_of_le (by omega : 0 < 2*(Q^4-1)) denom))
    (Nat.cast_pos.mpr pos)).mpr
  exact_mod_cast calc
    (12*t+42)*(Q^4-1) ≤ (2*(36+12*N))*(Q^4-1) := Nat.mul_le_mul_right _ num
    _ = (36+12*N)*(2*(Q^4-1)) := by rw [Nat.mul_assoc,Nat.mul_left_comm]
    _ ≤ (36+12*N)*Fintype.card Block := Nat.mul_le_mul_left _ denom

open CheckpointInitialWalk CheckpointFirstSumcheck CheckpointFullTrial in
attribute [local irreducible] checkedStage stageBytes proposal draw blockCodec in
private theorem original_initial_root (queries allowance pad : ℕ)
    (budget : (packetProgram k stage).QueryBound queries) (room : queries+allowance < Params.v1Modulus^5)
    (x : Block) (h : Hist Block) (ref : Completion h) (fresh : x ∉ h.map Prod.fst) (len : h.length ≤ queries+allowance) :
    let N := queries+allowance
    let stat := fun (f : FoldClaim k.lane.types) => CheckpointZeroFresh.initialScore k f ((fun i => (f.witness i).toRq),0)
    let sample := fun (p : Completion h) b => proposal blockCodec h fresh (unused fresh ref) p (draw blockCodec h (unused fresh ref) pad b)
    (𝔼 p : Completion h, match CheckpointPending.readPacket k (stageBytes k stage p.val) with
      | none => 0
      | some f => 𝔼 b, stat f (rates (sample p b).val x)) ≤
      27/(Params.v1Modulus:ℝ)^2 + CheckpointInitialAverage.capLoss N + 1/2^pad := by
  intro N stat sample
  have price0 : 0 ≤ 27/(Params.v1Modulus:ℝ)^2 + CheckpointInitialAverage.capLoss N + 1/2^pad := by
    unfold CheckpointInitialAverage.capLoss; positivity
  apply original_packet_score k stage queries allowance pad budget x h ref fresh (fun f q => stat f (rates q x)) _ price0
  intro f old t qt sub seen size
  let free := unused fresh ref
  let replay (p : Completion t) (y : Unused h) := proposal blockCodec h fresh free ⟨p.val,fun e he => p.property e (sub he)⟩ y
  let test (p : Completion t) y := stat f (rates (replay p y).val x)
  have range (rs) : 0 ≤ stat f rs ∧ stat f rs ≤ 1 := by dsimp only [stat,CheckpointZeroFresh.initialScore]; split <;> norm_num
  have uniform : (𝔼 rs, stat f rs) ≤ 27/(Params.v1Modulus:ℝ)^2 :=
    CheckpointInitialUniform.invalid_root _ _ _ _ (CheckpointZeroFresh.invalid k.app (List.ofFn k.seed) f _)
  have size' : t.length ≤ N+1+N := by omega
  have count : (dom t).card ≤ t.length := by simpa [dom] using (List.toFinset_card_le (l := t.map Prod.fst))
  have large : 2*Params.v1Modulus^5 + 6 ≤ Fintype.card Block := by rw [CheckpointLambdaUniform.block_card]; decide +kernel
  have five : 5 ≤ Fintype.card Block - (dom t).card := by dsimp only [N] at size'; omega
  have walks := proposal_six_rate h t (fun _ he => sub he) x old seen fresh free qt five (stat f)
    (fun b => (range b).1) (fun b => (range b).2)
  have paid := walks.trans (add_le_add uniform (initial_trace_loss_le t.length N size'))
  change (𝔼 y, 𝔼 p, test p y) ≤ _ at paid
  rw [Finset.expect_comm] at paid
  let _ : Nonempty (Completion t) := ⟨qt⟩
  apply le_trans _ (add_le_add paid (le_rfl (a := (1:ℝ)/2^pad)))
  rw [←Fintype.expect_const (ι := Completion t) ((1:ℝ)/2^pad),←Finset.expect_add_distrib]
  apply expect_le_expect
  intro p _
  have bias := draw_bias blockCodec h free pad (test p) (fun y => (range _).1) (fun y => (range _).2)
  exact sub_le_iff_le_add.mp (abs_le.mp bias).2 |>.trans_eq (add_comm ..)

end

private theorem escape_le_replayLoss (h : Hist Block) (N : ℕ) (len : h.length ≤ N) :
    ((permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block) (dom h).card N : ℚ) : ℝ) ≤
      (replayLoss N : ℝ) := by
  have sz : (dom h).card ≤ N := by
    simpa [dom] using (List.toFinset_card_le (l := h.map Prod.fst)).trans ((List.length_map ..).le.trans len)
  exact Rat.cast_le.mpr (escape_suffix _ _ _ _ sz)

private theorem logged_key_digest_prefix (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) (h : Hist Block)
    (pre : Hist Block) (setup : ∀ e ∈ (computation .setup k f).trace p ++ pre, e ∈ h)
    (running : ∀ e ∈ (computation .running k f).trace p ++ pre, e ∈ h) :
    ∀ e ∈ (Kind14RetryProgram.keyWords k).trace p ++ (digest f.running).trace p ++ pre, e ∈ h := by
  intro e he
  rcases List.mem_append.mp he with early | last
  · rcases List.mem_append.mp early with key | acc
    · apply setup e (List.mem_append_left _ ?_)
      simpa only [Kind14RetryProgram.keyWords,RoK.OracleComp.trace_map,computation,CheckpointDigestPrefix.root,CheckpointDigestPrefix.words] using key
    · exact running e (List.mem_append_left _ acc)
  · exact running e (List.mem_append_right _ last)

private theorem logged_initial_input (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) (h : Hist Block)
    (logged : ∀ src, (src = .running ∨ usesSetup .initial = true) →
      ∀ e ∈ (computation src k f).trace p ++ priorCalls .initial k f p, e ∈ h) :
    ∀ e ∈ (CheckpointOriginalInitial.selectInput k f).trace p, e ∈ h := by
  simpa only [CheckpointOriginalInitial.selectInput,RoK.OracleComp.bind_eq,RoK.OracleComp.trace_bind,
    RoK.OracleComp.trace_map,List.append_assoc,priorCalls,initialCalls,statementOps] using
    logged_key_digest_prefix k f p h _ (logged .setup (.inr rfl)) (logged .running (.inl rfl))

open CheckpointFullTrial CheckpointOriginalDigest in
attribute [local irreducible] checkedStage openedPacket stageBytes packetSite proposal draw blockCodec Stage.site in
private theorem finite_stage_mask_rate (side : Bool) (queries n slack : ℕ)
    (budget : (packetProgram k stage).QueryBound queries) (room : queries+allowance < Params.v1Modulus^5)
    (localRate : FiniteStageMaskBound k stage allowance j side) :
    let N := queries+allowance
    (𝔼 p : Completion ([] : Hist Block), 𝔼 bits, ((finitePacketRetry j k stage allowance n slack p.val bits).1.map
      (fun q => visitScore j k stage allowance (stageMask k stage allowance j side) p.val q)).getD 0) ≤
      N*(n*((replayLoss N : ℝ) + packetMask j N + 2/2^slack)) := by
  intro N
  have rate0 : 0 ≤ (replayLoss N : ℝ) + packetMask j N + 2/2^slack :=
    add_nonneg (add_nonneg (Rat.cast_nonneg.mpr (permEscapeSum_nonneg ..)) (packet_mask_nonneg ..)) (by positivity)
  have pos : ∀ x h p q, 0 ≤ stageMask k stage allowance j side x h p q := by
    intro x h p q
    dsimp only [stageMask]
    split <;> repeat' first | split | exact le_rfl | exact zero_le_one
  apply finite_visit_charge _ _ _ _ _ _ _ budget room _ pos _ rate0
  intro x h ref fresh len
  let _ : Nonempty (Completion h) := ⟨ref⟩
  let free := unused fresh ref
  let sample (p : Completion h) := fun bits => proposal blockCodec h fresh free p (draw blockCodec h free (padding h slack) bits)
  let risk (q : Completion h) := @ite ℝ (PermEscapes (capEsc {Duplex.rootOf (tag k.app (List.ofFn k.seed))})
    (checkedStage k stage allowance) h q.val) (Classical.propDecidable _) 1 0
  have riskPos (q : Completion h) : 0 ≤ risk q := by dsimp only [risk]; split <;> norm_num
  have bias := proposal_bias blockCodec h fresh ref (padding h slack) risk riskPos (fun q => by dsimp only [risk]; split <;> norm_num)
  have cap := CheckpointSelectedSigma.capacity_mean k h ref _ _ (stage_calls k stage allowance queries budget)
  change (𝔼 q, risk q) ≤ _ at cap
  let residual := packetMask j h.length + 1/(2:ℝ)^padding h slack
  have nn : 0 ≤ residual := add_nonneg (packet_mask_nonneg ..) (by positivity)
  have small : N < Params.v1Modulus^16 := room.trans_le (by decide +kernel : Params.v1Modulus^5 ≤ Params.v1Modulus^16)
  apply le_trans (b := (𝔼 p : Completion h, ((𝔼 bits, risk (sample p bits)) + residual)))
  · apply expect_le_expect
    intro p _
    have off : 0 ≤ (𝔼 bits, risk (sample p bits)) + residual :=
      add_nonneg (expect_nonneg fun _ _ => riskPos _) nn
    dsimp only [stageMask]
    split
    next got => simpa only [got,Finset.expect_const_zero] using off
    next f got =>
      split
      next ok =>
        obtain ⟨unique,depth,zero,enter,rfl,logged⟩ := ok
        obtain ⟨_,_,u,out,valid⟩ := (openedPacket_iff ..).mp got
        exact localRate f p.val u out valid zero depth enter h p unique logged fresh (len.trans_lt small) (padding h slack)
      next no => simpa only [no,ite_false,Finset.expect_const_zero] using off
  · rw [expect_add_distrib,Fintype.expect_const]
    dsimp only at bias
    have escape := escape_le_replayLoss h N len
    have root := mask_mono j _ _ len small
    have pad := CheckpointFullTrial.bias h slack
    dsimp only [sample,residual]
    rw [show (2:ℝ)/2^slack = 1/2^slack + 1/2^slack by ring]
    linarith only [(abs_le.mp bias).2,cap,escape,root,pad]

open CheckpointFullTrial CheckpointOriginalDigest CheckpointInitialWalk in
attribute [local irreducible] checkedStage openedPacket stageBytes packetSite proposal draw blockCodec Stage.site in
private theorem finite_initial_mask_rate (side : Bool) (queries n slack : ℕ)
    (budget : (packetProgram k stage).QueryBound queries) (room : queries+allowance < Params.v1Modulus^5) :
    let N := queries+allowance
    (𝔼 p : Completion ([] : Hist Block), 𝔼 bits, ((finitePacketRetry .initial k stage allowance n slack p.val bits).1.map
      (fun q => visitScore .initial k stage allowance (stageMask k stage allowance .initial side) p.val q)).getD 0) ≤
      N*(n*((replayLoss N : ℝ) + packetMask .initial N + 2/2^slack)) := by
  intro N
  have rate0 : 0 ≤ (replayLoss N : ℝ) + packetMask .initial N + 2/2^slack :=
    add_nonneg (add_nonneg (Rat.cast_nonneg.mpr (permEscapeSum_nonneg ..)) (packet_mask_nonneg ..)) (by positivity)
  have pos : ∀ x h p q, 0 ≤ stageMask k stage allowance .initial side x h p q := by
    intro x h p q
    dsimp only [stageMask]
    split <;> repeat' first | split | exact le_rfl | exact zero_le_one
  apply finite_visit_charge _ _ _ _ _ _ _ budget room _ pos _ rate0
  intro x h ref fresh len
  let _ : Nonempty (Completion h) := ⟨ref⟩
  let free := unused fresh ref
  let sample (p : Completion h) := fun bits => proposal blockCodec h fresh free p (draw blockCodec h free (padding h slack) bits)
  let risk (q : Completion h) := @ite ℝ (PermEscapes (capEsc {Duplex.rootOf (tag k.app (List.ofFn k.seed))})
    (checkedStage k stage allowance) h q.val) (Classical.propDecidable _) 1 0
  let raw (p : Completion h) (q : Completion h) :=
    match CheckpointPending.readPacket k (stageBytes k stage p.val) with
    | none => 0
    | some f => CheckpointZeroFresh.initialScore k f ((fun i => (f.witness i).toRq),0) (rates q.val x)
  have riskPos (q : Completion h) : 0 ≤ risk q := by dsimp only [risk]; split <;> norm_num
  have rawPos (p q : Completion h) : 0 ≤ raw p q := by
    unfold raw
    split
    · exact le_rfl
    · dsimp only [CheckpointZeroFresh.initialScore]; split <;> norm_num
  have bias := proposal_bias blockCodec h fresh ref (padding h slack) risk riskPos (fun q => by dsimp only [risk]; split <;> norm_num)
  have cap := CheckpointSelectedSigma.capacity_mean k h ref _ _ (stage_calls k stage allowance queries budget)
  change (𝔼 q, risk q) ≤ _ at cap
  have root := original_initial_root k stage queries allowance (padding h slack) budget room x h ref fresh len
  apply le_trans (b := (𝔼 p : Completion h, 𝔼 bits, (risk (sample p bits) + raw p (sample p bits))))
  · apply expect_le_expect
    intro p _
    apply expect_le_expect
    intro bits _
    have nonneg := add_nonneg (riskPos (sample p bits)) (rawPos p (sample p bits))
    dsimp only [stageMask]
    split
    next => exact nonneg
    next f got =>
      split
      next good =>
        obtain ⟨unique,depth,zero,_,atX,logged⟩ := good
        obtain ⟨rd,_,u,computed,opened⟩ := (openedPacket_iff ..).mp got
        have trace := logged_initial_input k f p.val h logged
        have miss := initial_miss_le k stage f p.val computed opened zero depth h unique trace allowance (sample p bits)
        simp only [CheckpointStatementVisit.Stage.site] at atX
        dsimp only [raw,risk] at *
        rw [atX] at miss
        rw [rd]
        apply le_trans _ miss
        split
        next hit =>
          obtain ⟨g,gate,hg,addr,quiet⟩ := hit
          simp only [CheckpointStatementVisit.Stage.site] at addr
          obtain ⟨parsed,fits,v,out,valid⟩ := (openedPacket_iff ..).mp gate
          rw [ite_eq_left (show ∃ g u, _ from ⟨g,v,parsed,hg,by rw [limited_run,ite_eq_left fits,out],addr,valid,
            Bool.eq_false_iff.mpr (fun yes => quiet (.inl (.inr yes))),fun yes => quiet (.inl (.inl yes)),(not_or.mp quiet).2⟩)]
        next =>
          split <;> norm_num
      next => exact nonneg
  · simp only [expect_add_distrib]
    have masked : (𝔼 p : Completion h, 𝔼 bits, raw p (sample p bits)) ≤
        27/(Params.v1Modulus:ℝ)^2 + CheckpointInitialAverage.capLoss N + 1/2^padding h slack := by
      apply le_trans _ root
      apply expect_le_expect
      intro p _
      unfold raw
      split
      next _ => simp only [Finset.expect_const_zero,le_refl]
      next f _ => exact le_rfl
    dsimp only at bias
    have escape := escape_le_replayLoss h N len
    have pad := CheckpointFullTrial.bias h slack
    dsimp only [sample]
    rw [packetMask,show (2:ℝ)/2^slack = 1/2^slack + 1/2^slack by ring]
    linarith only [(abs_le.mp bias).2,cap,escape,masked,pad]

noncomputable def finiteStageMiss (side : Bool) (n slack : ℕ) (p : Equiv.Perm Block) : ℝ :=
  let packet := fun w => (openedPacket k (stageBytes k stage w) allowance).run w
  match packet p with
  | none => 0
  | some f => if f.folds < 64 ∧ f.fresh.1 = 0 ∧ packetEntry k j side f p then
      𝔼 bits, if ∃ q g, (finitePacketRetry j k stage allowance n slack p bits).1 = some q ∧
          packet q = some g ∧ (Evidence k f g q ∨ packetProgress k j side f p g q) then (0:ℝ) else 1
    else 0

open CheckpointNestedBlock in
attribute [local irreducible] checkedStage openedPacket stageBytes equation site finitePacketRetry in
private theorem finite_stage_retry_rate (side : Bool) (queries n slack : ℕ) (budget : (packetProgram k stage).QueryBound queries)
    (room : queries+allowance < Params.v1Modulus^5)
    (maskRate :
      (𝔼 p : Completion ([] : Hist Block), 𝔼 bits, ((finitePacketRetry j k stage allowance n slack p.val bits).1.map
        (fun q => visitScore j k stage allowance (stageMask k stage allowance j side) p.val q)).getD 0) ≤
        (queries+allowance : ℕ)*(n*((replayLoss (queries+allowance) : ℝ) + packetMask j (queries+allowance) + 2/2^slack))) :
    let N := queries+allowance
    (𝔼 p : Completion ([] : Hist Block), finiteStageMiss k stage allowance j side n slack p.val) ≤
      N*(1/((n:ℝ)+1) + n*(1/2^slack)) + (if usesSetup j then 2 else 1)*(prefixLoss N : ℝ) +
      N*(n*((replayLoss N : ℝ) + packetMask j N + 2/2^slack)) := by
  intro N
  let score := visitScore j k stage allowance (stageMask k stage allowance j side)
  let retry := finitePacketRetry j k stage allowance n slack
  let bad := fun p => PrefixBad k stage allowance j .running p ∨ (usesSetup j = true ∧ PrefixBad k stage allowance j .setup p)
  let choose := packetSite j k allowance
  have mask0 p q : 0 ≤ score p q := by
    dsimp only [score,visitScore]
    split <;> try exact le_rfl
    split <;> try exact le_rfl
    dsimp only [stageMask]
    split <;> repeat' first | split | exact le_rfl | exact zero_le_one
  have rate := finite_packet_retry_rate j k stage queries allowance n slack budget room false
  simp only [Bool.false_eq_true,ite_false,checkedStage_value] at rate
  have defects : (𝔼 p : Completion ([] : Hist Block), if bad p.val then (1:ℝ) else 0) ≤
      (if usesSetup j then 2 else 1)*(prefixLoss N : ℝ) := by
    by_cases use : usesSetup j = true
    · have each (p : Completion ([] : Hist Block)) : (if bad p.val then (1:ℝ) else 0) ≤
          (if PrefixBad k stage allowance j .running p.val then 1 else 0) +
          (if PrefixBad k stage allowance j .setup p.val then 1 else 0) := by
        dsimp only [bad]; split_ifs <;> grind
      have both := expect_le_expect (s := univ) (fun p _ => each p)
      rw [expect_add_distrib] at both
      simpa only [use,ite_true,two_mul] using both.trans (add_le_add (prefix_rate k stage allowance j .running queries budget)
        (prefix_rate k stage allowance j .setup queries budget))
    · simpa [bad,use] using prefix_rate k stage allowance j .running queries budget
  apply le_trans _ (add_le_add (add_le_add rate defects)
    maskRate)
  rw [←Finset.expect_add_distrib,←Finset.expect_add_distrib]
  apply expect_le_expect
  intro p _
  let cost := fun b => win (choose (stageBytes k stage p.val) p.val) - win (retry p.val b).1
  let mask := fun b => ((retry p.val b).1.map (score p.val)).getD 0
  change _ ≤ (𝔼 b, cost b) + (if bad p.val then 1 else 0) + (𝔼 b, mask b)
  rw [←Fintype.expect_const (ι := Retry.Tape (CheckpointFullTrial.Coin slack) n) (if bad p.val then (1:ℝ) else 0),
    ←Finset.expect_add_distrib,←Finset.expect_add_distrib]
  have nn b : 0 ≤ cost b + (if bad p.val then 1 else 0) + mask b := by
    have hc : 0 ≤ cost b := by
      dsimp only [cost]
      cases h : (retry p.val b).1 with
      | none => simp [win]; split <;> norm_num
      | some q =>
        obtain ⟨x,yes,_⟩ := finite_packet_return _ _ _ _ _ _ _ _ _ h
        simp [choose,yes,win]
    have hm : 0 ≤ mask b := by dsimp only [mask]; cases (retry p.val b).1 <;> first | exact le_rfl | exact mask0 ..
    exact add_nonneg (add_nonneg hc (by split <;> norm_num)) hm
  dsimp only [finiteStageMiss]
  split
  next => exact expect_nonneg fun b _ => nn b
  next f gate =>
    split
    next active =>
      apply expect_le_expect
      intro b _
      split
      next => exact nn b
      next miss =>
        obtain ⟨depth,zero,nz⟩ := active
        let x := j.site k f p.val
        have orig : choose (stageBytes k stage p.val) p.val = some x := by simp only [choose,packetSite,gate,Option.bind_eq_bind,Option.bind_some,depth,ite_true]; rfl
        dsimp only [cost,mask]
        cases hit : (retry p.val b).1 with
        | none => simp [orig,win]; split <;> norm_num
        | some q =>
          simp only [orig,win,Option.isSome_some,ite_true,sub_self,zero_add,Option.map_some,Option.getD_some]
          by_cases defect : bad p.val
          · simpa only [ite_eq_left defect] using le_add_of_nonneg_right (mask0 p.val q) (a := 1)
          rw [ite_eq_right defect,zero_add]
          obtain ⟨y,sel,alt,cp,found,_⟩ := finite_packet_return _ _ _ _ _ _ _ _ _ hit
          change choose _ _ = some y at sel
          obtain rfl := Option.some.inj (sel.symm.trans orig)
          obtain ⟨rd,cap,u,out,_⟩ := (openedPacket_iff ..).mp gate
          have checked : (limited k f allowance).run p.val = some u := by rw [limited_run,ite_eq_left cap,out]
          have unique := Classical.byContradiction (fun no => defect (.inl ⟨f,u,cp,rd,checked,found,.inl no⟩))
          have logged src (used : src = .running ∨ usesSetup j = true) e
              (mem : e ∈ (computation src k f).trace p.val ++ priorCalls j k f p.val) : e ∈ cp.before := by
            by_contra no
            have fail : PrefixBad k stage allowance j src p.val := ⟨f,u,cp,rd,checked,found,.inr ⟨e,mem,no⟩⟩
            cases src with
            | running => exact defect (.inl fail)
            | setup => exact defect (.inr ⟨used.resolve_left (by intro h; cases h),fail⟩)
          obtain ⟨g,opened,located⟩ := Option.bind_eq_some_iff.mp alt
          change (if g.folds < 64 then some (j.site k g q) else none) = some x at located
          by_cases gd : g.folds < 64
          · rw [ite_eq_left gd] at located
            have no := fun ev => miss ⟨q,g,hit,opened,ev⟩
            dsimp only [score]
            simp only [visitScore,checkedStage_value,show packetSite j k allowance = choose from rfl,orig,found,
              stageMask,gate]
            rw [ite_eq_left ⟨unique,depth,zero,nz,rfl,logged⟩,ite_eq_left ⟨g,opened,gd,Option.some.inj located,no⟩]
          · rw [ite_eq_right gd] at located
            cases located
    next => exact expect_nonneg fun b _ => nn b


noncomputable def finiteFinalMiss (n slack : ℕ) (p : Equiv.Perm Block) : ℝ :=
  finiteStageMiss k stage allowance .final false n slack p

private theorem indicator_mono {α : Type} [Fintype α] {a b : α → Prop} [DecidablePred a] [DecidablePred b]
    (inc : ∀ q, a q → b q) : (𝔼 q, if a q then (1:ℝ) else 0) ≤ (𝔼 q, if b q then (1:ℝ) else 0) := by
  apply expect_le_expect
  intro q _
  by_cases h : a q
  · simp only [ite_eq_left h,ite_eq_left (inc q h),le_refl]
  · rw [ite_eq_right h]; split <;> norm_num

attribute [local irreducible] checkedStage stageBytes openedPacket CheckpointFullOutput.proposal CheckpointFullOutput.draw in
private theorem finite_fold_mask (side : Bool) (afterInitial : j ≠ .initial) : FiniteStageMaskBound k stage allowance j side := by
  intro f p out computed opened zero depth enter h ref unique logged fresh room slack
  have running := logged .running (.inl rfl)
  cases j with
  | initial => exact (afterInitial rfl).elim
  | round i =>
    have bound := finite_packet_round k stage f p computed opened zero depth i enter h ref unique running fresh room allowance slack
    apply le_trans (indicator_mono _) bound
    rintro b ⟨g,gate,d,addr,miss⟩
    exact ⟨g,gate,d,addr,(not_or.mp miss).1,(not_or.mp miss).2⟩
  | stacking =>
    have setup := logged .setup (.inr rfl)
    have trace := logged_key_digest_prefix k f p h _ setup running
    have bound := finite_packet_stacking k stage f p computed opened zero depth side enter h ref unique trace fresh room allowance slack
    apply le_trans (indicator_mono _) bound
    rintro b ⟨g,gate,d,addr,miss⟩
    obtain ⟨quiet,stalled⟩ := not_or.mp miss
    exact ⟨g,gate,d,addr,Bool.eq_false_iff.mpr (fun r => quiet (.inr r)),fun r => quiet (.inl r),stalled⟩
  | sigma =>
    have bound := finite_packet_sigma k stage f p computed opened zero depth side enter h ref unique running fresh room allowance slack
    apply le_trans (indicator_mono _) bound
    rintro b ⟨g,gate,d,addr,miss⟩
    exact ⟨g,gate,d,addr,(not_or.mp miss).1,(not_or.mp miss).2⟩
  | final =>
    have bound := finite_packet_final k stage f p computed opened zero depth enter h ref unique running fresh room allowance slack
    apply le_trans (indicator_mono _) bound
    rintro b ⟨g,gate,d,addr,miss⟩
    exact ⟨g,gate,d,addr,(not_or.mp miss).1⟩

theorem finite_fold_retry_rate (side : Bool) (afterInitial : j ≠ .initial) (queries n slack : ℕ)
    (budget : (packetProgram k stage).QueryBound queries) (room : queries+allowance < Params.v1Modulus^5) :
    let N := queries+allowance
    (𝔼 p : Completion ([] : Hist Block), finiteStageMiss k stage allowance j side n slack p.val) ≤
      N*(1/((n:ℝ)+1) + n*(1/2^slack)) + (if usesSetup j then 2 else 1)*(prefixLoss N : ℝ) +
      N*(n*((replayLoss N : ℝ) + packetMask j N + 2/2^slack)) :=
  finite_stage_retry_rate k stage allowance j side queries n slack budget room
    (finite_stage_mask_rate k stage allowance j side queries n slack budget room
      (finite_fold_mask k stage allowance j side afterInitial))

theorem finite_final_retry_rate (queries n slack : ℕ) (budget : (packetProgram k stage).QueryBound queries)
    (room : queries+allowance < Params.v1Modulus^5) :
    let N := queries+allowance
    (𝔼 p : Completion ([] : Hist Block), finiteFinalMiss k stage allowance n slack p.val) ≤
      N*(1/((n:ℝ)+1) + n*(1/2^slack)) + (prefixLoss N : ℝ) +
      N*(n*((replayLoss N : ℝ) + rootLoss N + 2/2^slack)) := by
  simpa only [finiteFinalMiss,usesSetup,ite_false,Bool.false_eq_true,one_mul,packetMask] using
    finite_fold_retry_rate k stage allowance .final false (fun h => nomatch h) queries n slack budget room

set_option maxRecDepth 8192 in
attribute [local irreducible] CheckpointFirstSumcheck.address CheckpointOriginalStack.stackingState candidateRow
  sigmaSite equation packetSite checkedStage compute limited openedPacket in
theorem packet_stage_retry_rate (side : Bool) (queries tries : ℕ) (budget : (packetProgram k stage).QueryBound queries)
    (room : queries+allowance < Params.v1Modulus^5) :
    let N := queries+allowance
    let choose := packetSite j k allowance
    let A := checkedStage k stage allowance
    (𝔼 p, (selected choose A [] tries false p + packetStageMiss k stage allowance j (packetEntry k j side) (packetProgress k j side) tries p)) ≤
      N/((tries:ℝ)+1) + ((if usesSetup j then 2 else 1) * (prefixLoss N : ℝ)) +
      N*((replayLoss N : ℝ)+packetMask j N) := by
  let N := queries+allowance
  have fits : N < Params.v1Modulus^16 := room.trans_le (by decide +kernel : Params.v1Modulus^5 ≤ Params.v1Modulus^16)
  apply stage_retry k stage allowance j (usesSetup j) (packetEntry k j side) (packetProgress k j side) queries tries budget room (packetMask j N)
  · exact packet_mask_nonneg j N
  intro f p out computed opened zero depth enter h ref unique logged fresh len
  apply le_trans _ (add_le_add_right (mask_mono j h.length N len fits) _)
  have loggedRunning := logged .running (.inl rfl)
  have roomH := len.trans_lt fits
  cases j with
  | initial =>
    have trace := logged_initial_input k f p h logged
    have size : h.length+6 ≤ Params.v1Modulus^12 := by
      have eq : Params.v1Modulus^5+6 ≤ Params.v1Modulus^12 := by decide +kernel
      omega
    have rate := packet_initial_evidence k stage f p computed opened zero depth h ref unique trace fresh size queries allowance budget
    apply le_trans (indicator_mono _) rate
    rintro q ⟨g,gate,hg,addr,quiet,fail⟩
    obtain ⟨rd,small,u,run,valid⟩ := (openedPacket_iff ..).mp gate
    exact ⟨g,u,rd,hg,by rw [limited_run,ite_eq_left small,run],addr,valid,
      Bool.eq_false_iff.mpr (fun d => quiet (.inr d)),fun b => quiet (.inl b),fail⟩
  | round i =>
    apply le_trans (indicator_mono _) (packet_round_advance k stage f p computed opened zero depth i enter h ref unique loggedRunning fresh roomH queries allowance budget)
    exact fun _ h => h
  | stacking =>
    have setup := logged .setup (.inr rfl)
    have trace := logged_key_digest_prefix k f p h _ setup loggedRunning
    have rate := packet_stacking_evidence k stage f p computed opened zero depth side enter h ref unique trace fresh roomH queries allowance budget
    apply le_trans (indicator_mono _) rate
    rintro q ⟨g,gate,hg,addr,quiet,fail⟩
    exact ⟨g,gate,hg,addr,Bool.eq_false_iff.mpr (fun d => quiet (.inr d)),fun b => quiet (.inl b),fail⟩
  | sigma =>
    apply le_trans (indicator_mono _) (packet_sigma_evidence k stage f p computed opened zero depth side enter h ref unique loggedRunning fresh roomH queries allowance budget)
    exact fun _ h => h
  | final =>
    apply le_trans (indicator_mono _) (packet_final_evidence k stage f p computed opened zero depth enter h ref unique loggedRunning fresh roomH queries allowance budget)
    rintro q ⟨g,gate,hg,addr,quiet,_⟩
    exact ⟨g,gate,hg,addr,quiet⟩

end

end ProtogaLattice.Exec.IVC.CheckpointScanComparison
