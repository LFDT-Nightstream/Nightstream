import ProtogaLattice.Proofs.History.Checkpoint.Replay.Scan.StageBounds
import Batteries.Tactic.OpenPrivate

/-! # Coverage and evidence in the finite checkpoint scan -/

namespace ProtogaLattice.Exec.IVC.CheckpointScanComparison
open CheckpointDeciderLine LaneCost Protocols.IVC CheckpointFullOutput CheckpointOriginalFoldTrace CheckpointOriginalInitial
  CheckpointPermutation CheckpointRoundOrder CheckpointOriginalOwner CheckpointOriginalChallenge CheckpointFinalBlock
  CheckpointTerminalStatement CheckpointFinalEvidence CheckpointStatementVisit CheckpointSelectionLaw
  AdaptiveFoldGame.Kind14History AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile RoK RoK.PermQuery Finset
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Params.v1Modulus readFold CheckpointOriginalVerifier.inspect checkDigest

open private report_checked from ProtogaLattice.Proofs.History.Checkpoint.Replay.Scan.PacketRetry
open private MissedResult finite_digest_rate ordered ordered_schedule next_packet finite_initial_mask_rate finite_stage_retry_rate
  from ProtogaLattice.Proofs.History.Checkpoint.Replay.Scan.StageBounds

section
open CheckpointFirstSumcheck CheckpointReachedPair CheckpointPhysicalReport

def packetSides : Stage → List Bool
  | .stacking | .sigma => [false,true]
  | _ => [false]

private theorem packet_entry_side (k : KeyInput) (j : Stage) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block)
    (entry : ∃ s, packetEntry k j s f p) : ∃ s ∈ packetSides j, packetEntry k j s f p := by
  obtain ⟨s,hs⟩ := entry
  cases j with
  | stacking | sigma => exact ⟨s,by cases s <;> simp [packetSides],hs⟩
  | initial | round | final => exact ⟨false,by simp [packetSides],hs⟩

noncomputable def packetScanCharge (k : KeyInput) (stage : CheckpointReachedPair.Stage k)
    (allowance : ℕ) (tries : Stage → ℕ) (j : Stage) (p : Completion ([] : Hist Block)) : ℝ :=
  let A := checkedStage k stage allowance
  let choose := packetSite j k allowance
  CheckpointStatementVisit.selected choose A [] (tries j) false p +
    ((packetSides j).map (fun s =>
      packetStageMiss k stage allowance j (packetEntry k j s) (packetProgress k j s) (tries j) p)).sum +
    successful choose (packetReplayDigest k stage p.val) A [] (tries j) p

private theorem packet_digest_nonneg (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (p q : Equiv.Perm Block) :
    0 ≤ packetReplayDigest k stage p q := by
  unfold packetReplayDigest
  split
  · split <;> norm_num
  · exact le_rfl

private theorem packet_stage_miss_nonneg (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (allowance : ℕ)
    (tries : Stage → ℕ) (j : Stage) (s : Bool) (p : Completion ([] : Hist Block)) :
    0 ≤ packetStageMiss k stage allowance j (packetEntry k j s) (packetProgress k j s) (tries j) p := by
  unfold packetStageMiss
  split
  · exact le_rfl
  · split
    · dsimp only
      split
      next cp _ =>
        apply expect_nonneg
        intro bits _
        cases (sample _ _ cp (tries j) bits).1 <;> simp only [Option.map_none,Option.getD_none,Option.map_some,Option.getD_some]
        · exact le_rfl
        · split <;> norm_num
      next => exact le_rfl
    · exact le_rfl

private theorem packet_charge_nonneg (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (allowance : ℕ)
    (tries : Stage → ℕ) (j : Stage) (p : Completion ([] : Hist Block)) : 0 ≤ packetScanCharge k stage allowance tries j p := by
  unfold packetScanCharge
  refine add_nonneg (add_nonneg (visited_nonneg _ _ _ _ false p) ?_) ?_
  · apply List.sum_nonneg
    simp only [List.mem_map]
    rintro _ ⟨s,_,rfl⟩
    exact packet_stage_miss_nonneg k stage allowance tries j s p
  · exact successful_nonneg _ _ (packet_digest_nonneg k stage p.val) _ _ _ _

private theorem packet_side_charge (j : Stage) (s : Bool) (hs : s ∈ packetSides j)
    (cost : Bool → ℝ) (pos : ∀ s, 0 ≤ cost s) :
    cost s ≤ ((packetSides j).map cost).sum := by
  cases j with
  | initial | round | final =>
    have eq : s = false := by simpa [packetSides] using hs
    simp [packetSides,eq]
  | stacking | sigma =>
    cases s
    · simpa [packetSides] using le_add_of_nonneg_right (pos true) (a := cost false)
    · simp only [packetSides,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil,add_zero]
      linarith [pos false]

set_option maxRecDepth 8192 in
private theorem packet_scan_schedule (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (root : FoldClaim k.lane.types)
    (original : Equiv.Perm Block) (allowance : ℕ) (tries : Stage → ℕ)
    (stages : List Stage) (p : Completion ([] : Hist Block))
    (ready : ordered stages = true ∧ ∃ f, (openedPacket k (stageBytes k stage p.val) allowance).run p.val = some f ∧
      f.folds < 64 ∧ f.fresh.1 = 0 ∧ Preserves k root f ∧
        ∃ s, stages.head?.any (fun j => decide (packetEntry k j s f p.val)) = true) :
    let A := checkedStage k stage allowance
    let choose := fun j => packetSite j k allowance
    let check := fun (_ _ : Equiv.Perm Block) bs => (CheckpointPending.readPacket k bs).bind fun g => (report k root g).run original
    scanMissWith A [] tries choose check stages p.val ≤
      schedule choose A [] tries (packetScanCharge k stage allowance tries) (fun _ => 0) stages p.val := by
  intro A choose check
  let good := fun stages (p : Completion ([] : Hist Block)) => ordered stages = true ∧
    ∃ f, (openedPacket k (stageBytes k stage p.val) allowance).run p.val = some f ∧
      f.folds < 64 ∧ f.fresh.1 = 0 ∧ Preserves k root f ∧
        ∃ s, stages.head?.any (fun j => decide (packetEntry k j s f p.val)) = true
  have site (j : Stage) (p : Completion ([] : Hist Block)) (f : FoldClaim k.lane.types)
      (gate : (openedPacket k (stageBytes k stage p.val) allowance).run p.val = some f) (depth : f.folds < 64) :
      choose j (A.run (answer p.val)) p.val = some (j.site k f p.val) := by
    dsimp only [choose,A]
    rw [checkedStage_value]
    simp [packetSite,gate,depth]
  have law := scan_schedule A [] tries choose check (packetScanCharge k stage allowance tries) (fun _ => 0)
    good [] (packet_charge_nonneg k stage allowance tries) (fun _ => le_rfl)
  apply (by simpa only [List.append_nil] using law)
  · intro p hp
    obtain ⟨_,f,_,_,_,_,s,none⟩ := hp
    cases none
  · intro j rest p hp missing
    obtain ⟨_,f,gate,depth,_,_,_,_⟩ := hp
    have addr := site j p f gate depth
    unfold packetScanCharge CheckpointStatementVisit.selected
    simp only [←show choose j = packetSite j k allowance from rfl,←show A = checkedStage k stage allowance from rfl,addr]
    split
    next cp found => exact (missing _ cp addr found).elim
    next =>
      simp only [Bool.false_eq_true,ite_false,add_assoc]
      apply le_add_of_nonneg_right
      apply add_nonneg
      · apply List.sum_nonneg
        simp only [List.mem_map]
        rintro _ ⟨s,_,rfl⟩
        exact packet_stage_miss_nonneg k stage allowance tries j s p
      · exact successful_nonneg _ _ (packet_digest_nonneg k stage p.val) _ _ _ _
  · intro j rest p hp x cp chosen found
    obtain ⟨order,f,gate,depth,zero,kept,entry⟩ := hp
    obtain ⟨s,hs,enter⟩ := packet_entry_side k j f p.val (by simpa using entry)
    have addr := site j p f gate depth
    have eq := Option.some.inj (chosen.symm.trans addr)
    subst x
    let bad := fun q : Completion cp.before => decide
      (MissedResult k stage allowance (packetProgress k j s) f p.val q.val ∨ packetReplayDigest k stage p.val q.val = 1)
    refine ⟨bad,?_,?_⟩
    · have one := packet_side_charge j s hs
        (fun s => packetStageMiss k stage allowance j (packetEntry k j s) (packetProgress k j s) (tries j) p)
        (fun t => packet_stage_miss_nonneg k stage allowance tries j t p)
      unfold packetScanCharge
      apply le_trans _ (add_le_add (add_le_add le_rfl one) le_rfl)
      unfold CheckpointStatementVisit.selected packetStageMiss successful
      simp only [←show choose j = packetSite j k allowance from rfl,←show A = checkedStage k stage allowance from rfl,
        chosen,found,gate,depth,zero,enter,true_and,ite_true,Bool.false_eq_true,ite_false]
      rw [←expect_add_distrib,←expect_add_distrib]
      apply expect_le_expect
      intro tape _
      cases ret : (sample (choose j) (j.site k f p.val) cp (tries j) tape).1 with
      | none => simp [Retry.miss]
      | some q =>
        simp only [Option.map_some,Option.getD_some,Retry.miss,bad]
        by_cases drift : MissedResult k stage allowance (packetProgress k j s) f p.val q.val
        · simp only [drift,ite_true,true_or,decide_true,Bool.false_eq_true,ite_false,zero_add]
          exact le_add_of_nonneg_right (packet_digest_nonneg k stage p.val q.val)
        · by_cases lost : packetReplayDigest k stage p.val q.val = 1 <;> simp [drift,lost,packet_digest_nonneg]
    · intro tape q hit empty quiet old
      have clean : ¬ (MissedResult k stage allowance (packetProgress k j s) f p.val q.val ∨ packetReplayDigest k stage p.val q.val = 1) :=
        of_decide_eq_false quiet
      obtain ⟨g,opened,ev⟩ := not_not.mp (not_or.mp clean).1
      have locate := SelectedCheckpoint.inspected p.property found
      have raw := (checkedStage_value k stage allowance q.val).symm.trans (locate.2.2 q.val q.property).1
      have replay := CheckpointStatementVisit.returned (choose j) _ cp (tries j) tape q hit
      rw [←raw] at replay
      obtain ⟨v,u,parsed,_,_,hg,_⟩ := (packet_site_iff ..).mp replay
      obtain ⟨rd,_,_,_,_⟩ := (openedPacket_iff ..).mp opened
      have same := Option.some.inj (rd.symm.trans parsed)
      subst v
      rcases ev with evidence | progress
      · dsimp only [check] at empty
        rw [←raw,rd,Option.bind_some] at empty
        have lost := (packet_report_loss k root f g original q.val kept evidence empty).1
        obtain ⟨origRead,_,_,_,_⟩ := (openedPacket_iff ..).mp gate
        exact ((not_or.mp clean).2 (by simp only [packetReplayDigest,origRead,rd,lost,ite_true])).elim
      · obtain ⟨_,_,u,computed,_⟩ := (openedPacket_iff ..).mp opened
        obtain ⟨preserved,entry⟩ := next_packet k j rest.head? s f g p.val q.val (fold_of_output k g q.val computed) progress (Bool.and_eq_true_iff.mp order).1
        exact ⟨(Bool.and_eq_true_iff.mp order).2,g,opened,hg,
          (congrArg (fun s => s.fresh) preserved.statement).trans zero,
          ⟨preserved.statement.trans kept.statement,preserved.saved.trans kept.saved⟩,entry⟩
  · exact ready

end

section
open CheckpointFirstSumcheck CheckpointOriginalInitial CheckpointReachedPair CheckpointSetupFold

noncomputable def equalWitnessMiss (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (allowance : ℕ)
    (tries : CheckpointStatementVisit.Stage → ℕ) (p : Equiv.Perm Block) : ℝ :=
  match (openedPacket k (stageBytes k stage p) allowance).run p with
  | none => 0
  | some f =>
    if f.folds < 64 ∧ f.fresh.1 = 0 then
      scanMissWith (checkedStage k stage allowance) [] tries (fun j => packetSite j k allowance)
        (fun _ _ bs => (CheckpointPending.readPacket k bs).bind fun g => (report k f g).run p) (.initial :: foldStages) p
    else 0

open AdaptiveFoldGame AdaptiveFoldGame.HistoryFoldCollision CheckpointDeployedWorld in
theorem equal_witness_scan_entry (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (f g : FoldClaim k.lane.types)
    (allowance : ℕ) (tries : CheckpointStatementVisit.Stage → ℕ) (q : Equiv.Perm Block) (u : k.lane.types.Running)
    (pending : (StageProjection.split (stateAt k stage world).2).2 = some f)
    (accepted : f.Accepted k.lane.scheme (k.app.relation (List.ofFn k.seed)))
    (fits : foldCalls k ≤ allowance) (depth : f.folds < 64)
    (replayed : evalWithAnswerFn (answers q) (compute k g) = some u)
    (opened : (k.app.relation (List.ofFn k.seed)).running (g.folds+1) u g.witness)
    (statement : fileStatement k.app (List.ofFn k.seed) g = fileStatement k.app (List.ofFn k.seed) f)
    (saved : g.witness = f.witness) (distinct : (verifierChallenges k f world).c ≠ (verifierChallenges k g q).c) :
    equalWitnessMiss k stage allowance tries world =
      scanMissWith (checkedStage k stage allowance) [] tries (fun j => packetSite j k allowance)
        (fun _ _ bs => (CheckpointPending.readPacket k bs).bind fun g => (report k f g).run world)
        (.initial :: foldStages) world := by
  have zero := (equal_witness_inner k f g q u accepted replayed opened statement saved distinct).1
  simp only [equalWitnessMiss,reached_opening k stage f allowance pending accepted fits,depth,zero,and_self,ite_true]

noncomputable def packetScanLoss (N : ℕ) (tries : CheckpointStatementVisit.Stage → ℕ) (j : CheckpointStatementVisit.Stage) : ℝ :=
  (packetSides j).length * (N/((tries j:ℝ)+1) + ((if usesSetup j then 2 else 1) * (prefixLoss N : ℝ)) +
    N*((replayLoss N : ℝ)+packetMask j N)) + (prefixLoss N : ℝ) +
    (permEscapeSum (fun i => (3*i+2)*Params.v1Modulus^12) (Fintype.card Block) 0 N : ℚ)

theorem equal_witness_scan_rate (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (queries allowance : ℕ)
    (tries : CheckpointStatementVisit.Stage → ℕ) (budget : (packetProgram k stage).QueryBound queries)
    (room : queries+allowance < Params.v1Modulus^5) :
    (𝔼 p : Completion ([] : Hist Block), equalWitnessMiss k stage allowance tries p.val) ≤
      ((.initial :: foldStages).map (packetScanLoss (queries+allowance) tries)).sum := by
  let N := queries+allowance
  let A := checkedStage k stage allowance
  let choose := fun j => packetSite j k allowance
  let stages := CheckpointStatementVisit.Stage.initial :: foldStages
  let charge := packetScanCharge k stage allowance tries
  let pos := packet_charge_nonneg k stage allowance tries
  have point (p : Completion []) : equalWitnessMiss k stage allowance tries p.val ≤
      schedule choose A [] tries charge (fun _ => 0) stages p.val := by
    have nn := schedule_nonneg choose A [] tries charge (fun _ => 0) pos (fun _ => le_rfl) stages p.val
    unfold equalWitnessMiss
    split
    next => exact nn
    next f gate =>
      split
      next good =>
        exact packet_scan_schedule k stage f p.val allowance tries stages p
          ⟨ordered_schedule,f,gate,good.1,good.2,⟨rfl,rfl⟩,false,by simp [stages,packetEntry]⟩
      next => exact nn
  have each (j : CheckpointStatementVisit.Stage) : (𝔼 p, charge j p) ≤ packetScanLoss N tries j := by
    have step := fun side => packet_stage_retry_rate k stage allowance j side queries (tries j) budget room
    have digest := packet_replay_digest_rate k stage allowance j queries (tries j) budget room
    let miss := selected (choose j) A [] (tries j) false
    let cost := fun side => packetStageMiss k stage allowance j (packetEntry k j side) (packetProgress k j side) (tries j)
    let d := fun p : Completion ([] : Hist Block) => successful (choose j) (packetReplayDigest k stage p.val) A [] (tries j) p
    let price : ℝ := N/((tries j:ℝ)+1) + ((if usesSetup j then 2 else 1)*(prefixLoss N : ℝ)) +
      N*((replayLoss N : ℝ)+packetMask j N)
    have bound (side) : (𝔼 p, miss p) + (𝔼 p, cost side p) ≤ price := by
      simpa only [Finset.expect_add_distrib] using step side
    have nn : 0 ≤ (𝔼 p, miss p) := expect_nonneg (fun p _ => visited_nonneg _ _ _ _ _ p)
    change (𝔼 p, (miss p + ((packetSides j).map (fun s => cost s p)).sum + d p)) ≤
      (packetSides j).length * price + _ + _
    rw [Finset.expect_add_distrib,Finset.expect_add_distrib,add_assoc ((packetSides j).length * price)]
    apply add_le_add _ digest
    cases j <;> simp only [packetSides,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil,add_zero,List.length_cons,
      List.length_nil,Nat.reduceAdd,Finset.expect_add_distrib] <;> norm_num <;> linarith [bound true,bound false]
  let ref : Completion ([] : Hist Block) := ⟨Equiv.refl Block,by simp [Agrees]⟩
  have rate := schedule_bound choose A [] tries charge (fun _ => 0) pos (fun _ => le_rfl)
    stages ref N (stage_calls k stage allowance queries budget) (by simpa using room) (packetScanLoss N tries) each
  exact (expect_le_expect (s := univ) (fun p _ => point p)).trans (by simpa only [Finset.expect_const_zero,add_zero] using rate)

end

section
open CheckpointFirstSumcheck CheckpointReachedPair CheckpointSetupFold

noncomputable def finitePacketMiss (k : KeyInput) (stage : CheckpointReachedPair.Stage k)
    (root : FoldClaim k.lane.types) (original : Equiv.Perm Block) (allowance slack : ℕ) (tries : Stage → ℕ) :
    List Stage → Equiv.Perm Block → ℝ
  | [], _ => 1
  | j :: rest, p => 𝔼 bits, match (finitePacketRetry j k stage allowance (tries j) slack p bits).1 with
    | none => 1
    | some q => if ((CheckpointPending.readPacket k (stageBytes k stage q)).bind
        (fun g => (report k root g).run original)).isSome then 0
      else finitePacketMiss k stage root original allowance slack tries rest q

section
variable (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (root : FoldClaim k.lane.types)
    (original : Equiv.Perm Block) (allowance slack : ℕ) (tries : Stage → ℕ)

def PacketTapes : List Stage → Type
  | [] => Unit
  | j :: rest => Retry.Tape (CheckpointFullTrial.Coin slack) (tries j) × PacketTapes rest

instance packetTapesFinite : (js : List Stage) → Fintype (PacketTapes slack tries js)
  | [] => inferInstanceAs (Fintype Unit)
  | _ :: rest => letI := packetTapesFinite rest; instFintypeProd _ _

instance packetTapesNonempty : (js : List Stage) → Nonempty (PacketTapes slack tries js)
  | [] => ⟨()⟩
  | _ :: rest => letI := packetTapesNonempty rest; inferInstanceAs (Nonempty (_ × PacketTapes slack tries rest))

noncomputable def finitePacketScan : (js : List Stage) → Equiv.Perm Block → PacketTapes slack tries js → Option (List UInt8)
  | [], _, _ => none
  | j :: rest, p, (bits, tail) => do
    let q ← (finitePacketRetry j k stage allowance (tries j) slack p bits).1
    let result := (CheckpointPending.readPacket k (stageBytes k stage q)).bind fun g => (report k root g).run original
    result.orElse fun _ => finitePacketScan rest q tail

attribute [local irreducible] finitePacketRetry stageBytes report in
theorem finite_packet_scan_miss (js : List Stage) (p : Equiv.Perm Block) :
    (𝔼 bs, if (finitePacketScan k stage root original allowance slack tries js p bs).isNone then (1:ℝ) else 0) =
      finitePacketMiss k stage root original allowance slack tries js p := by
  induction js generalizing p with
  | nil => simp [finitePacketScan,finitePacketMiss]
  | cons j rest ih =>
    rw [finitePacketMiss]
    change (𝔼 bs : _ × PacketTapes slack tries rest, _) = _
    rw [←univ_product_univ,expect_product]
    apply expect_congr rfl
    intro bits _
    cases hit : (finitePacketRetry j k stage allowance (tries j) slack p bits).1 with
    | none => simp [finitePacketScan,hit]
    | some q =>
      cases rep : (CheckpointPending.readPacket k (stageBytes k stage q)).bind (fun g => (report k root g).run original) with
      | none => simpa [finitePacketScan,hit,rep] using ih q
      | some bytes => simp [finitePacketScan,hit,rep]

attribute [local irreducible] finitePacketRetry stageBytes report in
theorem finite_packet_scan_report (js : List Stage) (p : Equiv.Perm Block) (bs : PacketTapes slack tries js)
    (bytes : List UInt8) (hit : finitePacketScan k stage root original allowance slack tries js p bs = some bytes) :
    ∃ g, (report k root g).run original = some bytes := by
  induction js generalizing p with
  | nil => contradiction
  | cons j rest ih =>
    obtain ⟨bits,tail⟩ := bs
    obtain ⟨q,_,out⟩ := Option.bind_eq_some_iff.mp hit
    cases rep : (CheckpointPending.readPacket k (stageBytes k stage q)).bind (fun g => (report k root g).run original) with
    | none =>
      rw [rep] at out
      exact ih q tail out
    | some v =>
      rw [rep] at out
      obtain ⟨g,_,found⟩ := Option.bind_eq_some_iff.mp rep
      exact ⟨g,found.trans out⟩

open CheckpointDeployedWorld CheckpointPhysicalReport in
theorem finite_packet_scan_checked (js : List Stage) (p : Equiv.Perm Block) (bs : PacketTapes slack tries js)
    (bytes : List UInt8) (hit : finitePacketScan k stage root world allowance slack tries js p bs = some bytes) :
    checkBytes k.app (List.ofFn k.seed) bytes = true := by
  obtain ⟨g,found⟩ := finite_packet_scan_report k stage root world allowance slack tries js p bs bytes hit
  exact report_checked k root g bytes found

end

private theorem finite_packet_miss_bounds (k : KeyInput) (stage : CheckpointReachedPair.Stage k)
    (root : FoldClaim k.lane.types) (original : Equiv.Perm Block) (allowance slack : ℕ) (tries : Stage → ℕ)
    (stages : List Stage) (p : Equiv.Perm Block) :
    0 ≤ finitePacketMiss k stage root original allowance slack tries stages p ∧
      finitePacketMiss k stage root original allowance slack tries stages p ≤ 1 := by
  induction stages generalizing p with
  | nil => exact ⟨zero_le_one,le_rfl⟩
  | cons j rest ih =>
    have point bits : let cost := match (finitePacketRetry j k stage allowance (tries j) slack p bits).1 with
        | none => 1
        | some q => if ((CheckpointPending.readPacket k (stageBytes k stage q)).bind
            (fun g => (report k root g).run original)).isSome then 0
          else finitePacketMiss k stage root original allowance slack tries rest q
      0 ≤ cost ∧ cost ≤ 1 := by
      dsimp only
      split
      · exact ⟨zero_le_one,le_rfl⟩
      next q _ => split; exact ⟨le_rfl,zero_le_one⟩; exact ih q
    exact ⟨expect_nonneg (fun b _ => (point b).1),expect_le univ_nonempty (fun b _ => (point b).2)⟩

private noncomputable def finitePacketCharge (k : KeyInput) (stage : CheckpointReachedPair.Stage k)
    (allowance slack : ℕ) (tries : Stage → ℕ) (j : Stage) (p : Equiv.Perm Block) : ℝ :=
  ((packetSides j).map fun s => finiteStageMiss k stage allowance j s (tries j) slack p).sum +
    𝔼 bits, ((finitePacketRetry j k stage allowance (tries j) slack p bits).1.map (packetReplayDigest k stage p)).getD 0

private theorem finite_stage_miss_nonneg (k : KeyInput) (stage : CheckpointReachedPair.Stage k)
    (allowance slack : ℕ) (tries : Stage → ℕ) (j : Stage) (s : Bool) (p : Equiv.Perm Block) :
    0 ≤ finiteStageMiss k stage allowance j s (tries j) slack p := by
  dsimp only [finiteStageMiss]
  split
  · exact le_rfl
  · split
    · apply expect_nonneg
      intro bits _
      split <;> norm_num
    · exact le_rfl

private theorem finite_packet_charge_nonneg (k : KeyInput) (stage : CheckpointReachedPair.Stage k)
    (allowance slack : ℕ) (tries : Stage → ℕ) (j : Stage) (p : Equiv.Perm Block) :
    0 ≤ finitePacketCharge k stage allowance slack tries j p := by
  refine add_nonneg (List.sum_nonneg ?_) (expect_nonneg ?_)
  · simp only [List.mem_map]
    rintro _ ⟨s,_,rfl⟩
    exact finite_stage_miss_nonneg ..
  · intro bits _
    cases (finitePacketRetry j k stage allowance (tries j) slack p bits).1
    · exact le_rfl
    · exact packet_digest_nonneg ..

private noncomputable def finitePacketSchedule (k : KeyInput) (stage : CheckpointReachedPair.Stage k)
    (allowance slack : ℕ) (tries : Stage → ℕ) : List Stage → Equiv.Perm Block → ℝ
  | [], _ => 0
  | j :: rest, p => min 1 (finitePacketCharge k stage allowance slack tries j p +
      𝔼 bits, ((finitePacketRetry j k stage allowance (tries j) slack p bits).1.map
        (finitePacketSchedule k stage allowance slack tries rest)).getD 0)

private theorem finite_packet_schedule_bounds (k : KeyInput) (stage : CheckpointReachedPair.Stage k)
    (allowance slack : ℕ) (tries : Stage → ℕ) (stages : List Stage) (p : Equiv.Perm Block) :
    0 ≤ finitePacketSchedule k stage allowance slack tries stages p ∧
      finitePacketSchedule k stage allowance slack tries stages p ≤ 1 := by
  induction stages generalizing p with
  | nil => exact ⟨le_rfl,zero_le_one⟩
  | cons j rest ih =>
    refine ⟨le_min zero_le_one (add_nonneg (finite_packet_charge_nonneg ..) (expect_nonneg ?_)),min_le_left _ _⟩
    intro bits _
    cases (finitePacketRetry j k stage allowance (tries j) slack p bits).1
    · exact le_rfl
    · exact (ih _).1

set_option maxRecDepth 8192 in
private theorem finite_packet_scan_schedule (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (root : FoldClaim k.lane.types)
    (original : Equiv.Perm Block) (allowance slack : ℕ) (tries : Stage → ℕ)
    (stages : List Stage) (p : Equiv.Perm Block)
    (ready : ordered stages = true ∧ ∃ f, (openedPacket k (stageBytes k stage p) allowance).run p = some f ∧
      f.folds < 64 ∧ f.fresh.1 = 0 ∧ Preserves k root f ∧
        ∃ s, stages.head?.any (fun j => decide (packetEntry k j s f p)) = true) :
    finitePacketMiss k stage root original allowance slack tries stages p ≤
      finitePacketSchedule k stage allowance slack tries stages p := by
  induction stages generalizing p with
  | nil =>
    obtain ⟨_,f,_,_,_,_,s,none⟩ := ready
    cases none
  | cons j rest ih =>
    obtain ⟨order,f,gate,depth,zero,kept,entry⟩ := ready
    obtain ⟨s,hs,enter⟩ := packet_entry_side k j f p (by simpa using entry)
    apply le_min (finite_packet_miss_bounds k stage root original allowance slack tries _ _).2
    have one := packet_side_charge j s hs
      (fun s => finiteStageMiss k stage allowance j s (tries j) slack p)
      (fun t => finite_stage_miss_nonneg k stage allowance slack tries j t p)
    unfold finitePacketCharge
    change _ ≤ (_ + _) + _
    apply le_trans _ (add_le_add (add_le_add one le_rfl) le_rfl)
    unfold finiteStageMiss
    simp only [gate,depth,zero,enter,true_and,ite_true]
    rw [←expect_add_distrib,←expect_add_distrib]
    apply expect_le_expect
    intro bits _
    cases returned : (finitePacketRetry j k stage allowance (tries j) slack p bits).1 with
    | none => simp
    | some q =>
      simp only [Option.some.injEq,Option.map_some,Option.getD_some]
      have tail := (finite_packet_schedule_bounds k stage allowance slack tries rest q).1
      have dig := packet_digest_nonneg k stage p q
      split
      next found => split <;> linarith
      next empty =>
        split
        next good =>
          obtain ⟨v,g,rfl,opened,result⟩ := good
          obtain ⟨rd,_,u,computed,_⟩ := (openedPacket_iff ..).mp opened
          rcases result with evidence | progress
          · have absent : (report k root g).run original = none := by
              cases report : (report k root g).run original with
              | none => rfl
              | some bytes => exact (empty (by simp [rd,report])).elim
            obtain ⟨origRead,_,_,_,_⟩ := (openedPacket_iff ..).mp gate
            have lost := (packet_report_loss k root f g original q kept evidence absent).1
            simp only [packetReplayDigest,origRead,rd,lost,ite_true,zero_add]
            exact (finite_packet_miss_bounds k stage root original allowance slack tries rest q).2.trans
              (le_add_of_nonneg_right tail)
          · obtain ⟨x,_,atQ,_,_,_⟩ := finite_packet_return j k stage allowance (tries j) slack p q bits returned
            obtain ⟨g',u',read',_,_,hg,_⟩ := (packet_site_iff ..).mp atQ
            have eq := Option.some.inj (rd.symm.trans read')
            subst g'
            obtain ⟨preserved,after⟩ := next_packet k j rest.head? s f g p q (fold_of_output k g q computed)
              progress (Bool.and_eq_true_iff.mp order).1
            have next := ih q ⟨(Bool.and_eq_true_iff.mp order).2,g,opened,hg,
              (congrArg (fun t => t.fresh) preserved.statement).trans zero,
              ⟨preserved.statement.trans kept.statement,preserved.saved.trans kept.saved⟩,after⟩
            exact next.trans (le_add_of_nonneg_left (add_nonneg le_rfl dig))
        next bad =>
          exact (finite_packet_miss_bounds k stage root original allowance slack tries rest q).2.trans (by linarith)

noncomputable def finiteEqualWitnessMiss (k : KeyInput) (stage : CheckpointReachedPair.Stage k)
    (allowance slack : ℕ) (tries : Stage → ℕ) (p : Equiv.Perm Block) : ℝ :=
  match (openedPacket k (stageBytes k stage p) allowance).run p with
  | none => 0
  | some f => if f.folds < 64 ∧ f.fresh.1 = 0 then
      finitePacketMiss k stage f p allowance slack tries (.initial :: foldStages) p else 0

open CheckpointOriginalSite CheckpointOriginalChallenge CheckpointFinalBlock AdaptiveFoldGame.HistoryFoldCollision in
theorem finite_equal_witness_entry (k : KeyInput) (stage : CheckpointReachedPair.Stage k) (f g : FoldClaim k.lane.types)
    (allowance altAllowance slack : ℕ) (tries : Stage → ℕ) (p q : Equiv.Perm Block) (bytes : List Bool)
    (original : (openedPacket k (stageBytes k stage p) allowance).run p = some f) (depth : f.folds < 64)
    (alternate : (openedPacket k bytes altAllowance).run q = some g)
    (statement : fileStatement k.app (List.ofFn k.seed) g = fileStatement k.app (List.ofFn k.seed) f)
    (saved : g.witness = f.witness)
    (distinct : CheckpointFinalEntry.decode (finalWords (p (site k f p))) ≠ CheckpointFinalEntry.decode (finalWords (q (site k g q)))) :
    finiteEqualWitnessMiss k stage allowance slack tries p = finitePacketMiss k stage f p allowance slack tries (.initial :: foldStages) p := by
  obtain ⟨_,_,_,left,valid⟩ := (openedPacket_iff ..).mp original
  obtain ⟨_,_,_,right,other⟩ := (openedPacket_iff ..).mp alternate
  have bounded := inner_bounded k f g q right other statement
  rw [saved] at bounded
  have zero := (commitments_of_bounded k f f.witness _ _ (inner_bounded k f f p left valid rfl) bounded distinct).1
  unfold finiteEqualWitnessMiss
  rw [original]
  exact ite_eq_left ⟨depth,zero⟩

set_option maxRecDepth 8192 in
theorem finite_equal_witness_scan_rate (k : KeyInput) (stage : CheckpointReachedPair.Stage k)
    (queries allowance slack : ℕ) (tries : Stage → ℕ)
    (budget : (packetProgram k stage).QueryBound queries) (room : queries+allowance < Params.v1Modulus^5) :
    let N := queries+allowance
    let maskPrice := fun j =>
      N*(1/((tries j:ℝ)+1) + (tries j)*(1/2^slack)) +
        (if usesSetup j then 2 else 1)*(prefixLoss N : ℝ) +
        N*((tries j)*((replayLoss N : ℝ) + packetMask j N + 2/2^slack))
    let digestPrice := fun j => (prefixLoss N : ℝ) +
      (permEscapeSum (fun i => (3*i+2)*Params.v1Modulus^12) (Fintype.card Block) 0 N : ℚ) + (tries j)*(1/2^slack)
    (𝔼 p : Completion ([] : Hist Block), finiteEqualWitnessMiss k stage allowance slack tries p.val) ≤
      ((.initial :: foldStages).map fun j => (packetSides j).length * maskPrice j + digestPrice j + (tries j)*(1/2^slack)).sum := by
  intro N maskPrice digestPrice
  let risk := finitePacketSchedule k stage allowance slack tries
  let price : Stage → ℝ := fun j => (packetSides j).length * maskPrice j + digestPrice j + (tries j)*(1/2^slack)
  have maskRate (j : Stage) (s : Bool) (hs : s ∈ packetSides j) :
      (𝔼 p : Completion ([] : Hist Block), finiteStageMiss k stage allowance j s (tries j) slack p.val) ≤ maskPrice j := by
    by_cases atFirst : j = .initial
    · subst j
      have eq : s = false := by simpa [packetSides] using hs
      subst s
      exact finite_stage_retry_rate k stage allowance .initial false queries (tries .initial) slack budget room
        (finite_initial_mask_rate k stage allowance false queries (tries .initial) slack budget room)
    · exact finite_fold_retry_rate k stage allowance j s atFirst queries (tries j) slack budget room
  have charge (j : Stage) : (𝔼 p : Completion ([] : Hist Block), finitePacketCharge k stage allowance slack tries j p.val) ≤
      (packetSides j).length * maskPrice j + digestPrice j := by
    unfold finitePacketCharge
    rw [expect_add_distrib]
    apply add_le_add _ (finite_digest_rate k stage allowance j queries (tries j) slack budget room)
    have each (s) (hs : s ∈ packetSides j) := maskRate j s hs
    cases j <;> simp only [packetSides,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil,add_zero,expect_add_distrib,
      List.length_cons,List.length_nil,Nat.reduceAdd,Nat.cast_one,one_mul,Nat.cast_ofNat,two_mul] at each ⊢
    all_goals first | exact each false (by simp) | exact add_le_add (each false (by simp)) (each true (by simp))
  have summed (stages : List Stage) : (𝔼 p : Completion ([] : Hist Block), risk stages p.val) ≤ (stages.map price).sum := by
    induction stages with
    | nil => simp [risk,finitePacketSchedule]
    | cons j rest ih =>
      have step := finite_packet_distribution j k stage queries allowance (tries j) slack budget room (risk rest)
        (fun p => (finite_packet_schedule_bounds k stage allowance slack tries rest p).1)
        (fun p => (finite_packet_schedule_bounds k stage allowance slack tries rest p).2)
      have expose := expect_le_expect (s := univ) fun (p : Completion ([] : Hist Block)) _ =>
        min_le_right 1 (finitePacketCharge k stage allowance slack tries j p.val +
          𝔼 bits, ((finitePacketRetry j k stage allowance (tries j) slack p.val bits).1.map (risk rest)).getD 0)
      rw [expect_add_distrib] at expose
      apply expose.trans
      simp only [List.map_cons,List.sum_cons,price]
      linarith only [charge j,step,ih]
  apply le_trans _ (summed (.initial :: foldStages))
  apply expect_le_expect
  intro p _
  unfold finiteEqualWitnessMiss
  split
  · exact (finite_packet_schedule_bounds ..).1
  next f gate =>
    split
    next yes =>
      exact finite_packet_scan_schedule k stage f p.val allowance slack tries _ p.val
        ⟨ordered_schedule,f,gate,yes.1,yes.2,⟨rfl,rfl⟩,false,by simp [packetEntry]⟩
    next => exact (finite_packet_schedule_bounds ..).1

end

end ProtogaLattice.Exec.IVC.CheckpointScanComparison
