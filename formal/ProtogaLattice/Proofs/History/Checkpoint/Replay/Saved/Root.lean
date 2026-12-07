import ProtogaLattice.Proofs.History.Checkpoint.Replay.Parent.Target

/-! # Checking the root output hash on the same saved frame -/

namespace ProtogaLattice.Exec.IVC.CheckpointSavedRoot
open Protocols.IVC LaneCost AdaptiveFoldGame CheckpointHistoryReplay CheckpointSavedOpening
  CheckpointPermutation CheckpointParentTarget CheckpointBlockWork CheckpointReachedPair
  HistoryAdaptiveFork.ChosenFile CheckpointSavedPair OracleComp OracleSpec
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
local notation "Root" => Claim k.lane.types k.lane.types.RunningWitness
local notation "M" => fun p => mixedAnswers (CheckpointBlockLeaf.leafOracle k.app seed p) p

def check (root : Root) : Bool :=
  match root.proof with
  | none => true
  | some f => decide ((fun j => f.fresh.2 (Fin.natAdd k.lane.dk.cs.w j)) = k.lane.stateHash ⟨k.lane.ppElems,root.steps,root.z0,root.zn,f.running⟩)

theorem accepted (root : Root) (ok : clearAccepts k.app seed root) : check k root = true := by
  have acc := (k.lane.verifyAccepts root.steps root.z0 root.zn root.proof).mp ok
  unfold check
  cases pf : root.proof with
  | none => rfl
  | some f =>
    simp only [Scheme.Accepts,pf] at acc
    apply decide_eq_true
    simpa only [LaneIVC.scheme,LaneIVC.schemeWithEquality] using acc.2.1

theorem linked (root : Root) (ok : check k root = true) : PendingHash k (InitialHistoryRecord.record ⟨k,root⟩).2 := by
  intro i z0 zi ws f eq
  change Pending.start k.lane.scheme (fun _ _ w => w) root = _ at eq
  unfold Pending.start at eq
  cases h : root.proof with
  | none => rw [h] at eq; cases eq
  | some pr =>
    rw [h] at eq
    dsimp only at eq
    cases got : k.lane.scheme.verify k.lane.scheme.key (root.steps - 1) pr.running pr.fresh pr.proof with
    | none => simp [got] at eq
    | some U =>
      simp only [got] at eq
      cases eq
      simp only [check,h,decide_eq_true_eq] at ok
      simpa only [LaneIVC.scheme,LaneIVC.schemeWithEquality] using ok

private theorem drive_root (p : Equiv.Perm Block) (limits : ℕ → Limits) (caps tries : ℕ → ℕ)
    (d : ℕ) (stage : Stage k) (t : CheckpointCheckedHistory.Coins limits tries d) (fr : Frame k) :
    (evalWithAnswerFn (M p) (drive k limits caps tries d stage t fr)).1.1 = fr.1.1 := by
  induction d generalizing stage fr with
  | zero => rfl
  | succ d ih =>
    obtain ⟨b,rest⟩ := t
    rw [drive,evalWithAnswerFn_bind,ih]
    generalize evalWithAnswerFn _ _ = o
    cases o <;> rfl

variable (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
variable (limits : ℕ → Limits) (caps tries : ℕ → ℕ)
local notation "A" => CheckpointClearFileProducer.producer k B
local notation "Coins" => CheckpointCheckedSeeded.Coins limits tries

private theorem root_value (p : Equiv.Perm Block) (history : Coins) :
    (replayFrame k p B limits caps tries history).1.1 = CheckpointClearHistory.original k A p := by
  unfold replayFrame CheckpointSavedOpening.run
  rw [evalWithAnswerFn_bind,drive_root]
  have start := CheckpointClearHistory.start_value k A p
  have state := eq_of_heq (Sigma.mk.inj start).2
  rw [(mixed k.app seed p _).1] at state
  exact congrArg (fun st : State k => st.1) state

noncomputable def producer (history : Coins) :=
  (fun fr => if check k fr.1.1 then fr.2.map (CheckpointSavedSite.submission k) else none) <$>
    run k limits caps tries A history

theorem returned (p : Equiv.Perm Block) (history : Coins) (r : Submission k.app seed) :
    (raw k (producer k B limits caps tries history)).run p = some r ↔
    (raw k (CheckpointSavedSite.producer k B limits caps tries history)).run p = some r ∧
      check k (CheckpointClearHistory.original k A p) = true := by
  simp only [raw_value,(mixed k.app seed p _).1,producer,CheckpointSavedSite.producer,evalWithAnswerFn_map]
  let fr := replayFrame k p B limits caps tries history
  change (if check k fr.1.1 then fr.2.map _ else none) = some r ↔ fr.2.map _ = some r ∧ _
  rw [← root_value k B limits caps tries p history]
  cases h : check k fr.1.1 <;> simp [← show replayFrame k p B limits caps tries history = fr from rfl]

theorem calls (history : Coins) (S : ℕ) (bound : MixedBound B S) :
    MixedBound (producer k B limits caps tries history) (S + ∑ j ∈ Finset.range 64, tries j * caps j) :=
  (CheckpointVerifierBudget.mapBudget ..).2 (CheckpointSavedOpening.calls k limits caps tries A history S
    (CheckpointClearFileProducer.budget k B S bound))

theorem preserves_accepted (p : Equiv.Perm Block) (history : Coins)
    (ok : clearAccepts k.app seed (CheckpointClearHistory.original k A p)) :
    (raw k (producer k B limits caps tries history)).run p =
      (raw k (CheckpointSavedSite.producer k B limits caps tries history)).run p := by
  apply Option.ext
  intro r
  exact (returned k B limits caps tries p history r).trans (and_iff_left (accepted k _ ok))

noncomputable def withReport (history : Coins) :=
  (fun fr => if check k fr.1.1 then (fr.2.map (CheckpointSavedSite.submission k),collisionBits k fr)
    else (none,[])) <$> run k limits caps tries A history

theorem withReport_calls (history : Coins) (S : ℕ) (bound : MixedBound B S) :
    MixedBound (withReport k B limits caps tries history) (S + ∑ j ∈ Finset.range 64, tries j * caps j) :=
  (CheckpointVerifierBudget.mapBudget ..).2 (CheckpointSavedOpening.calls k limits caps tries A history S
    (CheckpointClearFileProducer.budget k B S bound))

theorem withReport_value (p : Equiv.Perm Block) (history : Coins) :
    (evalWithAnswerFn (M p) (withReport k B limits caps tries history)).1 =
      (raw k (producer k B limits caps tries history)).run p := by
  rw [raw_value,(mixed k.app seed p _).1,producer,withReport,evalWithAnswerFn_map,evalWithAnswerFn_map]
  let fr := replayFrame k p B limits caps tries history
  change (if check k fr.1.1 then (fr.2.map _,collisionBits k fr) else (none,[])).1 =
    (if check k fr.1.1 then fr.2.map _ else none)
  cases check k fr.1.1 <;> rfl

open CheckpointPrimitiveReports (pairEncoding) in
theorem reports (p : Equiv.Perm Block) (history : Coins) (r : Submission k.app seed)
    (hit : (raw k (producer k B limits caps tries history)).run p = some r) :
    ∃ a : Saved k, (replayFrame k p B limits caps tries history).2 = some a ∧
      CheckpointSavedSite.submission k a = r ∧ a.1.Extracted (k.app.relation seed) (.inl a.2) ∧
      (a.1.running = ((k.app.relation seed).read a.2.2).2.runningNext ∨
        KeyedStateHash.domainCollision pairEncoding seed
          (evalWithAnswerFn (M p) (withReport k B limits caps tries history)).2) := by
  obtain ⟨saved,checked⟩ := (returned k B limits caps tries p history r).mp hit
  have checkedFrame := (root_value k B limits caps tries p history).symm ▸ checked
  rw [withReport,evalWithAnswerFn_map]
  change ∃ a : Saved k, _ ∧ _ ∧ _ ∧ (_ ∨ KeyedStateHash.domainCollision pairEncoding seed
    (if check k (replayFrame k p B limits caps tries history).1.1 then _ else (_,[])).2)
  rw [ite_eq_left checkedFrame]
  exact saved_site_report k p B limits caps tries history r saved (linked k _ checked)

open CheckpointPrimitiveReports (pairEncoding) in
theorem reported_row (p : Equiv.Perm Block) (history : Coins) (r : Submission k.app seed)
    (hit : (raw k (producer k B limits caps tries history)).run p = some r)
    (S : ℕ) (budget : MixedBound B S) :
    let reporter := withReport k B limits caps tries history
    let out := evalWithAnswerFn (M p) reporter
    MixedBound reporter (S + ∑ j ∈ Finset.range 64, tries j * caps j) ∧ out.1 = some r ∧
      ∃ a : Saved k, (replayFrame k p B limits caps tries history).2 = some a ∧
        CheckpointSavedSite.submission k a = r ∧ a.1.Extracted (k.app.relation seed) (.inl a.2) ∧
        let io := (k.app.relation seed).read a.2.2
        (a.1.running = io.2.runningNext ∧ (0 < io.1.iteration →
          CheckpointPrefixProjection.verifierRow k io.1 a.2.1 CheckpointDeployedWorld.world)) ∨
          KeyedStateHash.domainCollision pairEncoding seed out.2 := by
  intro reporter out
  obtain ⟨a,stored,same,opened,matchOrReport⟩ := reports k B limits caps tries p history r hit
  refine ⟨withReport_calls k B limits caps tries history S budget,
    (withReport_value k B limits caps tries p history).trans hit,a,stored,same,opened,?_⟩
  exact matchOrReport.imp_left fun eq => ⟨eq,deployed_row_of_same k a.1 a.2.1 a.2.2 opened eq⟩

open CheckpointBlockExposure CheckpointVerifierBudget HistoryCheckpointBytes CheckpointPrimitiveReports in
theorem deployed_child (history : Coins) (r : Submission k.app seed)
    (S : ℕ) (budget : MixedBound B S) :
    let p := CheckpointDeployedWorld.world
    let source := producer k B limits caps tries history
    let reporter := withReport k B limits caps tries history
    let child := verified k.app seed source
    clearAccepts k.app seed (CheckpointClearHistory.original k A p) →
    (raw k (CheckpointSavedSite.producer k B limits caps tries history)).run p = some r →
    MixedBound child ((S + ∑ j ∈ Finset.range 64, tries j * caps j) + 33*rowCost k.app seed) ∧
    MixedBound reporter (S + ∑ j ∈ Finset.range 64, tries j * caps j) ∧
    (evalWithAnswerFn (M p) reporter).1 = some r ∧
    ( (∃ a : Saved k, (replayFrame k p B limits caps tries history).2 = some a ∧
          CheckpointSavedSite.submission k a = r ∧ ((k.app.relation seed).read a.2.2).1.iteration = 0) ∨
      (raw k child).run p = some r ∨
      KeyedStateHash.domainCollision pairEncoding seed (evalWithAnswerFn (M p) reporter).2) := by
  intro p source reporter child ok hit
  have rootOK := accepted k _ ok
  have screened := (returned k B limits caps tries p history r).2 ⟨hit,rootOK⟩
  refine ⟨verified_budget k.app seed source _ (calls k B limits caps tries history S budget),
    withReport_calls k B limits caps tries history S budget,
    (withReport_value k B limits caps tries p history).trans screened,?_⟩
  obtain ⟨a,stored,same,base | checked | report⟩ := saved_child_or_report k p B limits caps tries history r hit (linked k _ rootOK)
  · exact .inl ⟨a,stored,same,base⟩
  · right; left
    rw [raw_value]
    apply (verified_row k.app seed p source r).2
    refine ⟨(raw_value ..).symm.trans screened,?_⟩
    apply (HistoryJointOracle.checked_row ..).1
    change evalWithAnswerFn (HistoryAddressResume.answer (CheckpointBlockLeaf.leafOracle k.app seed p)) _ = true
    rw [CheckpointDeployedWorld.oracle]
    exact checked
  · right; right
    have checkedFrame := (root_value k B limits caps tries p history).symm ▸ rootOK
    change KeyedStateHash.domainCollision pairEncoding seed
      (evalWithAnswerFn (M p) (withReport k B limits caps tries history)).2
    rw [withReport,evalWithAnswerFn_map]
    change KeyedStateHash.domainCollision pairEncoding seed
      (if check k (replayFrame k p B limits caps tries history).1.1 then _ else (_,[])).2
    rw [ite_eq_left checkedFrame]
    exact report

end ProtogaLattice.Exec.IVC.CheckpointSavedRoot
