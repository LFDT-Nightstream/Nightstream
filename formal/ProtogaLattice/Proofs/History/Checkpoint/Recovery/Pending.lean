import ProtogaLattice.Proofs.History.Checkpoint.Recovery.OneFold
import ProtogaLattice.Proofs.History.Extraction.Opening.Chain

/-! # Checking the pending fold and identifying a missed opening on the deployed stage packet -/

namespace ProtogaLattice.Exec.IVC.CheckpointPending
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryAddressResume HistoryJointOracle HistoryByteSubmission
  HistoryFoldCollision HistoryCheckpointBytes CheckpointSupport OracleComp
attribute [local instance] Circuit.fact_nonSquare_v1
variable (a : Application) (seed : List UInt8)

def submit (produce : Program (Option (File a seed))) : Submitter a seed :=
  (Option.map fun f => (f,f.witness)) <$> produce

theorem check_deployed (f : File a seed) (ok : f.Accepted (a.scheme seed) (a.relation seed)) :
    evalWithAnswerFn (answer (a.lane seed).xof.toFS.oracle) (check a seed (f,f.witness)) = true := by
  have verify := ((a.lane seed).scheme_verify_eq_some_iff _ _ _ _ _ _).mp ok.1
  rw [HistoryJointOracle.check,evalWithAnswerFn_map,HistoryChallengeSchedule.run_eq]
  exact (decision_iff a seed f f.witness _).2 ⟨_,verify,ok.2⟩

theorem accepted_file (produce : Program (Option (File a seed))) (f : File a seed)
    (row : evalWithAnswerFn (answer (a.lane seed).xof.toFS.oracle) produce = some f)
    (ok : f.Accepted (a.scheme seed) (a.relation seed)) :
    evalWithAnswerFn (answer (a.lane seed).xof.toFS.oracle)
      (CheckpointReportFork.validate a seed id (submit a seed produce)) = some (f,f.witness) := by
  apply (CheckpointReportFork.validation a seed id _ _ _).2
  exact ⟨by simp [submit,evalWithAnswerFn_map,row],check_deployed a seed f ok⟩

open Protocols.IVC AdaptiveChildStage LaneCost
variable (setup : KeyInput)

def readPacket (bits : List Bool) : Option (File setup.app (List.ofFn setup.seed)) := do
  let wire := CanonicalStageWire.fold setup.app (List.ofFn setup.seed)
  let value ← wire.decode (FoldProjectionMachine.project bits)
  if FoldProjectionMachine.frame (seedBits setup.bytes) (wire.encode value) = bits then value else none

theorem read_some (bits : List Bool) (f : File setup.app (List.ofFn setup.seed)) :
    readPacket setup bits = some f ↔ bits = FoldProjectionMachine.frame (seedBits setup.bytes)
      ((CanonicalStageWire.fold setup.app (List.ofFn setup.seed)).encode (some f)) := by
  let wire := CanonicalStageWire.fold setup.app (List.ofFn setup.seed)
  constructor
  · intro h
    change ((wire.decode (FoldProjectionMachine.project bits)).bind fun value =>
      if FoldProjectionMachine.frame (seedBits setup.bytes) (wire.encode value) = bits then value else none) = some f at h
    obtain ⟨val,_,hit⟩ := Option.bind_eq_some_iff.mp h
    split at hit
    · subst val; exact ‹_ = bits›.symm
    · contradiction
  · rintro rfl
    simp only [readPacket,FoldProjectionMachine.project_frame,((CanonicalStageWire.fold _ _).canonical _ _).2 rfl,
      Option.bind_eq_bind,Option.bind_some,ite_true]

theorem read_packet (r : Record) :
    readPacket r.1 (AdaptiveFoldProjection.packet r) = (StageProjection.split r.2).2 := by
  simp only [readPacket,AdaptiveFoldProjection.packet]
  rw [FoldProjectionMachine.project_frame,((CanonicalStageWire.fold _ _).canonical _ _).2 rfl]
  simp

def fromPacket (producer : Program (List Bool)) : Submitter setup.app (List.ofFn setup.seed) :=
  submit _ _ (readPacket setup <$> producer)

theorem reached_file (r : Record) (producer : Program (List Bool)) (f : File r.1.app (List.ofFn r.1.seed))
    (produced : evalWithAnswerFn (answer r.1.lane.xof.toFS.oracle) producer = AdaptiveFoldProjection.packet r)
    (pending : (StageProjection.split r.2).2 = some f)
    (ok : f.Accepted r.1.lane.scheme (r.1.app.relation (List.ofFn r.1.seed))) :
    evalWithAnswerFn (answer r.1.lane.xof.toFS.oracle)
      (CheckpointReportFork.validate _ _ id (fromPacket r.1 producer)) = some (f,f.witness) := by
  apply accepted_file
  · rw [evalWithAnswerFn_map,produced,read_packet,pending]
  · exact ok

def openingOf (result : Option (CheckpointPredecessor.Report a seed)) : Opening (2^19) :=
  match result with
  | some (_,some (.inl opening)) => opening
  | _ => .inl (fun _ => 0,fun _ => 0)

def digestReport (f : File a seed) (out : Option (CheckpointPredecessor.Report a seed)) : Prop :=
  ∃ g, out = some (f,some (.inr (f,g))) ∧ f.running ≠ g.running ∧
    (a.lane seed).xof.digest f.running = (a.lane seed).xof.digest g.running

open CheckpointPredecessor in
theorem missed_report (f : File a seed) (out : Option (CheckpointPredecessor.Report a seed))
    (miss : ¬ f.Extracted (a.relation seed) (openingOf a seed out)) :
    credit a seed (some (f,f.witness)) out = 0 ∨ digestReport a seed f out := by
  classical
  by_cases good : ∃ v, out = some (f,v) ∧ ValidFor a seed f v
  · obtain ⟨v,rfl,valid⟩ := good
    cases v with
    | none => exact False.elim valid
    | some v =>
      cases v with
      | inl o => exact False.elim (miss valid)
      | inr pair =>
        obtain ⟨g,h⟩ := pair
        obtain ⟨rfl,neq,hash⟩ := valid
        exact Or.inr ⟨h,rfl,neq,hash⟩
  · left
    cases out with
    | none => simp [credit]
    | some out =>
      obtain ⟨g,v⟩ := out
      simp only [credit,Option.any_some,ite_eq_right_iff,decide_eq_true_eq]
      intro h
      obtain ⟨rfl,valid⟩ := h
      exact False.elim (good ⟨v,rfl,valid⟩)

open CheckpointOneFold CheckpointPredecessor in
theorem reached_miss (r : Record) (producer : Program (List Bool)) (b : HistoryRawPath.Blocks)
    (n : ℕ) (xs : Retry.Tape CheckpointFinalEntry.Words n)
    (produced : evalWithAnswerFn (answer r.1.lane.xof.toFS.oracle) producer = AdaptiveFoldProjection.packet r) :
    let a := r.1.app
    let seed := List.ofFn r.1.seed
    let H := r.1.lane.xof.toFS.oracle
    let A := fromPacket r.1 producer
    let out := (evalWithAnswerFn (answer H) (extract a seed A b n xs 0 0 PUnit.unit)).1
    HistoryOpeningChain.missedFold r (openingOf a seed out) →
      (accepted a seed A H = 1 ∧ recovered a seed A b n xs H = 0) ∨
      ∃ f, (StageProjection.split r.2).2 = some f ∧ digestReport a seed f out := by
  intro a seed H A out failed
  obtain ⟨f,pending,ok,miss⟩ := failed
  have checked := reached_file r producer f produced pending ok
  rcases missed_report a seed f out miss with no|report
  · left
    constructor
    · unfold accepted
      rw [checked]
      exact ite_eq_left rfl
    · unfold recovered
      rw [checked]
      exact no
  · exact Or.inr ⟨f,pending,report⟩

end ProtogaLattice.Exec.IVC.CheckpointPending
