import ProtogaLattice.Proofs.History.Checkpoint.Replay.FixedAcceptance
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Restart.Loss

/-! # Checked replay of unchanged submissions in every permutation world -/

namespace ProtogaLattice.Exec.IVC.CheckpointFixedStall
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile LaneCost Protocols.IVC CheckpointPermutation
  CheckpointBlockChosen CheckpointReachedPair CheckpointHistoryReplay CheckpointReachedPath
  CheckpointBlockWork OracleComp OracleSpec Finset
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput) (s : State k) (f : File k.app (List.ofFn k.seed))
local notation "seed" => List.ofFn k.seed
local notation "world" => CheckpointDeployedWorld.world

open CheckpointBlockExposure CheckpointFixedAcceptance in
def copiedMissing (a : Application) (z : List UInt8) (file : File a z) (p : World) : Prop :=
  let row : Row a z := (file,file.witness)
  let A : Producer a z := pure (some row)
  (forward (checkedProgram a z A)).run (RoK.PermQuery.answer p) = some row ∧ ¬secondBranch a z A p row

open CheckpointBlockExposure CheckpointFixedAcceptance CheckpointBlockLeaf in
theorem fixed_branch_gap (a : Application) (z : List UInt8) (file : File a z)
    (accepted : file.Accepted (a.lane z).scheme (a.relation z)) (nonzero : file.fresh.1 ≠ 0) :
    copiedMissing a z file CheckpointDeployedWorld.world ∧
      (𝔼 p : World, if copiedMissing a z file p then (1:ℝ) else 0) < 1/2^132 := by
  let row : Row a z := (file,file.witness)
  let A : Producer a z := pure (some row)
  let P := forward (checkedProgram a z A)
  have fixed : CheckpointFixedRow.Returns a z A row := by
    intro p
    simp only [A,simulateQ_pure,evalWithAnswerFn_pure]
  have checked := (verified_row a z CheckpointDeployedWorld.world A row).2
    ⟨fixed _,CheckpointDeployedWorld.checked a z file accepted⟩
  have hit : P.run (RoK.PermQuery.answer CheckpointDeployedWorld.world) = some row :=
    (forward_run _ _).trans ((guard_value a z _ _).trans checked)
  have noFork : ¬secondBranch a z A CheckpointDeployedWorld.world row := by
    rintro ⟨_,_,q,t,two,_,addr,_,_,diff⟩
    have other := CheckpointFixedRow.verified_output a z q A t two
    have same := CheckpointFixedRow.fixed_output a z q A row t fixed other
    subst t
    apply nonzero (CheckpointFixedRow.same_row a z _ q A row checked other ?_)
    simpa only [fileOutput,addr] using diff.symm
  refine ⟨⟨hit,noFork⟩,?_⟩
  have rate : (𝔼 p : World, if copiedMissing a z file p then (1:ℝ) else 0) ≤
      𝔼 p : World, if P.run (RoK.PermQuery.answer p) = some row then (1:ℝ) else 0 := by
    apply Finset.expect_le_expect; intro p _
    split
    · rename_i yes
      rw [ite_eq_left yes.1]
    · split <;> norm_num
  with_reducible exact lt_of_le_of_lt rate (CheckpointFixedAcceptance.constant_acceptance a z row nonzero)

private theorem next_fixed (stage : Stage k) (fixed : ∀ p : World, (stateAt k stage p).2 = s)
    (row : CheckpointCheckedStage.fileOf k s = some f) (nonzero : f.fresh.1 ≠ 0)
    (c : Limits) (L n : ℕ) (t : Retry.Tape c.Tape n) (p : World) :
    (stateAt k (CheckpointCheckedStage.next k stage c L n t) p).2 = s := by
  have packet : CheckpointFixedRow.Returns k.app seed (submit k stage) (f,f.witness) := by
    intro q
    have out := CheckpointPhysicalPacket.submitted (stateAt k stage q) (CheckpointReachedPair.packet k stage) q (emits k stage q)
    change evalWithAnswerFn (answers q) (simulateQ (lower k.app seed) (submit k stage)) =
      ((CheckpointCheckedStage.fileOf k (stateAt k stage q).2).map fun g => (g,g.witness)) at out
    rw [fixed q,row] at out
    exact out
  have miss (b : c.Tape) : (CheckpointCheckedStage.probe k stage c L f b).run p = none := by
    let P := CheckpointPairOpening.program k.app seed (submit k stage) c.slack c.inner b
    have empty := CheckpointFixedRow.empty k.app seed (submit k stage) (f,f.witness) packet nonzero _ _ b p
    have cut : (CheckpointPairFuel.cutoff L P).run p = none := by
      by_cases fits : (P.trace p).length ≤ L
      · exact (CheckpointPairFuel.cutoff_value p L P fits).trans empty
      · exact CheckpointCappedStage.exhausted p L P (lt_of_not_ge fits)
    rw [CheckpointCheckedStage.probe,RoK.OracleComp.run_map]
    change CheckpointCheckedStage.keep k f ((((CheckpointPairFuel.cutoff L P).run p).map Prod.snd).getD _) = none
    rw [cut]
    exact ite_eq_right (fun ok => CheckpointFixedRow.zero_invalid k.app seed f nonzero ((CheckpointCheckedStage.check_iff ..).1 ok))
  have scan : (CheckpointPairOracle.first (CheckpointCheckedStage.probe k stage c L f) n t).run p = none := by
    induction n with
    | zero => rfl
    | succ n ih =>
      obtain ⟨b,tail⟩ := t
      rw [CheckpointPairOracle.first,RoK.OracleComp.run_bind,miss]
      exact ih tail
  have selected : (CheckpointCheckedStage.selected k stage c L n t s).run p = none := by
    unfold CheckpointCheckedStage.selected
    rw [row]; exact scan
  let H := Duplex.oracle ⟨p⟩ (tag k.app seed)
  have read : evalWithAnswerFn (mixedAnswers H p) stage = s :=
    ((mixed k.app seed p stage).1).symm.trans (fixed p)
  change evalWithAnswerFn (answers p) (simulateQ (lower k.app seed) _) = s
  rw [(mixed k.app seed p _).1,CheckpointCheckedStage.next,evalWithAnswerFn_bind,read,evalWithAnswerFn_map,embed_run,selected]
  rfl

theorem finish (stage : Stage k) (fixed : ∀ p : World, (stateAt k stage p).2 = s)
    (row : CheckpointCheckedStage.fileOf k s = some f) (nonzero : f.fresh.1 ≠ 0)
    (schedule : ℕ → Limits) (cap attempts : ℕ → ℕ) (d : ℕ) (t : CheckpointCheckedHistory.Coins schedule attempts d)
    (p : World) : (stateAt k (CheckpointCheckedHistory.finish k schedule cap attempts d stage t) p).2 = s := by
  induction d generalizing stage with
  | zero => exact fixed p
  | succ d ih =>
    obtain ⟨b,rest⟩ := t
    exact ih _ (fun q => next_fixed k s f stage fixed row nonzero _ _ _ b q) rest

theorem fixed_file (z : Kind14History.Seed) (bytes : List Bool) (v : Kind14Arguments.Arguments)
    (submitted : Kind14History.Submission) (c : Claim (submitted.key z).lane.types (submitted.key z).lane.types.RunningWitness)
    (header : Kind14Arguments.encoding.decode bytes = some v) (checked : v.check = some submitted)
    (parsed : submitted.read z = some c) (f : File submitted.app (List.ofFn z))
    (row : CheckpointCheckedStage.fileOf (submitted.key z) (InitialHistoryRecord.record ⟨submitted.key z,c⟩).2 = some f)
    (nonzero : f.fresh.1 ≠ 0) (schedule : ℕ → Limits) (cap attempts : ℕ → ℕ) :
    CheckpointRestartLoss.replayMass schedule cap attempts z (.pure bytes) = 1 := by
  let key := submitted.key z
  let A := CheckpointClearFileProducer.producer key (CheckpointChosenApplication.replay (.pure bytes) v)
  let r := (InitialHistoryRecord.record ⟨key,c⟩).2
  have original := CheckpointInnerPrefix.original_read z (.pure bytes) v submitted c header checked parsed
  let claim := CheckpointClearFileProducer.claim key (CheckpointChosenApplication.project v bytes)
  have pureA : A = pure claim := by
    simp only [A,CheckpointClearFileProducer.producer,CheckpointChosenApplication.replay,lift,simulateQ_pure,claim]
    rfl
  have value : claim = c := (show CheckpointClearHistory.original key A world = claim from by rw [pureA]; rfl).symm.trans original
  have start (q : World) : (stateAt key (CheckpointClearHistory.start key A) q).2 = r := by
    rw [pureA,value]
    rfl
  have none : CheckpointCheckedHistory.result r.2 = none := by
    cases pend : r.2 with
    | fold => rfl
    | done e =>
      change (StageProjection.split (r.1,r.2)).2 = some f at row
      rw [pend] at row
      cases row
  unfold CheckpointRestartLoss.replayMass
  simp only [RoK.OracleComp.run_pure',header,checked,Id.run,pure]
  apply Eq.trans _ (Fintype.expect_const (ι := CheckpointCheckedHistory.Coins schedule attempts 64) (1:ℝ))
  apply expect_congr rfl; intro t _
  rw [CheckpointCheckedHistory.run_value]
  have held := finish key r f (CheckpointClearHistory.start key A) start row nonzero schedule cap attempts 64 t world
  change (if (CheckpointCheckedHistory.result _).isNone then (1:ℝ) else 0) = 1
  rw [held]
  apply ite_eq_left
  exact congrArg Option.isNone none

theorem accepted (z : Kind14History.Seed) (bytes : List Bool) (s : Kind14History.Submission)
    (decoded : Kind14Arguments.decode bytes = some s)
    (ok : Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some ())
    (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (p : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (parsed : s.read z = some c) (proof : c.proof = some p) (nonzero : p.fresh.1 ≠ 0)
    (schedule : ℕ → Limits) (cap attempts : ℕ → ℕ) :
    CheckpointRestartLoss.replayMass schedule cap attempts z (.pure bytes) = 1 := by
  let k := s.key z
  have good := ((Kind14History.eligible s z s.steps.toNat).2 ⟨le_rfl,ok⟩).2
  change clearAccepts s.app (List.ofFn z) ((s.read z).getD _) at good
  rw [parsed] at good
  have accept := (k.lane.verifyAccepts c.steps c.z0 c.zn c.proof).mp good
  simp only [Scheme.Accepts,proof] at accept
  obtain ⟨_,_,U,verified,_⟩ := accept
  let fold : FoldClaim k.lane.types := ⟨c.steps-1,p.running,p.fresh,p.proof,U,p.decider⟩
  have pending : Pending.start k.lane.scheme (fun _ _ w => w) c =
      .fold c.steps c.z0 c.zn [] fold := by simp only [Pending.start,proof,verified]; rfl
  have row : CheckpointCheckedStage.fileOf k (InitialHistoryRecord.record ⟨k,c⟩).2 = some fold := by
    change (StageProjection.split (c,Pending.start k.lane.scheme (fun _ _ w => w) c)).2 = some fold
    rw [pending]; rfl
  obtain ⟨v,enc,checked⟩ := (Kind14Arguments.decode_iff ..).mp decoded
  exact fixed_file z bytes v s c ((Kind14Arguments.encoding.canonical ..).2 enc) checked parsed fold row nonzero schedule cap attempts

end ProtogaLattice.Exec.IVC.CheckpointFixedStall
