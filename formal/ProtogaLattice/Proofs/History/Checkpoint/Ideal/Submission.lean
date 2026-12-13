import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Requests
import ProtogaLattice.Proofs.History.Checkpoint.Block.Prior

/-! # Reconstructing a byte submission under the oracle that checked it -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame HistoryFoldCollision
  HistoryAdaptiveFork.ChosenFile HistoryCheckpointBytes HistoryAddressResume HistoryByteSubmission
  ChallengeWords FinalResponse
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
local notation "C" => Params.nega64ChallengeSet.C

structure Environment where
  bytes : Exec.Transcript → ℕ → List UInt8
  permute : CheckpointPermutation.Block → CheckpointPermutation.Block

abbrev Prover (a : Application) (seed : List UInt8) :=
  _root_.OracleComp CheckpointPermutation.Mixed (Option (Submission a seed))

open _root_.OracleSpec _root_.OracleComp

def directAnswers (H : Environment) : QueryImpl CheckpointPermutation.Mixed
    (_root_.OracleComp HistoryAddressResume.Spec) where
  toFun
    | .inl q => liftM (HistoryAddressResume.Spec.query q)
    | .inr b => pure (H.permute b)

noncomputable def byteRun {a : Application} {seed : List UInt8} (H : Environment)
    (A : Prover a seed) : Submitter a seed := simulateQ (directAnswers H) A

theorem byte_value {a : Application} {seed : List UInt8} (H : Environment) (A : Prover a seed) :
    evalWithAnswerFn (answer H.bytes) (byteRun H A) =
      evalWithAnswerFn (CheckpointPermutation.mixedAnswers H.bytes H.permute) A := by
  rw [byteRun,evalWithAnswerFn_simulateQ]
  apply congrArg (fun impl => evalWithAnswerFn impl A)
  ext q
  cases q <;> rfl

variable (a : Application) (seed : List UInt8) (H : Environment) (f : File a seed)
    (w : HistoryCheckpointGame.W a seed)

def statement : Statement seed := ⟨a,f.folds,f.running,f.fresh⟩

noncomputable def table := decoded H.bytes (origin a seed f)

noncomputable def draws := laneChallenges (LaneReplyFork.withOracle (a.lane seed).xof H.bytes)
  (fileStatement a seed f) f.proof

noncomputable def player : Strategy :=
  let X := a.lane seed
  f.proof.toSpec (laneRoundPolys X.idx X.bits f.running (draws a seed H f) f.proof)
    (fun i => RqC.toRq (w i))

noncomputable def view := transcript (player a seed H f w) (stackTuple (draws a seed H f))

theorem submitted : (view a seed H f w).opening.w = fun i => RqC.toRq (w i) := rfl

theorem proof_view : proofOf (view a seed H f w) = f.proof := by
  let X := a.lane seed
  let ch := draws a seed H f
  exact restore f.proof ch.ρ (ch.γ ^ 2 * vAccLC X.idx ch.βlo (laneToLinC X.idx X.bits f.running).c0)
    (fun j => RqC.toRq (w j)) (stackTuple ch)

theorem path_view : readPath (table a seed H f) (view a seed H f w) = stackTuple (draws a seed H f) := by
  have h := decode_path (LaneReplyFork.withOracle (a.lane seed).xof H.bytes) (fileStatement a seed f) (view a seed H f w)
  rw [LaneReplyFork.withOracle_reads,proof_view] at h
  exact h

theorem scheduled :
    (schedule (view a seed H f w)).map (fun k => (encodeKey (origin a seed f) k,width k)) =
      HistoryFileSchedule.reads a seed f := by
  have addr : (schedule (view a seed H f w)).map (encodeKey (origin a seed f)) =
      HistoryRawRoute.addresses a seed f := by
    rw [encode_schedule,proof_view]
    exact (HistoryAddressPrefixes.chart_prefixes (a.lane seed).xof (fileStatement a seed f) f.proof).symm
  rw [← requests a seed f]
  have same := addr.trans (file_schedule a seed f).symm
  have lengths := (widths (view a seed H f w)).trans (widths (fileTranscript a seed f)).symm
  have split (xs : List Key) :
      xs.map (fun k => (encodeKey (origin a seed f) k,width k)) =
        (xs.map (encodeKey (origin a seed f))).zip (xs.map width) := by
    induction xs with
    | nil => rfl
    | cons x xs ih => simp only [List.map_cons,List.zip_cons_cons,ih]
  rw [split,split,same,lengths]

set_option maxRecDepth 5000 in
theorem verifies :
    checkedUnder a seed (LaneReplyFork.withOracle (a.lane seed).xof H.bytes) f w ↔
      checkedPath (statement a seed f) (view a seed H f w) (table a seed H f) := by
  change _ ↔ Replay.checks seed _ (readPath _ _) _
  rw [path_view,view,Replay.check_eq]
  let X := a.lane seed
  let st := fileStatement a seed f
  let hash := LaneReplyFork.withOracle X.xof H.bytes
  have spec := laneFsVerify_laneStepAccepts (b := 2) (by decide : 64 ≤ 64) X.lay hash X.dk.cs X.L X.idx X.bits
    st (encodeStackProof f.proof) (negaNorm Q 64) (X.key.map RqC.toRq) (v1LaneGamma (f.folds+1))
    (fun j => RqC.toRq (w j))
  have encoded := decodeStackProof_encodeStackProof (by decide : Q ≤ 2^64) f.proof
  constructor
  · rintro ⟨out,ok,opened⟩
    have rel := (laneDecide_iff X.lay X.idx X.bits X.dk.cs X.key (v1LaneGamma (f.folds+1)) out.1 w).mp opened
    obtain ⟨cap,π,read,checks⟩ := spec.mp ⟨out,ok,rel⟩
    obtain rfl := Option.some.inj (encoded.symm.trans read)
    exact ⟨cap,checks⟩
  · rintro ⟨cap,checks⟩
    obtain ⟨out,ok,opened⟩ := spec.mpr ⟨cap,f.proof,encoded,checks⟩
    exact ⟨out,ok,(laneDecide_iff X.lay X.idx X.bits X.dk.cs X.key (v1LaneGamma (f.folds+1)) out.1 w).mpr opened⟩

open _root_.OracleComp _root_.OracleSpec

variable (A : Prover a seed) (r : Submission a seed)

def Returned := evalWithAnswerFn (answer H.bytes) (HistoryJointOracle.checked a seed (byteRun H A)) = some r

theorem returned :
    Returned a seed H A r ↔
      evalWithAnswerFn (answer H.bytes) (byteRun H A) = some r ∧
      checkedPath (statement a seed r.1) (view a seed H r.1 r.2) (table a seed H r.1) :=
  (HistoryJointOracle.returned a seed H.bytes (byteRun H A) r).trans (and_congr_right fun _ => verifies a seed H r.1 r.2)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
