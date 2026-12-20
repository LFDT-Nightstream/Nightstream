import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Submission

/-! # The earlier byte replies determine every message before the opening -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame HistoryFoldCollision
  HistoryAdaptiveFork.ChosenFile HistoryCheckpointBytes HistoryAddressResume HistoryByteSubmission
  ChallengeWords FinalResponse
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
local notation "C" => Params.nega64ChallengeSet.C

variable (a : Application) (seed : List UInt8) (H G : Environment) (f : File a seed)
    (w v : HistoryCheckpointGame.W a seed)

noncomputable def pre := prefixOf (table a seed H f) (fileTranscript a seed f)
noncomputable def value := challenge (table a seed H f (lastKey (fileTranscript a seed f)))

theorem terminal :
    (value a seed H f).val =
      RqC.toRq (sampleChallenge Q 64 (H.bytes (HistoryAdaptiveFork.checkpoint a seed f) 40)) := by
  rw [← final_request]
  rfl

theorem leaf_eq : leaf (pre a seed H f) (value a seed H f) = stackTuple (draws a seed H f) :=
  programmed a seed f H.bytes

theorem path_mem : leaf (pre a seed H f) (value a seed H f) ∈ paths :=
  allowed_path _ _

theorem checks_iff :
    checkedUnder a seed (LaneReplyFork.withOracle (a.lane seed).xof H.bytes) f w ↔
      Replay.checks seed (statement a seed f) (leaf (pre a seed H f) (value a seed H f))
        (view a seed H f w) := by
  rw [verifies,leaf_eq,← path_view a seed H f w]
  rfl

def Earlier : Prop :=
  ∀ tr n, (tr,n) ∈ HistoryFileSchedule.reads a seed f →
    tr ≠ HistoryAdaptiveFork.checkpoint a seed f → H.bytes tr n = G.bytes tr n

theorem earlier_ne (k : Key) (mem : k ∈ before (fileTranscript a seed f)) :
    encodeKey (origin a seed f) k ≠ HistoryAdaptiveFork.checkpoint a seed f := by
  have unique := (HistoryFileSchedule.schedule a seed f).1
  change (HistoryRawRoute.addresses a seed f).Nodup at unique
  rw [← file_schedule,schedule,List.map_append] at unique
  intro eq
  have left := List.mem_map_of_mem (f := encodeKey (origin a seed f)) mem
  rw [eq] at left
  exact (List.nodup_append.mp unique).2.2 _ left _
    (List.mem_map.mpr ⟨_,List.mem_singleton_self _,final_request a seed f⟩) rfl

theorem same_pre (earlier : Earlier a seed H G f) : pre a seed H f = pre a seed G f := by
  apply prefix_congr
  intro k mem
  have req : (encodeKey (origin a seed f) k,width k) ∈ HistoryFileSchedule.reads a seed f := by
    rw [← requests]
    exact List.mem_map.mpr ⟨k,List.mem_append_left _ mem,rfl⟩
  have eq := earlier _ _ req (earlier_ne a seed f k mem)
  exact congrArg (fun bs => decoded (fun _ _ => bs) (origin a seed f) k) eq

theorem causal :
    view a seed H f w = transcript (HistoryCausalFile.strategy a seed f (fun _ => w))
      (leaf (pre a seed H f) (value a seed H f)) := by
  rw [leaf_eq]
  exact (HistoryCausalFile.messages_at a seed f (fun _ => w) (draws a seed H f)).symm

theorem messages (earlier : Earlier a seed H G f) :
    {view a seed H f w with opening := (view a seed G f v).opening} = view a seed G f v := by
  rw [causal,causal,same_pre a seed H G f earlier]
  rfl

open _root_.OracleComp _root_.OracleSpec

variable (A : Prover a seed) (r : Submission a seed)

theorem returned_log (ok : Returned a seed H A r) :
    (runLog (answer H.bytes) (HistoryJointOracle.checked a seed (byteRun H A))).map (fun e => e.1) =
      (runLog (answer H.bytes) (byteRun H A)).map (fun e => e.1) ++
        (schedule (view a seed H r.1 r.2)).map (fun k => (encodeKey (origin a seed r.1) k,width k)) := by
  rw [scheduled]
  exact HistoryJointOracle.verifier_reads a seed H.bytes (byteRun H A) r ((returned a seed H A r).mp ok).1

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
