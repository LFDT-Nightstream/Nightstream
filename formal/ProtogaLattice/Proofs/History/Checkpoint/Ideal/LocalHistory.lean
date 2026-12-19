import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaRetry
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.CompleteLog
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ObservedPrefix
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Reuse
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LocalEscape

/-! # Location and length of the initial address computation inside the guarded log -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointPermutation
  CheckpointBlockExposure CheckpointBlockWork
open CheckpointBlockChosen (World Producer checkedProgram escape)
open CheckpointPairOracle (of_lowered lower_law)
open CheckpointInitialBlock (rawInput absorbedOps)
open RoK.PermQuery (answer)
open RoK.SelectedCheckpoint
open Lazy
open CheckpointFullOutput (Hist blockCodec)
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

open _root_.OracleComp _root_.OracleSpec

theorem forward_entries {α : Type} (D : OracleComp PermSpec α) (p : World) :
    LocalIndex.entries ((CheckpointPairOracle.lower (forward D)).trace p) =
      (forward D).trace (answer p) := by
  induction D using OracleComp.inductionOn with
  | pure => rfl
  | query_bind x k ih => exact congrArg ((.inl x,p x) :: ·) (ih (p x))

theorem forward_log {α : Type} (D : OracleComp PermSpec α) (p : World) :
    (CheckpointPairOracle.lower (forward D)).trace p =
      (runLog (CheckpointPermutation.answers p) D).map (fun e => (e.1,e.2)) := by
  induction D using OracleComp.inductionOn with
  | pure => rfl
  | query_bind x k ih =>
    rw [runLog_query_bind,List.map_cons]
    exact congrArg ((x,p x) :: ·) (ih (p x))

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
local notation "P" => forward (checkedProgram a seed A)
local notation "B" => CheckpointPairOracle.lower P
variable (p : World)
local notation "history" => RoK.OracleComp.trace B p

theorem checked_row : (B).run p = result A (environment a seed p) :=
  (lower_law p (of_lowered _)).1.trans (forward_result a seed A p)

theorem local_limit (N : ℕ) (budget : MixedBound (guard a seed (verified a seed A)) N) :
    (history).length ≤ N :=
  trace_bound p ((mixed_bound a seed _ N budget).mapQuery (Sum.elim id id))

theorem initial_sublog (r : Submission a seed) (hit : result A (environment a seed p) = some r) :
    List.Sublist ((CheckpointInitialBlock.program a seed r.1).trace p) history := by
  have out := (original_result a seed A p).symm.trans hit
  have pre := CheckpointAbsorbedSite.file_prefix a seed (absorbedOps a seed) r.1
    (CheckpointInitialBlock.tail a seed) (CheckpointInitialBlock.file_ops a seed) p 40
  apply pre.sublist.trans
  rw [forward_log,checkedProgram,(mixed a seed p _).2]
  rw [(mixed a seed p _).1] at out
  unfold CheckpointPermutation.guard
  rw [runLog_bind,out,List.flatMap_append]
  apply List.Sublist.trans _ (List.sublist_append_right _ _)
  let q : Mixed.Domain := .inl (HistoryAdaptiveFork.checkpoint a seed r.1,40)
  let M := mixedAnswers (Duplex.oracle ⟨p⟩ (tag a seed)) p
  change List.Sublist _ ((runLog M ((liftM (Mixed.query q)) >>= _)).flatMap _)
  rw [runLog_query_bind,List.flatMap_cons]
  exact List.sublist_append_left _ _

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
