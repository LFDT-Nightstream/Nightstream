import ProtogaLattice.Proofs.History.Checkpoint.Honest.Accepted
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Probes.Capture

/-! # The honest proof is fixed before the last two byte requests -/

namespace ProtogaLattice.Exec.IVC.HistoryHonest
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  HistoryAddressResume HistoryChallengeSchedule HistoryAddressPrefixes OracleComp OracleSpec
  CheckpointFinalBlock CheckpointFileSchedule CheckpointBlockPrior
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (ps : (a.lane seed).ProverState)
local notation "X" => a.lane seed
noncomputable abbrev draftProgram := prepare (X).xof 2 (X).dk.cs.degree (X).idx (X).bits (foldInput a seed ps) (claims a seed ps)
local notation "draft" => draftProgram a seed ps
variable (H : Transcript → ℕ → List UInt8)
local notation "file₀" => Prod.fst (response a seed ps H)
local notation "log₀" => runLog (answer H) draft
local notation "ops" => absorbTranscript a seed file₀
attribute [local irreducible] prepare claims foldInput

theorem prepared :
    (evalWithAnswerFn (answer H) draft).1 = proof a seed ps H := by
  have eq := (issue_agrees a seed ps H).1
  rw [issue,evalWithAnswerFn_map,lane,evalWithAnswerFn_bind] at eq
  simp only [evalWithAnswerFn_bind,evalWithAnswerFn_pure] at eq
  have h := congrArg (fun r : Submission a seed => r.1.proof) eq
  dsimp only [response,pack] at h
  exact h

theorem draft_schedule :
    (HistoryFileSchedule.reads a seed file₀).map Prod.fst =
      (addresses log₀).map Prod.fst ++ [alphaAddress a seed file₀,HistoryAdaptiveFork.checkpoint a seed file₀] := by
  let tr := (evalWithAnswerFn (answer H) draft).2.1
  let aa := tr ++ [squeeze "fold/alpha" kindC 1]
  let cc := aa ++ [LaneFinalFork.request]
  have app (x y : QueryLog HistoryAddressResume.Spec) : addresses (x ++ y) = addresses x ++ addresses y := List.map_append
  have seq : (HistoryFileSchedule.reads a seed file₀).map Prod.fst =
      (addresses log₀).map Prod.fst ++ [aa,cc] := by
    rw [← issue_schedule,issue,runLog_map,lane]
    simp only [runLog_bind,runLog_pure,app,read_address,read_eq,List.append_nil,List.map_append,
      List.map_cons,List.map_nil,List.cons_append,List.nil_append]
    rfl
  have last : ((HistoryFileSchedule.reads a seed file₀).map Prod.fst).getLast? =
      some (HistoryAdaptiveFork.checkpoint a seed file₀) := CheckpointCapture.addresses_last a seed file₀
  rw [seq] at last
  have full : cc = HistoryAdaptiveFork.checkpoint a seed file₀ := by simpa using last
  have same : aa = alphaAddress a seed file₀ := List.append_cancel_right
    (show aa ++ [LaneFinalFork.request] = alphaAddress a seed file₀ ++ [LaneFinalFork.request] from full)
  rw [seq,full,same]

theorem draft_prefix (e : Transcript × ℕ) (mem : e ∈ addresses log₀) : e.1 <+: ops := by
  have before := List.mem_map_of_mem (f := Prod.fst) mem
  have full := (HistoryFileSchedule.schedule a seed file₀).1
  rw [draft_schedule,List.nodup_append] at full
  have diff : e.1 ∉ [alphaAddress a seed file₀,HistoryAdaptiveFork.checkpoint a seed file₀] := by
    intro he
    exact full.2.2 _ before _ he rfl
  have incl : e.1 <+: HistoryAdaptiveFork.checkpoint a seed file₀ := by
    have h := List.mem_append_left [alphaAddress a seed file₀,HistoryAdaptiveFork.checkpoint a seed file₀] before
    rw [← draft_schedule] at h
    obtain ⟨⟨addr,n⟩,got,eq⟩ := List.mem_map.mp h
    rw [← eq]
    exact scheduled_prefix a seed file₀ addr n got
  have prev : e.1 <+: alphaAddress a seed file₀ := prefix_snoc
    (u := alphaAddress a seed file₀) (op := LaneFinalFork.request) incl
    (fun h => diff (List.mem_cons_of_mem _ (List.mem_singleton.mpr h)))
  have sep : e.1 ≠ alphaAddress a seed file₀ := fun h => diff (List.mem_cons.mpr (Or.inl h))
  have eq : alphaAddress a seed file₀ = ops ++ [squeeze "fold/alpha" kindC 1] := by
    rw [address,absorbTranscript,List.append_assoc]
    rfl
  rw [eq] at prev sep
  exact prefix_snoc prev sep

end ProtogaLattice.Exec.IVC.HistoryHonest
