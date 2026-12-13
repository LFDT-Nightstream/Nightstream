import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PriorVisit

/-! # The first challenge input precedes every later test -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockVisit CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus

open CheckpointInitialBlock (reqα rawInput absorbedOps)
open CheckpointAbsorbedSite (inputAt)
open CheckpointFileSchedule (absorbTranscript)
open HistoryAddressPrefixes
variable (a : Application) (seed : List UInt8)
attribute [local irreducible] CheckpointInitialBlock.tail HistoryAdaptiveFork.checkpoint
def LaterSite (ops tail : File a seed → Exec.Transcript) : Prop :=
  (∀ f, HistoryAdaptiveFork.checkpoint a seed f = ops f ++ tail f) ∧
  (∀ f g, (tail f).length = (tail g).length) ∧
  (∀ f, (tail f).length < (CheckpointInitialBlock.tail a seed f).length) ∧
  (∀ f (p : World) n, (inputAt a seed ops f p,p (inputAt a seed ops f p)) ∈
    rawTrace a seed p (.inl (HistoryAdaptiveFork.checkpoint a seed f,n)))

theorem round_steps (ms : List (List UInt8)) : (ms.map roundOps).flatten.length = 2*ms.length := by
  induction ms with
  | nil => simp
  | cons x xs ih => simp [roundOps,ih]; omega

theorem rounds_length (f : File a seed) : f.proof.roundBytes.length = 25 := by simp [StackProof.roundBytes]

theorem initial_tail_size (f : File a seed) : (CheckpointInitialBlock.tail a seed f).length = 61 := by
  rw [CheckpointInitialBlock.split_tail]
  simp only [List.length_cons,List.length_append,round_steps,rounds_length]
  rfl

theorem roundSite (j : Fin 25) : LaterSite a seed (CheckpointRoundBlock.absorbedOps a seed j)
    (CheckpointRoundBlock.tail a seed j) := by
  refine ⟨CheckpointRoundBlock.file_ops a seed j,CheckpointRoundBlock.tailLen a seed j,?_,CheckpointRoundBlock.query a seed j⟩
  intro f
  rw [initial_tail_size]
  simp only [CheckpointRoundBlock.tail,CheckpointLambdaBlock.tail,CheckpointSigmaBlock.afterClaims,
      List.length_append,List.length_cons,List.length_nil,round_steps,List.length_drop,rounds_length]
  omega

theorem mixSite : LaterSite a seed (CheckpointLambdaBlock.absorbedOps a seed)
    (CheckpointLambdaBlock.tail a seed) :=
  ⟨CheckpointLambdaBlock.file_ops a seed,fun _ _ => rfl,fun _ => by rw [initial_tail_size]; exact (by decide : 7 < 61),CheckpointLambdaBlock.query a seed⟩

theorem sigmaSite : LaterSite a seed (CheckpointSigmaBlock.absorbedOps a seed)
    (fun f => CheckpointSigmaBlock.afterClaims (RqC.encodeVec f.proof.F)) :=
  ⟨CheckpointSigmaBlock.file_ops a seed,fun _ _ => rfl,fun _ => by rw [initial_tail_size]; exact (by decide : 5 < 61),CheckpointSigmaBlock.query a seed⟩

theorem alphaSite : LaterSite a seed (absorbTranscript a seed)
    (fun _ => [squeeze "fold/alpha" kindC 1,LaneFinalFork.request]) := by
  refine ⟨CheckpointFileSchedule.suffix_ops a seed,fun _ _ => rfl,?_,?_⟩
  · intro f; rw [initial_tail_size]; exact (by decide : 2 < 61)
  · intro f p n; rw [alpha_input]; exact CheckpointBlockCoverage.file_query p a seed f n

variable {ops tail : File a seed → Exec.Transcript} (site : LaterSite a seed ops tail)
include site

theorem initial_prefix (f : File a seed) : ∃ rest, ops f = absorbedOps a seed f ++ reqα :: rest := by
  have eq := (CheckpointInitialBlock.file_ops a seed f).symm.trans (site.1 f)
  have small := site.2.2.1 f
  have le := congrArg List.length eq
  simp only [List.length_append] at le
  have mem : absorbedOps a seed f ++ [reqα] <+: ops f ++ tail f := by
    rw [← eq,CheckpointInitialBlock.split_tail]
    have start (u : Exec.Transcript) : absorbedOps a seed f ++ [reqα] <+: absorbedOps a seed f ++ reqα :: u :=
      ⟨u,List.append_assoc _ _ _⟩
    exact start _
  have pre := List.prefix_of_prefix_length_le mem (List.prefix_append (ops f) (tail f))
    (by simp only [List.length_append,List.length_singleton]; omega)
  obtain ⟨rest,h⟩ := pre
  exact ⟨rest,by simpa only [List.append_assoc,List.singleton_append] using h.symm⟩

theorem initial_exposed (f : File a seed) (p : World) :
    (rawInput a seed f p,p (rawInput a seed f p)) ∈
      (CheckpointAbsorbedSite.program a seed ops f).trace p := by
  obtain ⟨rest,h⟩ := initial_prefix a seed site f
  unfold CheckpointAbsorbedSite.program
  rw [h,List.map_append,RoK.Duplex.run,CheckpointBlockCoverage.fold_trace]
  apply List.mem_append_right
  have first : Duplex.opOf (q := Q) reqα = .squeeze 50 := rfl
  simp only [List.map_cons,first,List.foldlM_cons,RoK.OracleComp.bind_eq,RoK.OracleComp.trace_bind]
  apply List.mem_append_left
  simp only [RoK.Duplex.step,RoK.OracleComp.trace_map,RoK.Duplex.squeeze,RoK.OracleComp.bind_eq,RoK.OracleComp.trace_bind]
  apply List.mem_append_left
  change (rawInput a seed f p,p (rawInput a seed f p)) ∈
    (RoK.Duplex.squeezeOne ((CheckpointInitialBlock.program a seed f).run p).1).trace p
  simp only [RoK.Duplex.squeezeOne,CheckpointInitialBlock.full,ite_true,RoK.OracleComp.trace_map,
    RoK.OracleComp.trace_ask,List.mem_singleton]
  rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
