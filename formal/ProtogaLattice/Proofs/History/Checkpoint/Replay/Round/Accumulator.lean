import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Target

/-! # Six sumcheck pairs in the verifier-computed accumulator digest input -/

namespace ProtogaLattice.Exec.IVC.CheckpointRoundOrder
open AdaptiveFoldGame Protocols.IVC Circuit
attribute [local irreducible] Params.v1Modulus
theorem commitment_words_length {q k N : ℕ} (v : Fin k → RqC q N) : (vecElems v).length = k*N := by
  simp [vecElems,rElems,List.length_flatMap,List.map_ofFn,Function.comp_def,List.ofFn_const]

theorem acc_slice (u : FramedStateHash.Running) :
    ((laneAccElems 2 u).drop 1092).take 12 =
      (((List.ofFn u.r).drop 2).take 6).flatMap eElems := by
  have cm : (vecElems u.cm).length = 1088 := commitment_words_length _
  unfold laneAccElems
  simp only [List.append_assoc]
  rw [List.drop_append,cm]
  rw [List.drop_eq_nil_of_le (by omega : (vecElems u.cm).length ≤ 1092),List.nil_append]
  rfl
open OracleComp OracleSpec LaneCost HistoryFoldCollision CheckpointPermutation CheckpointBlockExposure
open CheckpointTargetCheck
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable def verifierChallenges (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :=
  let seed := List.ofFn k.seed
  let pp := (Kind14RetryProgram.keyWords k).run p
  let st := {fileStatement k.app seed f with pp := Duplex.bytesOfElems (List.ofFn pp)}
  let H := CheckpointBlockLeaf.leafOracle k.app seed p
  let X := {k.lane.xof with digest := fun (_ : FramedStateHash.Running) => Duplex.bytesOfElems ((digest f.running).run p)}
  laneChallenges (LaneReplyFork.withOracle X H) st f.proof

attribute [local irreducible] HistoryChallengeSchedule.run CheckpointTargetFold.result Kind14RetryProgram.keyWords digest laneChallenges fileStatement in
theorem compute_value (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k f) =
      CheckpointTargetFold.result k.app (List.ofFn k.seed) f (verifierChallenges k f p) := by
  let seed := List.ofFn k.seed
  let pp := (Kind14RetryProgram.keyWords k).run p
  let st := {fileStatement k.app seed f with pp := Duplex.bytesOfElems (List.ofFn pp)}
  let H := CheckpointBlockLeaf.leafOracle k.app seed p
  let X := {k.lane.xof with digest := fun (_ : FramedStateHash.Running) => Duplex.bytesOfElems ((digest f.running).run p)}
  rw [CheckpointSetupFold.compute,evalWithAnswerFn_bind,lift_value,evalWithAnswerFn_bind,lift_value,
    evalWithAnswerFn_map,(mixed k.app seed p _).1,evalWithAnswerFn_simulateQ]
  change CheckpointTargetFold.result k.app seed f (evalWithAnswerFn (HistoryAddressResume.answer H)
    (HistoryChallengeSchedule.run X st f.proof)) = _
  have runEq : HistoryChallengeSchedule.run X st f.proof =
      HistoryChallengeSchedule.run (LaneReplyFork.withOracle X H) st f.proof := by unfold HistoryChallengeSchedule.run; rfl
  have law := HistoryChallengeSchedule.run_eq (LaneReplyFork.withOracle X H) st f.proof
  rw [LaneReplyFork.withOracle_reads] at law
  rw [runEq,law]
  rfl

theorem computed_output (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block)
    (u : FramedStateHash.Running) (returned : evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k f) = some u) :
    u = laneOut k.lane.idx k.lane.bits (fileStatement k.app (List.ofFn k.seed) f)
      (verifierChallenges k f p) f.proof := by
  rw [compute_value] at returned
  unfold CheckpointTargetFold.result at returned
  split at returned
  · exact (Option.some.inj returned).symm
  · contradiction

theorem computed_r (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block)
    (u : FramedStateHash.Running) (returned : evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k f) = some u) :
    u.r = verifierRho k f p := by
  rw [computed_output k f p u returned]
  rfl

theorem computed_slice (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block)
    (u : FramedStateHash.Running) (returned : evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k f) = some u) :
    ((laneAccElems 2 u).drop 1092).take 12 = (six k f p).flatMap eElems := by
  rw [acc_slice,computed_r k f p u returned]
  rfl

end ProtogaLattice.Exec.IVC.CheckpointRoundOrder
