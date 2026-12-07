import ProtogaLattice.Proofs.History.Checkpoint.Replay.Checked.Digest
import ProtogaLattice.Proofs.History.Checkpoint.Replay.InnerPrefix

/-! # Transferring the checked witness row across an early accumulator digest join -/

namespace ProtogaLattice.Exec.IVC.CheckpointJoinedRow
open LaneCost AdaptiveFoldGame HistoryFoldCollision CheckpointPermutation Protocols.IVC
  CheckpointRoundOrder CheckpointTargetCheck CheckpointDigestPreset CheckpointSharedDigest
attribute [local irreducible] Params.v1Modulus
attribute [local instance] Circuit.fact_nonSquare_v1

theorem replace_commitment (p : Equiv.Perm Block) (u v : FramedStateHash.Running) (j : ℕ) (early : j ≤ 88)
    (same : ((digest u).trace p).drop (j+1) = ((digest v).trace p).drop (j+1)) :
    {v with cm := u.cm} = u := by
  have tail := words_after_join p u v j (by omega) same
  have endCm := congrArg (List.drop (1088 - 12*(j+2))) tail
  rw [List.drop_drop,List.drop_drop,show 12*(j+2) + (1088-12*(j+2)) = 1088 by omega] at endCm
  have cut (w : FramedStateHash.Running) : (Circuit.vecElems w.cm).length = 1088 := commitment_words_length _
  dsimp only [Circuit.laneAccElems] at endCm
  simp only [List.append_assoc] at endCm
  rw [←cut u,List.drop_append_length,cut u,←cut v,List.drop_append_length] at endCm
  apply Circuit.laneAccElems_injective (r := 2)
  simp only [Circuit.laneAccElems,List.append_assoc,endCm]

attribute [local irreducible] CheckpointTargetCheck.digest CheckpointSetupFold.limited CheckpointSetupFold.compute
  CheckpointSetupFold.check CheckpointSetupFold.bytesCheck CheckpointTargetCheck.read laneDecide
  RoK.OracleComp.run CheckpointInnerPrefix.rowSum

theorem checked_opening (z : Kind14History.Seed) (bs : List Bool) (k : KeyInput)
    (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) (allowance : ℕ)
    (parse : read z bs = some ⟨k,f⟩) (hit : (CheckpointSetupFold.bytesCheck z allowance bs).run p = true)
    : (k.app.relation (List.ofFn k.seed)).running (f.folds+1) f.folded f.witness := by
  have checked : (CheckpointSetupFold.check k f allowance).run p = true := by
    simpa [CheckpointSetupFold.bytesCheck,parse] using hit
  rw [CheckpointSetupFold.check,RoK.OracleComp.run_bind] at checked
  cases got : (CheckpointSetupFold.limited k f allowance).run p with
  | none => simp [got,compareOutput] at checked
  | some w =>
    rw [got] at checked
    simp only [compareOutput,RoK.OracleComp.run_bind,RoK.OracleComp.run_map,Bool.and_eq_true,decide_eq_true_eq] at checked
    exact checked.1.1

theorem checked_row (z : Kind14History.Seed) (bs : List Bool) (k : KeyInput)
    (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) (allowance j : ℕ) (v : FramedStateHash.Running)
    (parse : read z bs = some ⟨k,f⟩) (hit : (CheckpointSetupFold.bytesCheck z allowance bs).run p = true)
    (early : j ≤ 88) (same : ((digest f.folded).trace p).drop (j+1) = ((digest v).trace p).drop (j+1)) :
    CheckpointInnerPrefix.rowSum k v f.witness = v.e ∧
      ((k.app.relation (List.ofFn k.seed)).running (f.folds+1) v f.witness ↔ f.folded.cm = v.cm) := by
  have opened := checked_opening z bs k f p allowance parse hit
  change laneDecide k.lane.lay k.lane.idx k.lane.bits k.lane.dk.cs k.lane.key (v1LaneGamma (f.folds+1)) f.folded f.witness = true at opened
  change _ ∧ (laneDecide k.lane.lay k.lane.idx k.lane.bits k.lane.dk.cs k.lane.key (v1LaneGamma (f.folds+1)) v f.witness = true ↔ _)
  simp only [laneDecide,Bool.and_eq_true,decide_eq_true_eq,withTab] at opened ⊢
  have repl := replace_commitment p f.folded v j early same
  rw [←repl] at opened
  have row : CheckpointInnerPrefix.rowSum k v f.witness = v.e := by
    simpa only [CheckpointInnerPrefix.rowSum,laneRowsC] using opened.1.2
  refine ⟨row,fun h => opened.1.1.symm.trans h.1.1,fun eq => ⟨⟨opened.1.1.trans eq,?_⟩,opened.2⟩⟩
  simpa only [CheckpointInnerPrefix.rowSum] using row

theorem joined_row_or_late (h : CheckpointPresetReturn.History) (z : Kind14History.Seed) (bs : List Bool)
    (k : KeyInput) (f : FoldClaim k.lane.types) (v : FramedStateHash.Running) (p : Equiv.Perm Block) (allowance : ℕ)
    (parse : read z bs = some ⟨k,f⟩) (hit : (CheckpointSetupFold.bytesCheck z allowance bs).run p = true)
    (out : evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k f) = some v)
    (join : CheckpointDigestProjection.JoinedDigests h p f.folded v) :
    (f.folded.cm ≠ v.cm ∧ CheckpointInnerPrefix.rowSum k v f.witness = v.e ∧
      ¬(k.app.relation (List.ofFn k.seed)).running (f.folds+1) v f.witness) ∨
      PresetJoin h ((digest f.folded).trace p) ((digest v).trace p) (fun j => j = 89 ∨ j = 90) := by
  obtain ⟨l,r,x,y,c,L,R,size,ne,cap,lm,rm,le⟩ := join
  by_cases early : l.length ≤ 88
  · have same : ((digest f.folded).trace p).drop (l.length+1) = ((digest v).trace p).drop (l.length+1) := by
      rw [L,R,List.drop_append,List.drop_append]
      simp [size,List.drop_eq_nil_of_le (by omega : l.length ≤ r.length + 1)]
    have rows := checked_row z bs k f p allowance _ v parse hit early same
    obtain ⟨k',f',v',parse',out',diff,_⟩ := CheckpointComputeTrace.bytes_coverage z bs p allowance hit
    rw [parse] at parse'
    cases parse'
    rw [out] at out'
    cases out'
    have cm : f.folded.cm ≠ v.cm := by
      intro eq
      have identical := replace_commitment p f.folded v l.length early same
      rw [eq] at identical
      exact diff identical.symm
    exact .inl ⟨cm,rows.1,fun yes => cm (rows.2.mp yes)⟩
  · exact .inr ⟨l,r,x,y,c,L,R,size,ne,cap,lm,rm,by omega⟩

end ProtogaLattice.Exec.IVC.CheckpointJoinedRow
