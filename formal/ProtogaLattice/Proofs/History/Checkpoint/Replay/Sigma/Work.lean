import ProtogaLattice.Proofs.History.Checkpoint.Block.Work
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Sigma.Block

/-! # Primitive calls to find an accepted file’s sigma checkpoint -/

namespace ProtogaLattice.Exec.IVC.CheckpointSigmaWork
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryCheckpointBytes
open CheckpointPermutation CheckpointBlockExposure CheckpointBlockWork OracleComp OracleSpec RoK.SelectedCheckpoint

variable (a : Application) (seed : List UInt8)

noncomputable def sigmaProgram (f : File a seed) : Program Block Block :=
  ((fun out => out.1.block) <$> CheckpointSigmaBlock.program a seed f).mapQuery Sum.inl

noncomputable def sigmaCalls (f : File a seed) := addressCalls (CheckpointSigmaBlock.absorbedOps a seed f)

theorem sigma_value (p : Equiv.Perm Block) (f : File a seed) :
    (sigmaProgram a seed f).run (RoK.PermQuery.answer p) = CheckpointSigmaBlock.rawInput a seed f p := by
  rw [sigmaProgram,RoK.OracleComp.run_mapQuery,RoK.OracleComp.run_map]
  rfl

theorem sigma_bound (f : File a seed) : (sigmaProgram a seed f).QueryBound (sigmaCalls a seed f) :=
  ((RoK.Duplex.queryBound_run _ _).map).mapQuery _

theorem accepted_cost (p : Equiv.Perm Block) (A : OracleComp Mixed (Option (Submission a seed)))
    (r : Submission a seed) (returned : evalWithAnswerFn (answers p) (simulateQ (lower a seed) A) = some r)
    (accepted : checkedUnder a seed (LaneReplyFork.withOracle (a.lane seed).xof
      (Duplex.oracle ⟨p⟩ (tag a seed))) r.1 r.2) :
    let B := simulateQ (lower a seed) (guard a seed (verified a seed A))
    let x := CheckpointSigmaBlock.rawInput a seed r.1 p
    let cost := fun q => mixedCost a seed q A
    ∃ s : Site Block (Option (Submission a seed)),
      (replayAt a seed (sigmaProgram a seed) A).run (RoK.PermQuery.answer p) = some (x,.found s) ∧
      ((replayAt a seed (sigmaProgram a seed) A).trace (RoK.PermQuery.answer p)).length ≤ 2 * cost p + sigmaCalls a seed r.1 ∧
      ∀ q : Equiv.Perm Block, RoK.Agrees q s.before →
        s.before.length + (1 + ((s.next (q x)).trace (RoK.PermQuery.answer q)).length) =
          (runLog (answers q) B).length ∧ (runLog (answers q) B).length ≤ cost q := by
  intro B x cost
  have got := (verified_row a seed p A r).mpr ⟨returned,accepted⟩
  obtain ⟨site,located,old,_,_,same⟩ := CheckpointSigmaBlock.returned_site a seed p (verified a seed A) r got
  have produced : (forward B).run (RoK.PermQuery.answer p) = some r :=
    (forward_run p B).trans ((guard_value a seed p _).trans got)
  exact ⟨site,found_cost a seed (sigmaProgram a seed) (sigmaCalls a seed) p A r produced x site
    (sigma_value a seed p r.1) (sigma_bound a seed r.1) old located (fun q ok => (same q ok).2)⟩

end ProtogaLattice.Exec.IVC.CheckpointSigmaWork
