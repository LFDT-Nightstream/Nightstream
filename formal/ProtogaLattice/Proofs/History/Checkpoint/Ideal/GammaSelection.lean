import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LocalSelection

/-! # Recovering the selected initial visit from a single forward log -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointPermutation CheckpointBlockExposure
  CheckpointBlockWork
open CheckpointBlockChosen (World Producer checkedProgram)
open CheckpointReplayCache (record record_bound)

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
local notation "P" => forward (checkedProgram a seed A)
local notation "B" => CheckpointPairOracle.lower P

noncomputable def selection : RoK.OracleComp Block Block (Option VisitKey) :=
  (fun out => (indexed a seed out).1) <$> record B

theorem selection_run (p : World) : (selection a seed A).run p = selected a seed A p := by
  rw [selection,RoK.OracleComp.run_map,(CheckpointReplayCache.recorded p B).1]
  exact indexed_run a seed A p

theorem selection_bound (N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) :
    (selection a seed A).QueryBound N :=
  (record_bound ((mixed_bound a seed _ N budget).mapQuery (Sum.elim id id))).map

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
