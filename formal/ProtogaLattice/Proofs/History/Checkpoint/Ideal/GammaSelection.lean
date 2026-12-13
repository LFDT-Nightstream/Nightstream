import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaRetry
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.CompleteLog
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ObservedPrefix
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Reuse

/-! # Recovering the selected initial visit from a single forward log -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointPermutation CheckpointBlockExposure
  CheckpointBlockWork
open CheckpointBlockChosen (World Producer checkedProgram escape)
open CheckpointPairOracle (lower_law of_lowered)
open CheckpointReplayCache (record record_bound)
open RoK.PermQuery (answer)

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
local notation "P" => forward (checkedProgram a seed A)
local notation "B" => CheckpointPairOracle.lower P

noncomputable def selection : RoK.OracleComp Block Block (Option VisitKey) :=
  (fun out => selected a seed A (Lazy.extend out.2)) <$> record B

theorem selection_run (p : World) : (selection a seed A).run p = selected a seed A p := by
  rw [selection,RoK.OracleComp.run_map,(CheckpointReplayCache.recorded p B).1]
  let q := Lazy.extend ((B).trace p)
  have log := Lazy.same_forward (checkedProgram a seed A) p q
    (Lazy.extend_agrees (p := p) fun _ he => (RoK.OracleComp.eq_of_mem_trace he).symm)
  have read (w : World) : (B).run w = result A (environment a seed w) :=
    (lower_law w (of_lowered _)).1.trans (forward_result a seed A w)
  have same : result A (environment a seed q) = result A (environment a seed p) :=
    (read q).symm.trans ((congrArg Prod.fst (Lazy.record_extend B p)).trans (read p))
  have clean : escape a seed A q = escape a seed A p := by rw [escape,escape,log]
  change selected a seed A q = selected a seed A p
  apply Option.ext
  intro k
  rw [select_iff,select_iff,same,clean]
  refine exists_congr fun r => and_congr_right fun hit => and_congr_right fun ok => ?_
  rw [Lazy.key_from_log a seed A p q r log hit ok]

theorem selection_bound (N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) :
    (selection a seed A).QueryBound N :=
  (record_bound ((mixed_bound a seed _ N budget).mapQuery (Sum.elim id id))).map

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
