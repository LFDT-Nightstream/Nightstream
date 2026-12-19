import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaBudget

/-! # A single forward replay with the next gamma in the additive group -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointGamma (E)
open CheckpointPermutation (Block)
open CheckpointInitialWalk (FreshProfile profile)
open CheckpointInitialUniform (pack)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
local notation "pick" => selected a seed A

noncomputable def step : RoK.OracleComp Block Block (Option E × ℕ) :=
  (selection a seed A).bind fun
    | none => .pure (none,0)
    | some k => (setup k.1).bind fun cache =>
      let g := (pack (fun i => (cache i).1)).2.2.1
      resume a seed A 1 (g+1,()) k cache

variable (p : World)

noncomputable def nextTape : Retry.Tape E 1 :=
  match pick p with
  | none => (0,())
  | some k => (gammaAt k.1 p + 1,())

local notation "runStep" => step a seed A
local notation "tape" => nextTape a seed A p
attribute [local irreducible] resume selection selected

theorem step_view :
    ((runStep).run p,(runStep).trace p) =
      ((program a seed A 1 tape).run p,(program a seed A 1 tape).trace p) := by
  simp only [step,program,RoK.OracleComp.run_bind,RoK.OracleComp.trace_bind,selection_run,nextTape]
  cases pick p with
  | none => rfl
  | some k =>
    simp only [RoK.OracleComp.run_bind,RoK.OracleComp.trace_bind,setup_run]
    rfl

theorem step_queries (N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) :
    ((runStep).trace p).length ≤ 2*N + 6 := by
  have logs := congrArg Prod.snd (step_view a seed A p)
  dsimp only at logs
  rw [logs]
  have bound := worst_queries a seed A 1 N budget p tape
  simpa only [one_mul,two_mul,Nat.add_right_comm N 6 N] using bound

theorem step_hit (k : VisitKey) (hit : pick p = some k)
    (good : FreshProfile k.2 k.1 (profile p k.1))
    (again : pick (edit k.1 p (gammaAt k.1 p + 1)) = some k) :
    (runStep).run p = (some (gammaAt k.1 p + 1),1) := by
  have out := congrArg Prod.fst (step_view a seed A p)
  change (runStep).run p = (program a seed A 1 tape).run p at out
  have ne : gammaAt k.1 p ≠ gammaAt k.1 p + 1 := by simp
  rw [out,program_run,attempt,nextTape,hit]
  simp only [retryAt,ite_eq_left good,Retry.search,trial,reached,again,distinctReturn]
  simp [ne]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
