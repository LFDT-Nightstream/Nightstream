import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaPairsRate

/-! # Reusing the original six outputs for the second final fork -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer escape)
open CheckpointGamma (E)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] retained result certificate candidate joinForks
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (slack m n : ℕ)

open CheckpointPermutation (Block)
open CheckpointInitialWalk (path)
open RoK (OracleComp)

theorem replay_length {α : Type} (x : Block) (p : World) (g : E) (C : OracleComp Block Block α) :
    ((replay (path p x) g C).trace p).length = (C.trace (edit x p g)).length := by
  induction C with
  | pure => rfl
  | query y next ih => exact congrArg Nat.succ (ih (edit x p g y))

abbrev Cache := (Fin 6 → Block) × E

variable (t : Retry.Tape E n) (p : World)

noncomputable def cached : OracleComp Block Block (Option Cache) :=
  (selection a seed A).bind fun
    | none => .pure none
    | some k => (setup k.1).bind fun cache =>
      (fun out => out.1.map (cache,·)) <$> resume a seed A n t k cache

theorem cached_trace :
    (cached a seed A n t).trace p = (program a seed A n t).trace p := by
  rw [cached,program,OracleComp.trace_bind,OracleComp.trace_bind]
  cases (selection a seed A).run p with
  | none => rfl
  | some k => simp only [OracleComp.trace_bind,OracleComp.trace_map]

theorem cached_run :
    (cached a seed A n t).run p = (selected a seed A p).bind fun k =>
      ((attempt a seed A n p t).1.map (path p k.1,·)) := by
  rw [← program_run,cached,program,OracleComp.run_bind,OracleComp.run_bind,selection_run]
  cases selected a seed A p with
  | none => rfl
  | some k => simp only [OracleComp.run_bind,OracleComp.run_map,setup_run,Option.bind_some]

theorem cache_none :
    (cached a seed A n t).run p = none ↔ landing a seed A n p t = none := by
  rw [cached_run,landing]
  cases selected a seed A p <;> simp

theorem cache_some (q : World) (hit : landing a seed A n p t = some q) :
    ∃ x g, (cached a seed A n t).run p = some (path p x,g) ∧ edit x p g = q := by
  obtain ⟨k,g,sel,h,eq⟩ := landing_some a seed A n p t q hit
  refine ⟨k.1,g,?_,eq⟩
  rw [cached_run,sel,h]
  rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
