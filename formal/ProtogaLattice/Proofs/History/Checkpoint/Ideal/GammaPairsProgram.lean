import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaCache

/-! # Saved ring fork data and trace lengths under the original forward permutation -/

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
open Lazy (Saved saveFork)
variable (t : Retry.Tape E n) (b : Bits slack m)
local notation "read" => reading a seed A slack m b
local notation "start" => cached a seed A n t
local notation "land" => landing a seed A n

noncomputable def finishPair (cache : Option Cache) :
    OracleComp Block Block (Option (Saved a seed × Saved a seed)) :=
  match cache with
  | none => .pure none
  | some (old,g) => (read).bind fun first => together first <$> replay old g (read)

noncomputable def forkProgram :=
  (start).bind (finishPair a seed A slack m b)

variable (p : World)

private theorem save_both (x y : Option (Fork a seed A)) :
    together (x.map saveFork) (y.map saveFork) =
      (together x y).map (Prod.map saveFork saveFork) := by
  cases x <;> cases y <;> rfl

theorem fork_run :
    (forkProgram a seed A slack m n t b).run p =
      (paired a seed A slack m n p t b).map (Prod.map saveFork saveFork) := by
  rw [forkProgram,OracleComp.run_bind,paired]
  cases h : land p t with
  | none =>
    rw [(cache_none a seed A n t p).mpr h]
    rfl
  | some q =>
    obtain ⟨x,g,cache,eq⟩ := cache_some a seed A n t p q h
    obtain ⟨_,_,_,_,clean,other,_⟩ := landing_rows a seed A n p t q h
    rw [cache,finishPair,OracleComp.run_bind,OracleComp.run_map,replay_run,eq,
      reading_run a seed A slack m b p clean,reading_run a seed A slack m b q other]
    exact save_both a seed A _ _

noncomputable def readCost (q : World) : ℕ :=
  if escape a seed A q then 0 else ((read).trace q).length

local notation "bill" => readCost a seed A slack m b

theorem fork_trace :
    ((forkProgram a seed A slack m n t b).trace p).length =
      ((program a seed A n t).trace p).length +
      ((land p t).map (fun q => bill p + bill q)).getD 0 := by
  rw [forkProgram,OracleComp.trace_bind,cached_trace,List.length_append]
  cases h : land p t with
  | none =>
    rw [(cache_none a seed A n t p).mpr h]
    rfl
  | some q =>
    obtain ⟨x,g,cache,eq⟩ := cache_some a seed A n t p q h
    obtain ⟨_,_,_,_,clean,other,_⟩ := landing_rows a seed A n p t q h
    rw [cache,finishPair,OracleComp.trace_bind,List.length_append,OracleComp.trace_map,replay_length,eq]
    simp only [Option.map_some,Option.getD_some,readCost,ite_eq_right clean,ite_eq_right other]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
