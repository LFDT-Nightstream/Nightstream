import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaPairsCost
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PredictedLoss

/-! # Evidence for the original accepted row and equality of invalid candidates on a miss -/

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

open CheckpointInitialBlock (rawInput)
open CheckpointRoundCausal (ch)
open CheckpointBlockLeaf (leafOracle)
open Lazy (Saved saveFork joinSaved join_saved)
open HistoryFoldCollision

local notation "driver" => forkProgram a seed A slack m n
local notation "pairs" => paired a seed A slack m n
local notation "keep" => retained a seed A slack m

noncomputable def report (t : Retry.Tape E n) (b : Bits slack m) :=
  (fun saved => saved.bind fun z => joinSaved z.1 z.2) <$> (driver) t b

variable (t : Retry.Tape E n) (b : Bits slack m) (p : World)

theorem report_trace :
    (report a seed A slack m n t b).trace p = ((driver) t b).trace p :=
  RoK.OracleComp.trace_map ..

theorem report_run :
    (report a seed A slack m n t b).run p =
      (pairs p t b).bind fun z => joinForks z.1 z.2 := by
  rw [report,RoK.OracleComp.run_map,fork_run]
  cases pairs p t b with
  | none => rfl
  | some z => exact join_saved z.1 z.2

theorem report_sound (e : ReturnProof a seed)
    (hit : (report a seed A slack m n t b).run p = some e) :
    ∃ r, result A (environment a seed p) = some r ∧ Proves (statement a seed r.1) e := by
  rw [report_run] at hit
  obtain ⟨⟨u,v⟩,got,out⟩ := Option.bind_eq_some_iff.mp hit
  obtain ⟨_,_,one,_,compatible,_⟩ := paired_rows a seed A slack m n p t b u v got
  exact ⟨u.val.first,(retained_origin a seed A slack m (p,b) u one).2.1,join_sound u v compatible e out⟩

theorem fork_saved (x y : Saved a seed) (hit : ((driver) t b).run p = some (x,y)) :
    ∃ (q : World) (u v : Fork a seed A),
      landing a seed A n p t = some q ∧
      u.val.original = environment a seed p ∧ v.val.original = environment a seed q ∧
      x = saveFork u ∧ y = saveFork v ∧ Compatible u v ∧
      (let c := ch a seed (leafOracle a seed p) u.val.first.1
       let d := ch a seed (leafOracle a seed q) v.val.first.1
       d.α = c.α ∧ d.βlo = c.βlo ∧ c.γ ≠ d.γ) ∧
      (joinSaved x y = none → (invalidLabel u).isSome ∧ invalidLabel v = invalidLabel u) := by
  rw [fork_run] at hit
  obtain ⟨⟨u,v⟩,got,eq⟩ := Option.map_eq_some_iff.mp hit
  obtain ⟨q,land,one,two,compatible,draws⟩ := paired_rows a seed A slack m n p t b u v got
  obtain ⟨left,right⟩ := Prod.mk.inj (show (saveFork u,saveFork v) = (x,y) from eq)
  refine ⟨q,u,v,land,(retained_origin a seed A slack m (p,b) u one).2.2.1,
    (retained_origin a seed A slack m (q,b) v two).2.2.1,left.symm,right.symm,compatible,draws,?_⟩
  rw [← left,← right,join_saved]
  exact join_miss u v

variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Params.v1Modulus^5)

include budget room in
theorem fork_loss :
    (𝔼 w : World, 𝔼 s, 𝔼 bits, indicator ((result A (environment a seed w)).isSome ∧
      ((driver) s bits).run w = none)) ≤ pairLoss N m n slack := by
  simp only [fork_run,Option.map_eq_none_iff]
  exact pair_loss a seed A slack m n N budget room

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
