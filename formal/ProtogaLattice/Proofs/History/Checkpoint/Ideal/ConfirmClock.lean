import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConfirmCost

/-! # Reserve the confirmation allowance and preserve the sampled gamma on every joint hit -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype HistoryFoldCollision
open CheckpointBlockChosen (World Producer escape)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointGamma (E)
open CheckpointInitialBlock (rawInput)
open Lazy (Word)
open Restoration (confirmLimit confirmClock prioritize edit)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d L B s h : ℕ)
local notation "base" => randomRun a seed A slack m n N d L B s h

def confirmedLimit (N n L B s h : ℕ) := confirmLimit N + randomLimit N n L B s h

variable (p : World) (w : Word (randomWidth B s h))

noncomputable def confirmedRun : ℕ → Option (Option (E × ReturnProof a seed)) :=
  Restoration.pay (confirmLimit N) fun left =>
    match base p w left with
    | none => none
    | some (some g,some (some e)) =>
      some <$> confirmClock a seed A g e p (confirmLimit N)
    | some _ => some none

local notation "checked" => confirmedRun a seed A slack m n N d L B s h p w
attribute [local irreducible] result randomRun prioritize confirmLimit
variable (ticks : ℕ) (g : E) (e : ReturnProof a seed)

variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
include budget

theorem confirmed_source (out : checked ticks = some (some (g,e))) :
    confirmLimit N ≤ ticks ∧ ∃ old,
      base p w (ticks - confirmLimit N) = some (some g,some (some old)) := by
  rw [confirmedRun,Restoration.pay] at out
  split at out
  next room =>
    split at out
    · contradiction
    next g' old hit =>
      obtain ⟨_,got,eq⟩ := Option.map_eq_some_iff.mp out
      cases Option.some.inj eq
      rw [Restoration.confirm_clock a seed A g' old p N budget] at got
      obtain ⟨_,_,same⟩ := Option.map_eq_some_iff.mp got
      obtain ⟨rfl,_⟩ := Prod.mk.inj same
      exact ⟨room,old,hit⟩
    · cases out
  · contradiction

theorem confirmed_hit
    (hit : base p w ticks = some (some g,some (some e))) (r z : Submission a seed)
    (ok : result A (environment a seed p) = some r) (clean : ¬escape a seed A p)
    (other : result A (environment a seed (edit (rawInput a seed r.1 p) p g)) = some z) :
    checked (confirmLimit N + ticks) = some (some (g,prioritize a seed r z e)) := by
  rw [confirmedRun,Restoration.pay,ite_eq_left (Nat.le_add_right _ _),Nat.add_sub_cancel_left,hit]
  simp only [Restoration.confirm_clock a seed A g e p N budget,
    Restoration.confirm_run a seed A g e p r z ok clean other,Option.map_some]
  rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
