import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RandomOutput

/-! # Witness and collision events restricted to completed gamma returns -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointGamma (E)
open Lazy (Word Source)
open Restoration (GammaWords decodeTape gammaLimit gammaClock finiteLoss)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d L B s h : ℕ)
open Lazy.Delivery (Opens Solved Collides witnesses reportBytes)
variable (ticks : ℕ)
local notation "runBoth" => randomRun a seed A slack m n N d L B s h
attribute [local irreducible] result Finset.expect randomRun compact Opens Solved Collides

def pairedReport {X Y : Type} : Option (Option X × Option (Option Y)) → Option Y
  | some (some _,some e) => e
  | _ => none

theorem paired_iff {X Y : Type} (out : Option (Option X × Option (Option Y))) (y : Y) :
    pairedReport out = some y ↔ ∃ x, out = some (some x,some (some y)) := by
  rcases out with _ | ⟨_|x,_|z⟩ <;> simp [pairedReport]

noncomputable def randomRate (event : Event a seed) :=
  𝔼 p : World, 𝔼 w, indicator
    (event (result A (environment a seed p)) (pairedReport (runBoth p w ticks)))

local notation "mass" => randomRate a seed A slack m n N d L B s h ticks
variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
include budget

theorem random_partition :
    (𝔼 p : World, 𝔼 w, indicator (∃ g e, runBoth p w ticks = some (some g,some (some e)))) =
      mass (fun r e => Opens r (witnesses e)) +
      mass (fun _ e => Solved seed (reportBytes e)) +
      mass (fun r e => Collides r (reportBytes e)) := by
  unfold randomRate
  rw [← expect_add_distrib,← expect_add_distrib]
  refine expect_congr rfl fun p _ => ?_
  rw [← expect_add_distrib,← expect_add_distrib]
  refine expect_congr rfl fun w _ => ?_
  have iff : (∃ g e, runBoth p w ticks = some (some g,some (some e))) ↔
      (pairedReport (runBoth p w ticks)).isSome := by
    rw [Option.isSome_iff_exists]
    simp only [paired_iff]
    exact exists_comm
  rw [iff]
  cases out : pairedReport (runBoth p w ticks) with
  | none => simp [witnesses,reportBytes,Lazy.Delivery.no_kernel,Lazy.Delivery.no_opening,
      Lazy.Delivery.no_digest,indicator]
  | some e =>
    obtain ⟨g,hit⟩ := (paired_iff _ _).mp out
    have ok := (random_parts a seed A slack m n N d L B s h budget p w ticks g e hit).2
    obtain ⟨b,x,hx⟩ := compact_support a seed A slack m n N d L p B _ _ ok
    have eq := classify a seed A slack m n N d (p,b) L x
    dsimp only at eq
    rw [hx] at eq
    exact eq

theorem random_witnesses (room : N < Params.v1Modulus^5) (enough : randomLimit N n L B s h ≤ ticks) :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) -
      (limitedLoss N slack m n d L B + finiteLoss N s h) -
      mass (fun _ e => Solved seed (reportBytes e)) -
      mass (fun r e => Collides r (reportBytes e)) ≤
      mass (fun r e => Opens r (witnesses e)) := by
  have bound := random_success a seed A slack m n N d L B s h budget room ticks enough
  rw [random_partition a seed A slack m n N d L B s h ticks budget] at bound
  rw [sub_le_iff_le_add,sub_le_iff_le_add,add_right_comm]
  exact bound

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
