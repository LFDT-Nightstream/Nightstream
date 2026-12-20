import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowCompact

/-! # Statement binding and predecessor recovery from the shorter tape -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open HistoryFoldCollision
open Lazy (Word)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d : ℕ)
local notation "report" => Option (ReturnProof a seed)
open Lazy.Delivery (Opens Solved Collides witnesses reportBytes)
variable (L : ℕ)
local notation "size" => reserve slack m d L
local notation "runBits" => compact a seed A slack m n N d L
attribute [local irreducible] program compact result Finset.expect

theorem compact_original (p : World) (B : ℕ) (t : Word B) (e : ReturnProof a seed)
    (out : runBits p B t = some (some e)) :
    ∃ r, result A (environment a seed p) = some r ∧ Proves (statement a seed r.1) e := by
  obtain ⟨b,z,h⟩ := compact_support a seed A slack m n N d L p B t _ out
  exact original a seed A slack m n N d (p,b) L z e h

theorem compact_mean (score : World → report → ℝ) :
    (𝔼 p : World, 𝔼 t, score p (runBits p size t).join) =
      𝔼 j : Sample slack m, 𝔼 t, score j.1 ((program a seed A slack m n N d L j.2 t).run j.1) := by
  rw [← univ_product_univ,expect_product]
  exact expect_congr rfl fun p _ => compact_law a seed A slack m n N d L p (score p)

noncomputable def compactRate (event : Event a seed) :=
  𝔼 p : World, 𝔼 t, indicator (event (result A (environment a seed p)) (runBits p size t).join)

local notation "mass" => compactRate a seed A slack m n N d L

theorem compact_rate (event : Event a seed) : mass event = rate a seed A slack m n N d L event :=
  compact_mean a seed A slack m n N d L fun p x =>
    indicator (event (result A (environment a seed p)) x)

variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Params.v1Modulus^5)
include budget room

theorem compact_success :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) - total N slack m n d L ≤
      𝔼 p : World, 𝔼 t, indicator (runBits p size t).join.isSome := by
  rw [compact_mean a seed A slack m n N d L (fun _ x => indicator x.isSome)]
  exact success_bound a seed A slack m n N d L budget room

theorem compact_witnesses :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) - total N slack m n d L -
      mass (fun _ e => Solved seed (reportBytes e)) -
      mass (fun r e => Collides r (reportBytes e)) ≤
        mass (fun r e => Opens r (witnesses e)) := by
  simp only [compact_rate]
  exact witnesses_bound a seed A slack m n N d L budget room

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
