import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowBitTail

/-! # Report and witness probabilities at the actual bit limit -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open Lazy (Source Word)
open HistoryFoldCollision
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d L B : ℕ)
local notation "u" => 320+slack
local notation "v" => 1024*d
local notation "tree" => requests a seed A slack m n N d L
local notation "runBits" => compact a seed A slack m n N d L
local notation "size" => reserve slack m d L
attribute [local irreducible] result Finset.expect requests compact program reserve
open Lazy.Delivery (Opens Solved Collides witnesses reportBytes)

noncomputable def limitedRate (event : Event a seed) :=
  𝔼 p : World, 𝔼 t, indicator (event (result A (environment a seed p)) (runBits p B t).join)

local notation "mass" => limitedRate a seed A slack m n N d L B

theorem limited_partition :
    (𝔼 p : World, 𝔼 t, indicator (runBits p B t).join.isSome) =
      mass (fun r e => Opens r (witnesses e)) +
      mass (fun _ e => Solved seed (reportBytes e)) +
      mass (fun r e => Collides r (reportBytes e)) := by
  unfold limitedRate
  rw [← expect_add_distrib,← expect_add_distrib]
  refine expect_congr rfl fun p _ => ?_
  rw [← expect_add_distrib,← expect_add_distrib]
  refine expect_congr rfl fun t _ => ?_
  cases out : runBits p B t with
  | none => simp [witnesses,reportBytes,Lazy.Delivery.no_kernel,Lazy.Delivery.no_opening,
      Lazy.Delivery.no_digest,indicator]
  | some z =>
    obtain ⟨b,x,h⟩ := compact_support a seed A slack m n N d L p B t z out
    have eq := classify a seed A slack m n N d (p,b) L x
    dsimp only at eq
    rw [h] at eq
    exact eq

noncomputable def limitedLoss (N slack m n d L B : ℕ) :=
  total N slack m n d L + bitLoss N m slack d B

variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Params.v1Modulus^5)
include budget room

theorem limited_success :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) - limitedLoss N slack m n d L B ≤
      𝔼 p : World, 𝔼 t, indicator (runBits p B t).join.isSome := by
  have step := expect_le_expect (s := univ) fun p _ =>
    report_change a seed A slack m n N d L B p (fun z => z.isSome) (by simp)
  rw [expect_add_distrib] at step
  rw [limitedLoss,← sub_sub,sub_le_iff_le_add]
  exact (compact_success a seed A slack m n N d L budget room).trans
    (step.trans (add_le_add le_rfl (exhaustion_bound a seed A slack m n N d L B budget room)))

theorem limited_witnesses :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) - limitedLoss N slack m n d L B -
      mass (fun _ e => Solved seed (reportBytes e)) -
      mass (fun r e => Collides r (reportBytes e)) ≤
        mass (fun r e => Opens r (witnesses e)) := by
  have bound := limited_success a seed A slack m n N d L B budget room
  rw [limited_partition] at bound
  rw [sub_le_iff_le_add,sub_le_iff_le_add,add_right_comm]
  exact bound

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
