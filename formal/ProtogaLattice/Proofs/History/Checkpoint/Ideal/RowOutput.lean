import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowBound
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowWitness

/-! # Both predecessor openings after finite sampling and two explicit collision charges -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer escape)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointPermutation (Block)
open CheckpointPairFuel (limit)
open CheckpointFullOutput (blockCodec)
open HistoryFoldCollision FinalResponse
open Restoration (selection reading)
open Lazy (Saved joinSaved)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d : ℕ)
local notation "V" => visited a seed A slack m
local notation "P" => pick a seed A slack m
local notation "front" => scan a seed A slack m
local notation "back" => replay a seed A slack m
local notation "readAt" => read a seed A slack m
variable (k : VisitKey) (i : Sample slack m)
local notation "obs" => snapshot a seed A slack m k
local notation "coins" => Coins slack m N d
local notation "privateDraw" => draw a seed A slack m N d k
local notation "searchAt" => seek V P n k
local notation "T" => ReturnTape a seed A slack m n k
open Lazy.Delivery (Opens Solved Collides witnesses reportBytes no_kernel no_opening no_digest)
attribute [local irreducible] result program within Finset.expect
variable (L : ℕ)
local notation "driver" => program a seed A slack m n N d L
local notation "row" => result A (environment a seed (Prod.fst i))

noncomputable def rate (event : Event a seed) :=
  𝔼 j : Sample slack m, 𝔼 t, indicator
    (event (result A (environment a seed j.1)) (((driver) j.2 t).run j.1))

local notation "mass" => rate a seed A slack m n N d L

theorem classify (u : Retry.Tape coins n) :
    let e := ((driver) i.2 u).run i.1
    indicator e.isSome = indicator (Opens (row) (witnesses e)) +
      indicator (Solved seed (reportBytes e)) + indicator (Collides (row) (reportBytes e)) := by
  dsimp only
  cases out : ((driver) i.2 u).run i.1 with
  | none => simp [witnesses,reportBytes,no_kernel,no_opening,no_digest,indicator]
  | some e =>
    obtain ⟨h,hit,t,eq⟩ := lift_report a seed A slack m n N d i L u e out
    have checked := split_score a seed A slack m n h i L hit t
    dsimp only at checked
    rw [eq] at checked
    exact checked

theorem partition :
    (𝔼 j : Sample slack m, 𝔼 t, indicator (((driver) j.2 t).run j.1).isSome) =
      mass (fun r e => Opens r (witnesses e)) +
      mass (fun _ e => Solved seed (reportBytes e)) +
      mass (fun r e => Collides r (reportBytes e)) := by
  unfold rate
  rw [← expect_add_distrib,← expect_add_distrib]
  refine expect_congr rfl fun j _ => ?_
  rw [← expect_add_distrib,← expect_add_distrib]
  exact expect_congr rfl fun t _ => classify a seed A slack m n N d j L t

theorem witnesses_bound (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) - total N slack m n d L -
      mass (fun _ e => Solved seed (reportBytes e)) -
      mass (fun r e => Collides r (reportBytes e)) ≤
        mass (fun r e => Opens r (witnesses e)) := by
  have bound := success_bound a seed A slack m n N d L budget room
  rw [partition] at bound
  rw [sub_le_iff_le_add,sub_le_iff_le_add,add_right_comm]
  exact bound

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
