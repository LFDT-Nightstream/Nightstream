import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowCap
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReturnPartition

/-! # Witness recovery after charging both kinds of collision on the same trial -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer escape)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open HistoryFoldCollision
open Restoration (selection selection_run select_iff reading reading_run)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n : ℕ)
local notation "V" => visited a seed A slack m
local notation "R" => retained a seed A slack m
local notation "P" => pick a seed A slack m
local notation "T" => ReturnTape a seed A slack m n
local notation "S" => seek V P n
variable (k : VisitKey) (i : Sample slack m)
open Lazy.Delivery (Opens Solved Collides witnesses reportBytes row_partition FromRow)
attribute [local irreducible] result within Opens Solved Collides Finset.expect
variable (L : ℕ)
local notation "original" => result A (environment a seed (Prod.fst i))
local notation "answer" => within a seed A slack m n

abbrev Event (a : Application) (seed : List UInt8) :=
  Option (Submission a seed) → Option (ReturnProof a seed) → Prop

noncomputable def chance (event : Event a seed) :=
  𝔼 j, atReturn P (fun h z => 𝔼 t, indicator
    (event (result A (environment a seed z.1)) (answer h z L t))) j

local notation "rate" => chance a seed A slack m n L

theorem split_score (hit : P i = some k) (t : T k) :
    let e := answer k i L t
    indicator e.isSome = indicator (Opens (original) (witnesses e)) +
      indicator (Solved seed (reportBytes e)) + indicator (Collides (original) (reportBytes e)) := by
  intro e
  have valid : FromRow (original) e :=
    fun u out => (delivered a seed A slack m n k i L t hit u out).2
  have eq := row_partition (original) e valid
  obtain ⟨r,yes,_⟩ := (selected_row a seed A slack m k i).mp hit
  have isSome : (original).isSome = true := by rw [yes]; rfl
  simp only [isSome,true_and] at eq
  have inv : indicator (¬Opens (original) (witnesses e)) =
      1 - indicator (Opens (original) (witnesses e)) := by
    unfold indicator
    by_cases good : Opens (original) (witnesses e) <;> simp [good]
  have comp : indicator e.isSome = 1 - indicator (e = none) := by
    cases e <;> simp [indicator]
  linarith only [eq,inv,comp]

theorem partition :
    (𝔼 j, success a seed A slack m n j L) =
      rate (fun row e => Opens row (witnesses e)) +
      rate (fun _ e => Solved seed (reportBytes e)) +
      rate (fun row e => Collides row (reportBytes e)) := by
  unfold chance
  rw [← expect_add_distrib,← expect_add_distrib]
  refine expect_congr rfl fun j _ => ?_
  unfold success atReturn
  cases hit : P j with
  | none => simp
  | some h =>
    simp only [Option.map_some,Option.getD_some]
    rw [← expect_add_distrib,← expect_add_distrib]
    exact expect_congr rfl fun t _ => split_score a seed A slack m n h j L hit t

variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Params.v1Modulus^5)
include budget room

theorem witness_bound :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) - charge N slack m n L -
      rate (fun _ e => Solved seed (reportBytes e)) -
      rate (fun row e => Collides row (reportBytes e)) ≤
        rate (fun row e => Opens row (witnesses e)) := by
  have bound := success_bound a seed A slack m n L N budget room
  rw [partition] at bound
  rw [sub_le_iff_le_add,sub_le_iff_le_add,add_right_comm]
  exact bound

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows
