import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowPrediction

/-! # The two replay misses and the first-visit prediction charge -/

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
local notation "Lab" => labels a seed A slack m
local notation "D" => dropped a seed A slack m
local notation "out" => run a seed A slack m n
attribute [local irreducible] result retained invalidLabel joinForks

noncomputable def failure :=
  match P i with
  | none => indicator (result A (environment a seed i.1)).isSome
  | some h => 𝔼 t, indicator (out h i t = none)

theorem drop_pos : 0 ≤ D i := by unfold dropped indicator; split <;> norm_num

theorem per_trial (hit : P i = some k) (t : T k) :
    indicator (out k i t = none) ≤
      D i + ((S k t).1.map fun j => D j.val).getD 0 +
        Retry.miss (repeatsAt V Lab k (Lab i)) (S k t).1 := by
  rw [run_eq a seed A slack m n k i t hit]
  cases found : (S k t).1 with
  | none =>
    simp only [Option.bind_none,Option.map_none,Option.getD_none,add_zero,Retry.miss,indicator,ite_true]
    exact le_add_of_nonneg_left (drop_pos a seed A slack m i)
  | some j =>
    have second := seek_selected V P n k t j found
    have pos : 0 ≤ Retry.miss (repeatsAt V Lab k (Lab i)) (some j) := by
      rw [Retry.miss]; split <;> norm_num
    have left := drop_pos a seed A slack m i
    have right := drop_pos a seed A slack m j.val
    simp only [Option.bind_some,Option.map_some,Option.getD_some]
    cases one : R i with
    | none =>
      obtain ⟨r,yes,_⟩ := (selected_row a seed A slack m k i).mp hit
      have paid : D i = 1 := by simp [dropped,initial,one,yes,indicator]
      simp only [paid,Option.bind_none,indicator,ite_true]
      exact le_add_of_le_of_nonneg (le_add_of_nonneg_right right) pos
    | some u =>
      cases two : R j.val with
      | none =>
        obtain ⟨r,yes,_⟩ := (selected_row a seed A slack m k j.val).mp second
        have paid : D j.val = 1 := by simp [dropped,initial,two,yes,indicator]
        simp only [paid,Option.bind_none,Option.bind_some,indicator,ite_true]
        exact le_add_of_le_of_nonneg (le_add_of_nonneg_left left) pos
      | some v =>
        refine le_add_of_nonneg_of_le (add_nonneg left right) ?_
        unfold indicator
        split
        next miss =>
          obtain ⟨bad,eq⟩ := join_miss u v miss
          simp [Retry.miss,repeatsAt,sameLabel,labels,one,two,bad,eq]
        next => exact pos

theorem active_pool {Ω K : Type} [Fintype Ω] (visits : Ω → Finset K) (h : K) (j : Ω)
    (mem : h ∈ visits j) : Nonempty ↥(pool visits h) :=
  ⟨⟨j,mem_filter.mpr ⟨mem_univ _,mem⟩⟩⟩

theorem per_sample :
    failure a seed A slack m n i ≤ D i + atReturn P (landedCost V P D n) i +
      atReturn P (unresolved V P Lab n) i := by
  unfold failure atReturn
  cases hit : P i with
  | none =>
    have gone : R i = none := by
      cases h : R i with
      | none => rfl
      | some u => rw [retained_pick a seed A slack m i u h] at hit; contradiction
    simp [dropped,initial,gone]
  | some h =>
    have live : Nonempty ↥(pool V h) :=
      active_pool V h i (cover a seed A slack m i h hit)
    simp only [Option.map_some,Option.getD_some,landedCost,unresolved]
    refine le_trans (expect_le_expect fun t _ => per_trial a seed A slack m n h i hit t) ?_
    rw [expect_add_distrib,expect_add_distrib,Fintype.expect_const]

noncomputable def loss (N slack m n : ℕ) :=
  2 * replayLoss N m slack + (N * (1/((n:ℝ)+1)) + predictionFee N)

variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Params.v1Modulus^5)
include budget room

theorem failure_bound : (𝔼 j, failure a seed A slack m n j) ≤ loss N slack m n := by
  refine (expect_le_expect fun j _ => per_sample a seed A slack m n j).trans ?_
  rw [expect_add_distrib,expect_add_distrib,loss,two_mul]
  have drop := drop_bound a seed A slack m N budget room
  exact add_le_add (add_le_add drop ((seek_transport V P (cover a seed A slack m) D
    (drop_pos a seed A slack m) n).trans drop)) (repeat_bound a seed A slack m n N budget room)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows
