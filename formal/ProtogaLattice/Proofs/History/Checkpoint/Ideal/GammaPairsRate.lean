import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaPairs

/-! # Joint loss of two final ring forks on a shared private tape -/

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

local notation "dest" => landing a seed A n
local notation "keep" => retained a seed A slack m
local notation "both" => paired a seed A slack m n
local notation "miss" => dropped a seed A slack m
variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Params.v1Modulus^5)

include budget room in
theorem two_charges (value : World → Retry.Tape E n → ℝ) (base : World → Retry.Tape E n → ℝ)
    (cost : World → ℝ) (pos : ∀ p, 0 ≤ cost p) (B C : ℝ)
    (front : (𝔼 p, 𝔼 t, base p t) ≤ B) (back : (𝔼 p, cost p) ≤ C)
    (each : ∀ p t, value p t ≤ base p t + cost p + ((dest p t).map cost).getD 0) :
    (𝔼 p, 𝔼 t, value p t) ≤ B + 2*C := by
  rw [two_mul,← add_assoc]
  refine le_trans ?_ (add_le_add (add_le_add front back)
    ((landing_mean a seed A n N budget room cost pos).trans back))
  rw [← expect_add_distrib,← expect_add_distrib]
  refine expect_le_expect fun p _ => ?_
  rw [← Fintype.expect_const (ι := Retry.Tape E n) (cost p),← expect_add_distrib,← expect_add_distrib]
  exact expect_le_expect fun t _ => each p t

private theorem miss_pos (i : Sample slack m) : 0 ≤ miss i := by
  unfold dropped indicator
  split <;> norm_num

theorem pair_charge (p : World) (t : Retry.Tape E n) :
    (𝔼 b, indicator ((result A (environment a seed p)).isSome ∧ both p t b = none)) ≤
      indicator ((result A (environment a seed p)).isSome ∧ (attempt a seed A n p t).1 = none) +
      (𝔼 b, miss (p,b)) + ((dest p t).map (fun q => 𝔼 b, miss (q,b))).getD 0 := by
  rw [← landing_none]
  unfold paired
  cases land : dest p t with
  | none =>
    simp only [Option.bind_none,Fintype.expect_const,Option.map_none,Option.getD_none,add_zero]
    exact le_add_of_nonneg_right (expect_nonneg fun _ _ => miss_pos ..)
  | some q =>
    obtain ⟨r,s,one,two,_⟩ := landing_rows a seed A n p t q land
    simp only [Option.bind_some,Option.map_some,Option.getD_some,reduceCtorEq,and_false,
      show indicator False = 0 from ite_eq_right not_false,zero_add,← expect_add_distrib]
    refine expect_le_expect fun b _ => ?_
    simp only [dropped,initial,one,two,Option.isSome_some,true_and]
    cases keep (p,b) <;> cases keep (q,b) <;> norm_num [together,indicator]

noncomputable def pairLoss (N m n slack : ℕ) : ℝ := gammaLoss N n + 2 * replayLoss N m slack

include budget room in
theorem pair_loss :
    (𝔼 p, 𝔼 t, 𝔼 b, indicator ((result A (environment a seed p)).isSome ∧ both p t b = none)) ≤
      pairLoss N m n slack := by
  have drop := drop_bound a seed A slack m N budget room
  rw [← univ_product_univ,expect_product] at drop
  exact two_charges a seed A n N budget room _
    (fun p t => indicator ((result A (environment a seed p)).isSome ∧ (attempt a seed A n p t).1 = none))
    (fun q => 𝔼 b, miss (q,b)) (fun _ => expect_nonneg fun _ _ => miss_pos ..) _ _
    (joint_miss a seed A n N budget room) drop (pair_charge a seed A slack m n)

theorem pair_margin : pairLoss (2^20) (2^142) (2^142) 16 < 1/2^100 := by
  refine lt_of_le_of_lt (add_le_add le_rfl (mul_le_mul_of_nonneg_left replay_example.1.le (by norm_num : (0:ℝ) ≤ 2))) ?_
  norm_num [gammaLoss,CheckpointBlockChosen.capacityLoss,CheckpointInitialAverage.capLoss,Params.v1Modulus_eq]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
