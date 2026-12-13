import ProtogaLattice.Proofs.History.Checkpoint.Ideal.DepthMoment

/-! # Average agreement with one fixed table against every short description -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointGamma (E)
open SeededRecursiveUpdate (Seed)
open Rows.Sampler (randomWidth confirmedRun confirmedLimit confirmPlan forwardLimit confirmedRate)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

namespace Depth
variable {X C R : Type} [Fintype X] [Fintype C] [Fintype R] [Nonempty R]
  (guess : C → R → X → Fin 64)
local notation "N" => Fintype.card X

noncomputable def weight (f : X → Fin 64) (c : C) : ℝ :=
  𝔼 r, (2:ℝ)^hits f (guess c r)

omit [Fintype C] in
theorem mean_weight (c : C) :
    (𝔼 f, weight guess f c) = (65/64:ℝ)^N := by
  unfold weight
  rw [expect_comm]
  simp only [moment,Fintype.expect_const]

theorem light_table (k : ℕ) (size : Fintype.card C ≤ 2^k) :
    ∃ f, ∀ c, weight guess f c ≤ 2^(k+(N/44+1)) := by
  have all : (𝔼 f, ∑ c, weight guess f c) ≤ 2^(k+(N/44+1)) := by
    rw [expect_sum_comm]
    simp only [mean_weight,sum_const,card_univ,nsmul_eq_mul,pow_add (2:ℝ) k]
    exact mul_le_mul (by exact_mod_cast size) (moment_ceiling N) (by positivity) (by positivity)
  obtain ⟨f,_,bound⟩ := exists_le_of_expect_le univ_nonempty all
  refine ⟨f, fun c => le_trans (single_le_sum (f := weight guess f) ?_ (mem_univ c)) bound⟩
  intro d _
  exact expect_nonneg fun _ _ => by positivity

omit [Fintype C] in
theorem hits_bound (f : X → Fin 64) (c : C) (b : ℕ) (small : weight guess f c ≤ 2^b) :
    (𝔼 r, (hits f (guess c r) : ℝ)) ≤ b + 1 := by
  have h := expect_le_expect (s := univ) fun r _ => linearize (hits f (guess c r)) b
  rw [expect_add_distrib,Fintype.expect_const,← expect_div] at h
  exact h.trans (add_le_add_right ((div_le_one (by positivity)).mpr small) _)

omit [Nonempty R] in
theorem hits_rate (f g : X → Fin 64) :
    (𝔼 x, indicator (f x = g x)) = (hits f g : ℝ) / N := by
  simp only [Fintype.expect_eq_sum_div_card,hits,Nat.cast_sum,Nat.cast_ite,Nat.cast_one,
    Nat.cast_zero,indicator]
  congr 1
  refine sum_congr rfl fun x _ => ?_
  by_cases h : f x = g x <;> simp only [h,ite_true,ite_false]

theorem prediction (k : ℕ) (size : Fintype.card C ≤ 2^k) :
    ∃ f : X → Fin 64, ∀ c,
      (𝔼 r, 𝔼 x, indicator (f x = guess c r x)) ≤ ((k+N/44+2:ℕ) : ℝ) / N := by
  obtain ⟨f,h⟩ := light_table guess k size
  refine ⟨f,fun c => ?_⟩
  simp only [hits_rate,← expect_div]
  apply div_le_div_of_nonneg_right _ (by positivity)
  refine (hits_bound guess f c _ (h c)).trans ?_
  push_cast
  linarith

end Depth
end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
