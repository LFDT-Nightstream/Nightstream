import Mathlib.Algebra.Order.BigOperators.Expect
import ProtogaLattice.Proofs.Security.Oracle.PairwiseRetry
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Failure probability of a block of pairwise independent retry queries
-/

namespace ProtogaLattice.RoK.PairwiseRetry

open Finset
open scoped BigOperators

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {k : ℕ}

def density (b : Finset G) : ℚ := (b.card : ℚ) / Fintype.card G

def hit (b : Finset G) (i : Fin k → Bool) (s : Seed G k) : ℚ := if draw i s ∈ b then 1 else 0

theorem mean_hit (b : Finset G) (i : Fin k → Bool) : (𝔼 s, hit b i s) = density b := by
  rw [Fintype.expect_eq_sum_div_card]
  simp only [hit,sum_boole,density]
  apply (div_eq_div_iff (by positivity) (by positivity)).mpr
  exact_mod_cast draw_law i b

theorem mean_joint (b : Finset G) {i j : Fin k → Bool} (ne : i ≠ j) :
    (𝔼 s, hit b i s * hit b j s) = density b ^ 2 := by
  have point (s : Seed G k) : hit b i s * hit b j s = if draw i s ∈ b ∧ draw j s ∈ b then 1 else 0 := by
    by_cases x : draw i s ∈ b <;> by_cases y : draw j s ∈ b <;> simp [hit,x,y]
  rw [Fintype.expect_eq_sum_div_card]
  simp only [point,sum_boole,density,div_pow]
  apply (div_eq_div_iff (by positivity) (by positivity)).mpr
  rw [pow_two (b.card : ℚ)]
  exact_mod_cast pair_law ne b b

theorem covariance (b : Finset G) (i j : Fin k → Bool) :
    (𝔼 s, (hit b i s-density b)*(hit b j s-density b)) =
      if i=j then density b*(1-density b) else 0 := by
  have expand (s : Seed G k) : (hit b i s-density b)*(hit b j s-density b) =
      hit b i s*hit b j s - hit b i s*density b - density b*hit b j s + density b*density b := by ring
  simp only [expand,expect_add_distrib,expect_sub_distrib,← expect_mul,← mul_expect,Fintype.expect_const,mean_hit]
  by_cases same : i=j
  · subst j
    have idem (s : Seed G k) : hit b i s * hit b i s = hit b i s := by unfold hit; split <;> norm_num
    rw [ite_eq_left (rfl : i=i),show (𝔼 s, hit b i s*hit b i s) = density b by simp only [idem,mean_hit]]
    ring
  · rw [ite_eq_right same,mean_joint b same]; ring

theorem variance (b : Finset G) (indices : Finset (Fin k → Bool)) :
    (𝔼 s, (∑ j ∈ indices, (hit b j s-density b))^2) =
      indices.card*density b*(1-density b) := by
  simp only [pow_two,sum_mul,mul_sum,expect_sum_comm,covariance]
  simp [mul_assoc]

open Classical in
def misses (b : Finset G) (indices : Finset (Fin k → Bool)) (s : Seed G k) : ℚ :=
  if ∀ j ∈ indices, draw j s ∉ b then 1 else 0

theorem miss_bound (b : Finset G) (indices : Finset (Fin k → Bool)) :
    (𝔼 s, misses b indices s) * (indices.card * density b)^2 ≤ indices.card*density b*(1-density b) := by
  rw [expect_mul,← variance b indices]
  apply expect_le_expect
  intro s _
  unfold misses
  split
  next h =>
    have zero (j : Fin k → Bool) (hj : j ∈ indices) : hit b j s = 0 := ite_eq_right (h j hj)
    rw [sum_congr rfl fun j hj => by rw [zero j hj,zero_sub],sum_const,nsmul_eq_mul]
    simp
  next => simp only [zero_mul]; positivity

theorem half_miss (b : Finset G) (indices : Finset (Fin k → Bool))
    (budget : 2 ≤ indices.card * density b) : (𝔼 s, misses b indices s) ≤ 1/2 := by
  let m : ℚ := indices.card*density b
  change 2 ≤ m at budget
  have pos : 0 < m := by linarith
  have d : 0 ≤ density b := by unfold density; positivity
  have upper : m*(1-density b) ≤ (1/2)*m^2 := by
    nlinarith [mul_nonneg pos.le d, mul_nonneg pos.le (sub_nonneg.mpr budget)]
  exact le_of_mul_le_mul_right ((miss_bound b indices).trans upper) (sq_pos_of_pos pos)

open Classical in
def failedBlocks (b : Finset G) (indices : Finset (Fin k → Bool)) {n : ℕ} (s : Fin n → Seed G k) : ℚ :=
  if ∀ e, ∀ j ∈ indices, draw j (s e) ∉ b then 1 else 0

omit [Fintype G] in
theorem failed_eq_product (b : Finset G) (indices : Finset (Fin k → Bool)) {n : ℕ} (s : Fin n → Seed G k) :
    failedBlocks b indices s = ∏ e, misses b indices (s e) := by
  classical
  unfold failedBlocks
  split
  next h => exact (Finset.prod_eq_one fun e _ => (ite_eq_left (h e) : misses b indices (s e)=1)).symm
  next h =>
    obtain ⟨e,stop⟩ := not_forall.mp h
    exact (prod_eq_zero (mem_univ e) (show misses b indices (s e)=0 from ite_eq_right stop)).symm

theorem amplified (b : Finset G) (indices : Finset (Fin k → Bool)) (n : ℕ)
    (budget : 2 ≤ indices.card * density b) :
    (𝔼 s : Fin n → Seed G k, failedBlocks b indices s) ≤ (1/2 : ℚ)^n := by
  classical
  simp only [failed_eq_product]
  have law := Finset.expect_pow (univ : Finset (Seed G k)) (misses b indices) n
  rw [Fintype.piFinset_univ] at law
  rw [← law]
  apply pow_le_pow_left₀ _ (half_miss b indices budget)
  apply Finset.expect_nonneg
  intro s _
  unfold misses; split <;> norm_num

end ProtogaLattice.RoK.PairwiseRetry
