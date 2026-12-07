import ProtogaLattice.Proofs.Security.Oracle.Collision
import ProtogaLattice.Proofs.Security.Oracle.PairwiseSearch
import Mathlib.Order.Interval.Finset.Fin

/-!
# Expected query cost of scanning pairwise independent retries

After the first draw, the next batch doubles the number of queried indices. It is entered
only if all preceding indices have missed. The number of individual queries before the first
hit is at most this batch cost.
-/

namespace ProtogaLattice.RoK.PairwiseRetry

open Finset
open scoped BigOperators

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {k : ℕ}

def before (order : Fin (2^k) ≃ (Fin k → Bool)) (d : Fin k) : Finset (Fin k → Bool) :=
  (Iio (⟨2^d.val, Nat.pow_lt_pow_right (by decide) d.isLt⟩ : Fin (2^k))).map order.toEmbedding

theorem before_size (order : Fin (2^k) ≃ (Fin k → Bool)) (d : Fin k) :
    (before order d).card = 2^d.val := by rw [before,card_map,Fin.card_Iio]

theorem before_hit (order : Fin (2^k) ≃ (Fin k → Bool)) (d : Fin k) (j : Fin (2^k)) :
    order j ∈ before order d ↔ j.val < 2^d.val := by
  simp only [before,Finset.mem_map_equiv,Equiv.symm_apply_apply,Finset.mem_Iio]
  rfl

def batchCost (b : Finset G) (order : Fin (2^k) ≃ (Fin k → Bool)) (s : Seed G k) : ℚ :=
  1 + ∑ d : Fin k, (2 : ℚ)^d.val * misses b (before order d) s

def blockSearchCost (b : Finset G) (order : Fin (2^k) ≃ (Fin k → Bool)) (s : Seed G k) : ℕ :=
  searchCost (· ∈ b) fun j => draw (order j) s

omit [Fintype G] in
theorem blockSearchCost_le_cap (b : Finset G) (order : Fin (2^k) ≃ (Fin k → Bool)) (s : Seed G k) :
    blockSearchCost b order s ≤ 2^k := by
  unfold blockSearchCost searchCost
  simpa only [card_univ, Fintype.card_fin] using card_filter_le (s := (univ : Finset (Fin (2^k))))
    (fun i => ∀ j < i, draw (order j) s ∉ b)

omit [Fintype G] in
theorem blockSearchCost_map {A : Type*} [DecidableEq A] (b : Finset A) (label : A ≃ G)
    (order : Fin (2^k) ≃ (Fin k → Bool)) (s : Seed G k) :
    searchCost (· ∈ b) (fun j => label.symm (draw (order j) s)) =
      blockSearchCost (b.map label.toEmbedding) order s := by
  unfold blockSearchCost searchCost
  apply congrArg Finset.card
  apply Finset.filter_congr
  intro j _
  simp only [mem_map_equiv]

theorem binary_sum (k : ℕ) : 1 + (∑ d : Fin k, 2^d.val) = 2^k := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.val_castSucc, Fin.val_last, ← add_assoc, ih, pow_succ, Nat.mul_two]

theorem binary_cover (k m : ℕ) (cap : m ≤ 2^k) :
    m ≤ 1 + ∑ d : Fin k, if 2^d.val < m then 2^d.val else 0 := by
  induction k with
  | zero => simpa using cap
  | succ k ih =>
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.val_castSucc, Fin.val_last]
    by_cases small : m ≤ 2^k
    · simpa only [ite_eq_right (Nat.not_lt.mpr small), add_zero] using ih small
    · have past (d : Fin k) : 2^d.val < m :=
        (Nat.pow_le_pow_right (by decide) d.isLt.le).trans_lt (Nat.lt_of_not_ge small)
      simp only [past, Nat.lt_of_not_ge small, ite_true, ← add_assoc, binary_sum]
      simpa only [pow_succ, Nat.mul_two] using cap

omit [Fintype G] in
theorem blockSearchCost_le_batch (b : Finset G) (order : Fin (2^k) ≃ (Fin k → Bool)) (s : Seed G k) :
    (blockSearchCost b order s : ℚ) ≤ batchCost b order s := by
  let count := blockSearchCost b order s
  have hit_bound (j : Fin (2^k)) (hit : draw (order j) s ∈ b) : count ≤ j.val + 1 := by
    have subset : (univ.filter fun i => ∀ a < i, draw (order a) s ∉ b) ⊆ Iic j := by
      intro i hi
      exact mem_Iic.mpr (le_of_not_gt fun later => (mem_filter.mp hi).2 j later hit)
    simpa only [count, blockSearchCost, searchCost, Fin.card_Iic] using card_le_card subset
  have missed (d : Fin k) (hd : 2^d.val < count) : misses b (before order d) s = 1 := by
    apply ite_eq_left
    intro i hi h
    let j := order.symm i
    have eq : order j = i := order.apply_symm_apply i
    have early := (before_hit order d j).mp (eq ▸ hi)
    have bound := hit_bound j (eq ▸ h)
    omega
  calc
    (count : ℚ) ≤ 1 + ∑ d : Fin k, ((if 2^d.val < count then 2^d.val else 0 : ℕ) : ℚ) := by
      exact_mod_cast binary_cover k count (blockSearchCost_le_cap b order s)
    _ ≤ batchCost b order s := by
      unfold batchCost
      apply add_le_add_right (sum_le_sum fun d _ => ?_)
      split
      next hd => simp [missed d hd]
      next => simp only [Nat.cast_zero]; unfold misses; split <;> positivity

theorem miss_cost (b : Finset G) (indices : Finset (Fin k → Bool)) :
    density b * (indices.card * (𝔼 s, misses b indices s)) ≤ 1 := by
  let m : ℚ := indices.card*density b
  have m0 : 0 ≤ m := by dsimp [m,density]; positivity
  have den : 0 ≤ density b := by unfold density; positivity
  have r := miss_bound b indices
  change (𝔼 s, misses b indices s)*m^2 ≤ m*(1-density b) at r
  by_cases empty : m=0
  · rw [mul_left_comm,← mul_assoc]; change m*_ ≤ _; simp [empty]
  · have pos := lt_of_le_of_ne m0 (Ne.symm empty)
    have lim : ((𝔼 s, misses b indices s)*m)*m ≤ 1*m := by
      rw [mul_assoc,← sq]; exact r.trans (by nlinarith [mul_nonneg m0 den])
    have final := le_of_mul_le_mul_right lim pos
    calc
      _ = (𝔼 s, misses b indices s)*m := by unfold m; ring
      _ ≤ _ := final

theorem mean_cost (b : Finset G) (order : Fin (2^k) ≃ (Fin k → Bool)) :
    density b * (𝔼 s, batchCost b order s) ≤ density b + k := by
  simp only [batchCost,expect_add_distrib,Fintype.expect_const,expect_sum_comm,← mul_expect,mul_add,mul_one,mul_sum]
  apply add_le_add_right
  calc
    _ ≤ ∑ _ : Fin k, (1 : ℚ) := sum_le_sum fun d _ => by
      have lim := miss_cost b (before order d)
      rwa [before_size,Nat.cast_pow,Nat.cast_ofNat] at lim
    _ = _ := by simp

theorem mean_search_cost (b : Finset G) (order : Fin (2^k) ≃ (Fin k → Bool)) :
    density b * (𝔼 s, (blockSearchCost b order s : ℚ)) ≤ density b + k := by
  have nonneg : 0 ≤ density b := by unfold density; positivity
  exact (mul_le_mul_of_nonneg_left
    (expect_le_expect fun s _ => blockSearchCost_le_batch b order s) nonneg).trans (mean_cost b order)

end ProtogaLattice.RoK.PairwiseRetry
