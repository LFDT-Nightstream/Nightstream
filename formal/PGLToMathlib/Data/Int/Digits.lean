module

public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Algebra.Ring.GeomSum
public import Mathlib.Algebra.Order.BigOperators.Ring.Finset
public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import Mathlib.Tactic.Linarith

/-!
# Signed and balanced digits of integers

* Every natural number below `b^k` has `k` base-`b` digits (`Nat.exists_digits`).
* Signed base-`b` digits in `[−(b − 1), b − 1]` represent exactly the integers of absolute value
  at most `b^k − 1`: every such integer has a representation (`Int.exists_signedDigits`), and no
  other integer does (`Int.abs_sum_signedDigits_le`).
* Balanced digits of base `B_s` in `[−B_d, B_d]`, with `B_s ≤ 2B_d + 1`, represent every integer of
  absolute value at most `B_d ∑_{i<s} B_s^i` (`Int.exists_balancedDigits`): the windows
  `[B_s y − B_d, B_s y + B_d]` around consecutive multiples of `B_s` overlap or touch, so the lowest
  digit can always be chosen and the rest is a smaller instance. `Int.abs_sum_balancedDigits_le` is
  the converse bound.
-/

@[expose] public section

open Finset

namespace Nat

/-- Every natural number below `b^k` has `k` base-`b` digits in `[0, b − 1]`. -/
theorem exists_digits {b : ℕ} : ∀ {k N : ℕ}, N < b ^ k →
    ∃ d : Fin k → ℕ, (∀ j, d j < b) ∧ N = ∑ j : Fin k, b ^ (j : ℕ) * d j
  | 0, N, h => ⟨Fin.elim0, fun j => j.elim0, by simpa using h⟩
  | k + 1, N, h => by
    have hb : 0 < b := Nat.pos_of_ne_zero fun hb => by simp [hb] at h
    obtain ⟨d, hd, hN⟩ := exists_digits (k := k) (N := N / b)
      (Nat.div_lt_of_lt_mul (by rwa [pow_succ, mul_comm] at h))
    refine ⟨Fin.cons (N % b) d, Fin.cases (Nat.mod_lt _ hb) hd, ?_⟩
    rw [Fin.sum_univ_succ]
    simp only [Fin.cons_zero, Fin.cons_succ, Fin.val_zero, pow_zero, one_mul, Fin.val_succ,
      pow_succ]
    calc N = N % b + b * (N / b) := (Nat.mod_add_div N b).symm
      _ = N % b + ∑ j : Fin k, b ^ (j : ℕ) * b * d j := by
        rw [hN, mul_sum]
        exact congrArg _ (sum_congr rfl fun j _ => by ring)

end Nat

namespace Int

/-- Every integer of absolute value below `b^k` has `k` signed base-`b` digits in
`[−(b − 1), b − 1]`. -/
theorem exists_signedDigits {b k : ℕ} {w : ℤ} (hw : |w| < (b : ℤ) ^ k) :
    ∃ d : Fin k → ℤ, (∀ j, |d j| ≤ (b : ℤ) - 1) ∧ w = ∑ j : Fin k, (b : ℤ) ^ (j : ℕ) * d j := by
  have hlt : w.natAbs < b ^ k := by
    have h : (w.natAbs : ℤ) < ((b ^ k : ℕ) : ℤ) := by
      rw [Int.natCast_natAbs]
      exact_mod_cast hw
    exact_mod_cast h
  obtain ⟨d, hd, hN⟩ := Nat.exists_digits hlt
  have hdig : ∀ j, |(d j : ℤ)| ≤ (b : ℤ) - 1 := fun j => by
    rw [abs_of_nonneg (Nat.cast_nonneg _)]
    have := hd j
    omega
  have hcast : (w.natAbs : ℤ) = ∑ j : Fin k, (b : ℤ) ^ (j : ℕ) * d j := by
    rw [hN]
    push_cast
    rfl
  rcases le_or_gt 0 w with h | h
  · refine ⟨fun j => d j, hdig, ?_⟩
    rw [← hcast, Int.natCast_natAbs, abs_of_nonneg h]
  · refine ⟨fun j => -(d j : ℤ), fun j => by rw [abs_neg]; exact hdig j, ?_⟩
    have hw' : w = -(w.natAbs : ℤ) := by rw [Int.natCast_natAbs, abs_of_neg h, neg_neg]
    rw [hw', hcast, ← sum_neg_distrib]
    simp only [mul_neg]

/-- `k` signed base-`b` digits in `[−(b − 1), b − 1]` reach at most `b^k − 1`. -/
theorem abs_sum_signedDigits_le {b k : ℕ} {d : Fin k → ℤ}
    (hd : ∀ j, |d j| ≤ (b : ℤ) - 1) : |∑ j : Fin k, (b : ℤ) ^ (j : ℕ) * d j| ≤ (b : ℤ) ^ k - 1 := by
  calc |∑ j : Fin k, (b : ℤ) ^ (j : ℕ) * d j| ≤ ∑ j : Fin k, |(b : ℤ) ^ (j : ℕ) * d j| :=
        abs_sum_le_sum_abs _ _
    _ ≤ ∑ j : Fin k, (b : ℤ) ^ (j : ℕ) * ((b : ℤ) - 1) := sum_le_sum fun j _ => by
        rw [abs_mul, abs_of_nonneg (pow_nonneg (Nat.cast_nonneg b) _)]
        exact mul_le_mul_of_nonneg_left (hd j) (pow_nonneg (Nat.cast_nonneg b) _)
    _ = (b : ℤ) ^ k - 1 := by
        rw [← sum_mul, Fin.sum_univ_eq_sum_range (fun j => (b : ℤ) ^ j), geom_sum_mul]

/-- `B_d ∑_{i<s+1} B_s^i = B_d + B_s (B_d ∑_{i<s} B_s^i)`. -/
theorem mul_sum_range_succ_pow (Bs Bd : ℤ) (s : ℕ) :
    Bd * ∑ i ∈ range (s + 1), Bs ^ i = Bd + Bs * (Bd * ∑ i ∈ range s, Bs ^ i) := by
  rw [sum_range_succ', pow_zero, mul_add, mul_one, add_comm, mul_sum, mul_sum, mul_sum]
  congr 1
  exact sum_congr rfl fun i _ => by ring

/-- Every integer of absolute value at most `B_d ∑_{i<s} B_s^i` has `s` digits of base `B_s` in
`[−B_d, B_d]`, when `0 < B_s ≤ 2B_d + 1`. -/
theorem exists_balancedDigits {Bs Bd : ℕ} (hBs0 : 0 < Bs) (hBs : Bs ≤ 2 * Bd + 1) :
    ∀ {s : ℕ} {x : ℤ}, |x| ≤ (Bd : ℤ) * ∑ i ∈ range s, (Bs : ℤ) ^ i →
      ∃ d : Fin s → ℤ, (∀ i, |d i| ≤ Bd) ∧ x = ∑ i : Fin s, (Bs : ℤ) ^ (i : ℕ) * d i
  | 0, x, hx => by
    refine ⟨Fin.elim0, fun i => i.elim0, ?_⟩
    rw [range_zero, sum_empty, mul_zero] at hx
    rw [Fintype.sum_empty]
    exact abs_nonpos_iff.mp hx
  | s + 1, x, hx => by
    set M : ℤ := (Bd : ℤ) * ∑ i ∈ range s, (Bs : ℤ) ^ i with hMdef
    have hM0 : 0 ≤ M := mul_nonneg (Nat.cast_nonneg _) (sum_nonneg fun i _ => pow_nonneg (Nat.cast_nonneg _) _)
    rw [mul_sum_range_succ_pow, ← hMdef] at hx
    obtain ⟨hxlo, hxhi⟩ := abs_le.mp hx
    have hBs0' : (0 : ℤ) < Bs := by exact_mod_cast hBs0
    have hBs' : (Bs : ℤ) ≤ 2 * Bd + 1 := by exact_mod_cast hBs
    set q0 := (x + Bd) / (Bs : ℤ)
    set r := (x + Bd) % (Bs : ℤ)
    have hdiv : (Bs : ℤ) * q0 + r = x + Bd := Int.mul_ediv_add_emod _ _
    have hr0 : 0 ≤ r := Int.emod_nonneg _ hBs0'.ne'
    have hrlt : r < Bs := Int.emod_lt_of_pos _ hBs0'
    set y := max (-M) (min M q0) with hy
    have hyM : |y| ≤ M := abs_le.mpr ⟨le_max_left _ _, max_le (by linarith) (min_le_left _ _)⟩
    have hd0 : |x - Bs * y| ≤ Bd := by
      refine abs_le.mpr ?_
      rcases le_or_gt q0 M with hq | hq
      · rcases le_or_gt (-M) q0 with hq' | hq'
        · have : y = q0 := by rw [hy, min_eq_right hq, max_eq_right hq']
          rw [this]
          constructor <;> linarith
        · have : y = -M := by rw [hy]; exact max_eq_left (min_le_of_right_le hq'.le)
          rw [this]
          have h1 : (Bs : ℤ) * q0 ≤ Bs * (-M - 1) :=
            mul_le_mul_of_nonneg_left (by linarith) hBs0'.le
          constructor <;> nlinarith
      · have : y = M := by rw [hy, min_eq_left hq.le, max_eq_right (by linarith)]
        rw [this]
        have h1 : (Bs : ℤ) * (M + 1) ≤ Bs * q0 := mul_le_mul_of_nonneg_left (by linarith) hBs0'.le
        constructor <;> nlinarith
    obtain ⟨d', hd', hy'⟩ := exists_balancedDigits hBs0 hBs hyM
    refine ⟨Fin.cons (x - Bs * y) d', fun i => ?_, ?_⟩
    · induction i using Fin.cases with
      | zero => exact hd0
      | succ i => exact hd' i
    · rw [Fin.sum_univ_succ, Fin.cons_zero, Fin.val_zero, pow_zero, one_mul]
      simp only [Fin.cons_succ, Fin.val_succ, pow_succ]
      have h : ∑ i : Fin s, (Bs : ℤ) ^ (i : ℕ) * Bs * d' i = Bs * y := by
        rw [hy', mul_sum]
        exact sum_congr rfl fun i _ => by ring
      rw [h]
      ring

/-- `s` digits of base `B_s` in `[−B_d, B_d]` reach at most `B_d ∑_{i<s} B_s^i`. -/
theorem abs_sum_balancedDigits_le {Bs Bd s : ℕ} {d : Fin s → ℤ} (hd : ∀ i, |d i| ≤ Bd) :
    |∑ i : Fin s, (Bs : ℤ) ^ (i : ℕ) * d i| ≤ (Bd : ℤ) * ∑ i ∈ range s, (Bs : ℤ) ^ i := by
  calc |∑ i : Fin s, (Bs : ℤ) ^ (i : ℕ) * d i| ≤ ∑ i : Fin s, |(Bs : ℤ) ^ (i : ℕ) * d i| :=
        abs_sum_le_sum_abs _ _
    _ ≤ ∑ i : Fin s, (Bs : ℤ) ^ (i : ℕ) * Bd := sum_le_sum fun i _ => by
        rw [abs_mul, abs_of_nonneg (pow_nonneg (Nat.cast_nonneg Bs) _)]
        exact mul_le_mul_of_nonneg_left (hd i) (pow_nonneg (Nat.cast_nonneg Bs) _)
    _ = (Bd : ℤ) * ∑ i ∈ range s, (Bs : ℤ) ^ i := by
        rw [← sum_mul, Fin.sum_univ_eq_sum_range (fun i => (Bs : ℤ) ^ i), mul_comm]

end Int
