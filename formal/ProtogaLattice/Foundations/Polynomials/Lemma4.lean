import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.MvPolynomial.Eval
import Mathlib.Algebra.Order.Interval.Finset.SuccPred
import Mathlib.Order.Interval.Finset.Nat

/-!
# Lemma 4: the recursive accumulator and its closed form

Paper: Section 5.2, Lemma 4 (`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`,
lines 424–459).

The recursion is stated over an arbitrary commutative ring `A` acting on a module `M`, so it covers
both the paper's `X_j ∈ R_q[X_1, …, X_k]` acting on `R_q[X]^m` and concrete challenges in `R_q`.
Indices follow the paper: witnesses `w_0, …, w_n`, variables `X_1, …, X_n`.

This file also fixes the `Y`-variable conventions used by the rest of `Algebra`: `yVar k j` is the
indeterminate `Y_j` of `MvPolynomial (Fin k) R` for `j < k` and the constant `Y_k = 1`, and
`lagrange k j` is Definition 10's `L_0 = Y_0`, `L_j = Y_j - Y_{j-1}`.
-/

namespace ProtogaLattice.Algebra

open Finset

section Generic

variable {A M : Type*} [CommRing A] [AddCommGroup M] [Module A M]

/-- Lemma 4's recursion: `w*_0 = w_0` and `w*_j = X_j w*_{j-1} + (1 - X_j) w_j` for `j ≥ 1`. -/
def acc (x : ℕ → A) (w : ℕ → M) : ℕ → M
  | 0 => w 0
  | j + 1 => x (j + 1) • acc x w j + (1 - x (j + 1)) • w (j + 1)

/-- Lemma 4's change of variables `Y_j = ∏_{ℓ=j+1}^{n} X_ℓ`, so that `Y_n = 1`. -/
def accY (x : ℕ → A) (n j : ℕ) : A :=
  ∏ l ∈ Ioc j n, x l

theorem accY_self (x : ℕ → A) (n : ℕ) : accY x n n = 1 := by
  simp [accY]

theorem accY_zero (x : ℕ → A) (n : ℕ) : accY x n 0 = ∏ j ∈ Icc 1 n, x j := by
  rfl

/-- `Y_{j-1} = X_j Y_j` for `1 ≤ j ≤ n`. -/
theorem accY_pred (x : ℕ → A) {n j : ℕ} (h1 : 1 ≤ j) (hn : j ≤ n) :
    accY x n (j - 1) = x j * accY x n j := by
  unfold accY
  rw [← prod_Ioc_consecutive x (Nat.sub_le j 1) hn]
  obtain ⟨i, rfl⟩ : ∃ i, j = i + 1 := ⟨j - 1, by omega⟩
  simp [Nat.Ioc_succ_singleton]

/-- Lemma 4, closed form in the `X` variables. -/
theorem acc_closed (x : ℕ → A) (w : ℕ → M) (n : ℕ) :
    acc x w n = (∏ j ∈ Icc 1 n, x j) • w 0 +
      ∑ j ∈ Icc 1 n, ((1 - x j) * ∏ l ∈ Ioc j n, x l) • w j := by
  induction n with
  | zero => simp [acc]
  | succ n ih =>
    rw [acc, ih, prod_Icc_succ_top (by omega), sum_Icc_succ_top (by omega), Ioc_self,
      prod_empty, mul_one, smul_add, smul_sum, smul_smul]
    have hsum : ∑ j ∈ Icc 1 n, x (n + 1) • (((1 - x j) * ∏ l ∈ Ioc j n, x l) • w j) =
        ∑ j ∈ Icc 1 n, ((1 - x j) * ∏ l ∈ Ioc j (n + 1), x l) • w j := by
      refine sum_congr rfl fun j hj => ?_
      rw [prod_Ioc_succ_top (mem_Icc.mp hj).2, smul_smul]
      congr 1
      ring
    rw [hsum, mul_comm (x (n + 1))]
    abel

/-- Lemma 4, closed form in the `Y` variables: `w*_n = Y_0 w_0 + ∑_{j=1}^n (Y_j - Y_{j-1}) w_j`. -/
theorem acc_closed_Y (x : ℕ → A) (w : ℕ → M) (n : ℕ) :
    acc x w n = accY x n 0 • w 0 + ∑ j ∈ Icc 1 n, (accY x n j - accY x n (j - 1)) • w j := by
  rw [acc_closed, accY_zero]
  congr 1
  refine sum_congr rfl fun j hj => ?_
  obtain ⟨h1, hn⟩ := mem_Icc.mp hj
  rw [accY_pred x h1 hn, accY]
  congr 1
  ring

end Generic

section Variables

open MvPolynomial

variable (R : Type*) [CommRing R]

/-- The variables of Theorem 1: `Y_j` is an indeterminate for `j < k`, and `Y_k = 1`. -/
noncomputable def yVar (k : ℕ) : Fin (k + 1) → MvPolynomial (Fin k) R :=
  Fin.lastCases 1 X

/-- Definition 10 / Lemma 4 coefficients: `L_0 = Y_0` and `L_j = Y_j - Y_{j-1}` for `1 ≤ j ≤ k`. -/
noncomputable def lagrange (k : ℕ) : Fin (k + 1) → MvPolynomial (Fin k) R :=
  Fin.cases (yVar R k 0) fun j => yVar R k j.succ - yVar R k j.castSucc

variable {R}

@[simp] theorem yVar_last (k : ℕ) : yVar R k (Fin.last k) = 1 := by
  simp [yVar]

@[simp] theorem yVar_castSucc {k : ℕ} (i : Fin k) : yVar R k i.castSucc = X i := by
  simp [yVar]

@[simp] theorem lagrange_zero (k : ℕ) : lagrange R k 0 = yVar R k 0 := by
  simp [lagrange]

@[simp] theorem lagrange_succ {k : ℕ} (j : Fin k) :
    lagrange R k j.succ = yVar R k j.succ - yVar R k j.castSucc := by
  simp [lagrange]

theorem yVar_eq {k : ℕ} (j : Fin (k + 1)) :
    yVar R k j = if h : (j : ℕ) < k then X ⟨j, h⟩ else 1 := by
  induction j using Fin.lastCases with
  | last => simp
  | cast i => simp

theorem eval_yVar {k : ℕ} (v : Fin k → R) (i : Fin (k + 1)) :
    eval v (yVar R k i) = Fin.lastCases 1 v i := by
  induction i using Fin.lastCases <;> simp

theorem eval_lagrange {k : ℕ} (v : Fin k → R) (j : Fin (k + 1)) :
    eval v (lagrange R k j) =
      Fin.cases (Fin.lastCases 1 v 0) (fun i => Fin.lastCases 1 v i.succ -
        Fin.lastCases 1 v i.castSucc) j := by
  induction j using Fin.cases <;> simp [eval_yVar]

/-- Substituting `Y_i ↦ ∏_{ℓ=i+1}^{k} X_ℓ` sends every `Y_j`, including `Y_k = 1`, to Lemma 4's. -/
theorem aeval_yVar {A : Type*} [CommRing A] [Algebra R A] (x : ℕ → A) {k : ℕ} (j : Fin (k + 1)) :
    aeval (fun i : Fin k => accY x k i) (yVar R k j) = accY x k j := by
  induction j using Fin.lastCases with
  | last => simp [accY_self]
  | cast i => simp

/-- Lemma 4 in the variables of Theorem 1: under `Y_i ↦ ∏_{ℓ=i+1}^{k} X_ℓ`, the Lagrange
polynomials are exactly the accumulator's coefficients. -/
theorem acc_eq_sum_lagrange {A M : Type*} [CommRing A] [Algebra R A] [AddCommGroup M] [Module A M]
    (x : ℕ → A) (w : ℕ → M) (k : ℕ) :
    acc x w k = ∑ j : Fin (k + 1), aeval (fun i : Fin k => accY x k i) (lagrange R k j) • w j := by
  rw [acc_closed_Y, Fin.sum_univ_succ]
  simp only [lagrange_zero, lagrange_succ, map_sub, aeval_yVar, Fin.val_zero, Fin.val_succ,
    Fin.val_castSucc]
  congr 1
  rw [← Finset.Ico_add_one_right_eq_Icc, sum_Ico_eq_sum_range, ← Fin.sum_univ_eq_sum_range]
  refine sum_congr rfl fun i _ => ?_
  simp [Nat.add_comm 1]

end Variables

end ProtogaLattice.Algebra
