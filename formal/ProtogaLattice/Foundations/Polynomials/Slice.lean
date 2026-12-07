import ProtogaLattice.Foundations.Polynomials.Division
import Mathlib.Algebra.MvPolynomial.Rename

/-!
# The slice `Y_0 = 1`: decomposition of polynomials that vanish at `(1, …, 1)`

Paper: Figure 2, Cyclo's trick `y_0 ← 1` (line 587), with the index set of ERR-PGL-002; Appendix
D.4 (lines 1243–1383).

`sliceOne R k` specialises `Y_0 ↦ 1` and `Y_{j+1} ↦ y_{j+1}`. It sends
`MvPolynomial (Fin (k + 1)) R`, the variables `Y_0, …, Y_k` of Figure 2's quotients, to
`MvPolynomial (Fin k) R`, whose variables `y_1, …, y_k` are numbered `0, …, k − 1`. It is
evaluation at `(1, y)` (`eval_sliceOne`).

On the slice, `Z_{0s} = Y_0 (Y_s − 1)` becomes `y_s − 1`. So the linear remainder of the division
algorithm (`exists_quotPart_add_ofCoeff`) is itself a combination of specialised generators, up to
a constant (`sliceOne_ofCoeff`). Hence every `P(y)` that vanishes at `(1, …, 1)` is the slice of
`∑_{r ≤ s} Z_rs K_rs` with `K = sliceQuot P` and `deg K_rs ≤ deg P − 2`
(`sliceOne_quotPart_sliceQuot`, `totalDegree_sliceQuot_le`). Conversely, the slice of every such
sum vanishes at `(1, …, 1)` (`eval_one_sliceOne_quotPart`), and it has degree at most `d` when
`deg K_rs ≤ d − 2` and `d ≥ 2` (`totalDegree_sliceOne_quotPart_le`). This is the algebra behind
ERR-PGL-003. Everything holds over an arbitrary commutative ring.
-/

namespace ProtogaLattice.Algebra

open MvPolynomial Finset

/-- The specialisation `Y_0 ↦ 1`, `Y_{j+1} ↦ y_{j+1}` (Cyclo's trick, line 587). -/
noncomputable def sliceOne (R : Type*) [CommRing R] (k : ℕ) :
    MvPolynomial (Fin (k + 1)) R →ₐ[R] MvPolynomial (Fin k) R :=
  aeval (Fin.cons 1 X : Fin (k + 1) → MvPolynomial (Fin k) R)

variable {R : Type*} [CommRing R] {k : ℕ}

@[simp] theorem sliceOne_C (a : R) : sliceOne R k (C a) = C a := by
  simp [sliceOne]

/-- The slice at `y` is the value at `(1, y)`. -/
theorem eval_sliceOne (y : Fin k → R) (p : MvPolynomial (Fin (k + 1)) R) :
    eval y (sliceOne R k p) = eval (Fin.cons 1 y : Fin (k + 1) → R) p := by
  have h : (fun i => eval y ((Fin.cons 1 X : Fin (k + 1) → MvPolynomial (Fin k) R) i)) =
      (Fin.cons 1 y : Fin (k + 1) → R) := by
    funext i
    induction i using Fin.cases <;> simp
  rw [sliceOne, MvPolynomial.eval_aeval_eq_eval, h]

theorem totalDegree_sliceOne_le (p : MvPolynomial (Fin (k + 1)) R) :
    (sliceOne R k p).totalDegree ≤ p.totalDegree := by
  refine (MvPolynomial.totalDegree_aeval_le (D := 1) (fun i => ?_) p).trans (by simp)
  induction i using Fin.cases with
  | zero => simp
  | succ i => simpa using MvPolynomial.totalDegree_X_le (R := R) i

/-- The slice undoes `y_j ↦ Y_j`. -/
theorem sliceOne_rename_succ (P : MvPolynomial (Fin k) R) :
    sliceOne R k (rename Fin.succ P) = P := by
  have h : (Fin.cons 1 X : Fin (k + 1) → MvPolynomial (Fin k) R) ∘ Fin.succ = X := by
    funext i
    simp
  rw [sliceOne, aeval_rename, h, aeval_X_left_apply]

/-- The point `(1, …, 1)` is the interpolation point `pt (k + 1) 0`. -/
theorem cons_one_eq_pt : (Fin.cons 1 (fun _ => 1) : Fin (k + 1) → R) = pt R (k + 1) 0 := by
  funext i
  induction i using Fin.cases <;> simp [pt]

/-- The slice of a quotient part vanishes at `(1, …, 1)`, since every `Z_rs` vanishes there. -/
theorem eval_one_sliceOne_quotPart (K : Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R) :
    eval (fun _ => 1) (sliceOne R k (quotPart K)) = 0 := by
  rw [eval_sliceOne, cons_one_eq_pt]
  exact eval_pt_of_mem (quotPart_mem K) 0

/-- With `deg K_rs ≤ d − 2` for `r ≤ s` and `d ≥ 2`, the slice of the quotient part has degree at
most `d`. -/
theorem totalDegree_sliceOne_quotPart_le
    {K : Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R} {d : ℕ} (hd : 2 ≤ d)
    (hK : ∀ r s, r ≤ s → (K r s).totalDegree ≤ d - 2) :
    (sliceOne R k (quotPart K)).totalDegree ≤ d :=
  (totalDegree_sliceOne_le _).trans (totalDegree_quotPart_le hd hK)

/-- Constant quotients `K_{0s} = c_s`, all others zero. -/
noncomputable def linQuot (c : Fin (k + 2) → R) :
    Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R :=
  fun r s => if r = 0 then C (c s.castSucc) else 0

theorem quotPart_linQuot (c : Fin (k + 2) → R) :
    quotPart (linQuot c) = ∑ s, zPoly R 0 s * C (c s.castSucc) := by
  rw [quotPart, Fin.sum_univ_succ]
  simp [linQuot, Fin.succ_ne_zero]

/-- On the slice a normal form `∑_i c_i Y_i` is `∑_s c_s Z_{0s}` plus the constant `∑_i c_i`. -/
theorem sliceOne_ofCoeff (c : Fin (k + 2) → R) :
    sliceOne R k (ofCoeff c) = sliceOne R k (quotPart (linQuot c)) + C (∑ i, c i) := by
  rw [quotPart_linQuot, ofCoeff, Fin.sum_univ_castSucc, Fin.sum_univ_castSucc c]
  simp only [map_add, map_sum, map_mul, sliceOne_C, yVar_castSucc, yVar_last, map_one, zPoly,
    map_sub, mul_one, show sliceOne R k (X 0) = 1 by simp [sliceOne], one_mul, sub_mul,
    sum_sub_distrib]
  rw [sum_congr rfl fun s _ => mul_comm (C (c s.castSucc)) (sliceOne R k (X s))]
  ring

/-- Quotients for `P` on the slice: the division quotients of `P` read in `Y_1, …, Y_k`, plus the
constant quotients `K_{0s}` of its linear remainder. -/
noncomputable def sliceQuot (P : MvPolynomial (Fin k) R) :
    Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R :=
  divQuot (rename Fin.succ P) + linQuot (nfCoeff (rename Fin.succ P))

theorem totalDegree_sliceQuot_le (P : MvPolynomial (Fin k) R) (r s : Fin (k + 1)) :
    (sliceQuot P r s).totalDegree ≤ P.totalDegree - 2 := by
  refine (totalDegree_add _ _).trans (max_le ?_ ?_)
  · exact (totalDegree_divQuot_le _ r s).trans
      (Nat.sub_le_sub_right (totalDegree_rename_le _ _) 2)
  · simp only [linQuot]
    split_ifs <;> simp

/-- The slice decomposition: a polynomial in `y_1, …, y_k` that vanishes at `(1, …, 1)` is the
slice of `∑_{r ≤ s} Z_rs K_rs` with `K = sliceQuot P`, of degree at most `deg P − 2`
(`totalDegree_sliceQuot_le`). -/
theorem sliceOne_quotPart_sliceQuot {P : MvPolynomial (Fin k) R} (hP : eval (fun _ => 1) P = 0) :
    sliceOne R k (quotPart (sliceQuot P)) = P := by
  have h := congrArg (sliceOne R k) (quotPart_divQuot_add (rename Fin.succ P))
  rw [sliceOne_rename_succ, map_add, sliceOne_ofCoeff] at h
  have ha : ∑ i, nfCoeff (rename Fin.succ P) i = 0 := by
    have h1 := congrArg (eval (fun _ => 1)) h
    rwa [map_add, map_add, eval_one_sliceOne_quotPart, eval_one_sliceOne_quotPart, eval_C, hP,
      zero_add, zero_add] at h1
  rw [ha, map_zero, add_zero, ← map_add, ← quotPart_add] at h
  exact h

end ProtogaLattice.Algebra
