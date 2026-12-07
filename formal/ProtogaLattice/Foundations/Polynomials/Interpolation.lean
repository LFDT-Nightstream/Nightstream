import ProtogaLattice.Foundations.Polynomials.NormalForm

/-!
# Theorem 1: polynomial maps are linear modulo the vanishing ideal

Paper: Section 5.2, Theorem 1 (lines 469–471), proof in Appendix D.2 (lines 1106–1148).

For any polynomial `f` in variables `σ` and any `w_0, …, w_k ∈ R^σ`,
`f(∑_j L_j w_j) - ∑_j L_j f(w_j)` lies in the corrected ideal `vanishingIdeal R k`. The variable
type is arbitrary so that `f` can be a map of `(x_RP, w)`, with variables `Fin m_RP ⊕ Fin m`.

The paper assumes the `Y_j` and `1 - Y_j` are "invertible or zero". That hypothesis only serves
Claim 1's description of the variety; the proof needs nothing but Claim 2 (`eval_pt_lagrange`) and
Claim 3 (`mem_iff_eval_pt`), so `interpolationDefect_mem` holds over every commutative ring with no
side condition. The degree of `f` plays no role either. The same statement is false for the printed
Definition 9 ideal once `k ≥ 2` (`tests/Paper/Counterexamples.lean`).
-/

namespace ProtogaLattice.Algebra

open MvPolynomial

variable {R : Type*} [CommRing R] {k : ℕ} {σ : Type*}

/-- `f(∑_j L_j w_j) - ∑_j L_j f(w_j)`, the polynomial Theorem 1 places in the ideal. -/
noncomputable def interpolationDefect (f : MvPolynomial σ R) (w : Fin (k + 1) → σ → R) :
    MvPolynomial (Fin k) R :=
  aeval (fun c => ∑ j, lagrange R k j * C (w j c)) f - ∑ j, lagrange R k j * C (eval (w j) f)

/-- Evaluating the defect at a point is the same expression with `L_j` replaced by `L_j(v)`. -/
theorem eval_interpolationDefect (f : MvPolynomial σ R) (w : Fin (k + 1) → σ → R)
    (v : Fin k → R) :
    eval v (interpolationDefect f w) =
      eval (fun c => ∑ j, eval v (lagrange R k j) * w j c) f -
        ∑ j, eval v (lagrange R k j) * eval (w j) f := by
  have hC : (eval v).comp C = RingHom.id R := RingHom.ext fun a => by simp
  simp [interpolationDefect]
  rw [hC]
  rfl

/-- Theorem 1 (corrected orientation, no invertibility hypothesis, any commutative ring). -/
theorem interpolationDefect_mem (f : MvPolynomial σ R) (w : Fin (k + 1) → σ → R) :
    interpolationDefect f w ∈ vanishingIdeal R k := by
  refine mem_iff_eval_pt.mpr fun j => ?_
  simp [eval_interpolationDefect, eval_pt_lagrange]

end ProtogaLattice.Algebra
