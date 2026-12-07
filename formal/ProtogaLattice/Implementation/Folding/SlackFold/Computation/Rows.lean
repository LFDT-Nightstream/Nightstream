import ProtogaLattice.Implementation.Folding.SlackFold.Computation.CCS

/-!
# Executable constraint rows for the fold

DR-001's honest prover and the accumulator check read the constraints only through two
evaluations of each homogenized row `f_i^h = homogenize d f_i`: at a point `(u, z)`, and along a
line `c ↦ (u₀ + c u₁, z₀ + c z₁)` as a polynomial in `c`. A `RowEval` is those two executable
evaluations, and `RowEval.Denotes ev d f` says that they compute `homogenize d f_i` for
polynomials `f_i` of degree at most `d`.

* `CCS.rowEval` and `CCS.denotes`: a constraint system in CCS form, by `CCS.evalH` and
  `CCS.lineH`.
-/

namespace ProtogaLattice.Exec

open MvPolynomial ProtogaLattice.Math

variable {R : Type*} [CommRing R] {n n' s : ℕ} {σ : Type*}

/-- Executable evaluations of `n` constraint rows over the variables `σ`, homogenized: at a point
`(u, z)`, and along the line `c ↦ (u₀ + c u₁, z₀ + c z₁)` as a coefficient list in `c`. -/
structure RowEval (R : Type*) (n : ℕ) (σ : Type*) where
  evalH : R → (σ → R) → Fin n → R
  lineH : R → R → (σ → R) → (σ → R) → Fin n → UPoly R

/-- `ev` computes the rows `f` homogenized to degree `d`, and every `f_i` has degree at most
`d`. -/
structure RowEval.Denotes (ev : RowEval R n σ) (d : ℕ) (f : Fin n → MvPolynomial σ R) : Prop where
  degree_le : ∀ i, (f i).totalDegree ≤ d
  evalH_eq : ∀ u z i, ev.evalH u z i = eval (Option.elim' u z) (homogenize d (f i))
  lineH_eq : ∀ u₀ u₁ z₀ z₁ i, (ev.lineH u₀ u₁ z₀ z₁ i).toPoly =
    aeval (fun o => Polynomial.C (Option.elim' u₀ z₀ o) +
      Polynomial.X * Polynomial.C (Option.elim' u₁ z₁ o)) (homogenize d (f i))

/-- A CCS's rows at fold degree `d`. -/
def CCS.rowEval (ccs : CCS R n s σ) (d : ℕ) : RowEval R n σ :=
  ⟨ccs.evalH d, ccs.lineH d⟩

/-- With every `|S_j| ≤ d`, a CCS's rows denote its polynomials. -/
theorem CCS.denotes {ccs : CCS R n s σ} {d : ℕ} (hd : ccs.degree ≤ d) :
    (ccs.rowEval d).Denotes d ccs.toMvPoly where
  degree_le i := (ccs.totalDegree_toMvPoly_le i).trans hd
  evalH_eq u z i := (ccs.eval_homogenize_toMvPoly hd u z i).symm
  lineH_eq u₀ u₁ z₀ z₁ i := ccs.toPoly_lineH hd u₀ u₁ z₀ z₁ i

end ProtogaLattice.Exec
