import ProtogaLattice.Proofs.Folding.Range.NC
import Mathlib.Algebra.MvPolynomial.Eval

/-!
# Systems of polynomial equations and their bundled form

Paper: ePrint 2025/753 (WARP), Section 5, Definitions 5.1, 5.2 and 5.5. Decision
record: `paper/decisions/DR-041-refresh-certificate.md`, section 2. Specification only: no
protocol, no oracle and no soundness statement.

`F` is the field of the equations and `K` an `F`-algebra, the field of the challenges
(Appendix D's `B` and `F`).

* `EquationSystem F m κ k` is Definition 5.1 with the index `(p̂, M, N, k)` of Definition 5.2:
  `M = 2^m` polynomials over `F` in `N = κ + k` variables. The first `κ` variables are the public
  input `x` and the last `k` the witness `w`, so `z = (x, w)` is `Sum.elim x w`. A polynomial is
  named by a point of `{0,1}^m`.
* `degree` is the paper's `d`. `rowVal x w i` is `p̂_i(x, w)` read in `K`, and `Sat x w` is
  Definition 5.2's `p̂(z) = 0`. The paper's relation `R⊚(F)` is `Sat` at `K = F`.
* `bundle τ x w` is Definition 5.5's `P̂(τ, z) = ∑_i eq(τ, i) p̂_i(z)`, at the zero-evader that the
  paper fixes, `τ ↦ (eq(τ, i))_i`. Definition 5.5's general zero-evader is not modelled.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open MvPolynomial Finset ProtogaLattice.RoK

/-- Definition 5.1 of ePrint 2025/753 with Definition 5.2's index `(p̂, M, N, k)`: `2^m`
polynomials over `F` in `κ` public and `k` witness variables. -/
structure EquationSystem (F : Type*) [CommSemiring F] (m κ k : ℕ) where
  poly : (Fin m → Bool) → MvPolynomial (Fin κ ⊕ Fin k) F

namespace EquationSystem

variable {F K : Type*} [Field F] [Field K] [Algebra F K] {m κ k : ℕ}

/-- Definition 5.1's degree `d`: the largest total degree of a polynomial of the system. -/
def degree (S : EquationSystem F m κ k) : ℕ :=
  univ.sup fun i => (S.poly i).totalDegree

/-- `p̂_i(x, w)`, read in `K`. -/
noncomputable def rowVal (S : EquationSystem F m κ k) (x : Fin κ → K) (w : Fin k → K)
    (i : Fin m → Bool) : K :=
  aeval (Sum.elim x w) (S.poly i)

/-- Definition 5.2's `p̂(z) = 0` at `z = (x, w)`. At `K = F` it is the relation `R⊚(F)`. -/
def Sat (S : EquationSystem F m κ k) (x : Fin κ → K) (w : Fin k → K) : Prop :=
  ∀ i, S.rowVal x w i = 0

/-- Definition 5.5's bundling `P̂(τ, z) = ∑_i eq(τ, i) p̂_i(z)` at `z = (x, w)`. -/
noncomputable def bundle (S : EquationSystem F m κ k) (τ : Fin m → K) (x : Fin κ → K)
    (w : Fin k → K) : K :=
  ∑ i, eqVal (cube i) τ * S.rowVal x w i

end EquationSystem

end ProtogaLattice.Protocols.HashAccumulation
