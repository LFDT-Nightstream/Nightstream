import Mathlib.Algebra.Polynomial.Eval.Defs
import Mathlib.Algebra.Polynomial.Degree.Defs
import Mathlib.Logic.Function.Basic
import Mathlib.Data.Fintype.Basic

/-!
# Polynomial functions of bounded degree in one variable

The interface of the round functions of the two sum-checks of hash-based accumulation (ePrint
2025/753, Constructions 6.3 and 8.2). The summands of `Spec.Accumulation.Hash.Step` are functions
on points of `K^n`, not polynomials, so a round of a sum-check is a function `K → K`. This file
names the property that makes it a legal round: it is the evaluation of a polynomial of bounded
degree. The library's sum-check game (`Proofs.Compression.Game.SumCheck`) reads a round as a
`Polynomial`; `roundPoly` is that polynomial.

* `PolyFn D g`: `g : K → K` is `x ↦ p(x)` for a polynomial `p` of degree at most `D`.
* `CoordPolyFn D g`: `g : K^n → K` is such a function of each coordinate, the others fixed.
* `roundPoly D g`: a polynomial of degree at most `D` with the values of `g`, when `PolyFn D g`.
* `roundBad p t`: the challenges at which a round function `p` that differs from the true one `t`
  has the true value, the bad set of the round's draw.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Polynomial

variable {K : Type*} [Semiring K]

/-- `g` is a polynomial function of degree at most `D`: the evaluation of a polynomial of
`natDegree` at most `D`. -/
def PolyFn (D : ℕ) (g : K → K) : Prop :=
  ∃ p : K[X], p.natDegree ≤ D ∧ ∀ x, p.eval x = g x

/-- `g` is a polynomial function of degree at most `D` of each coordinate, the others fixed. -/
def CoordPolyFn {n : ℕ} (D : ℕ) (g : (Fin n → K) → K) : Prop :=
  ∀ (I : Fin n → K) (i : Fin n), PolyFn D fun c => g (Function.update I i c)

open Classical in
/-- A polynomial of degree at most `D` with the values of `g`. It is the zero polynomial when `g`
is not a polynomial function of degree at most `D`. -/
noncomputable def roundPoly (D : ℕ) (g : K → K) : K[X] :=
  if h : PolyFn D g then h.choose else 0

open Classical in
/-- The bad set of a round's draw: the challenges at which the prover's round function `p` has the
value of the true round function `t`, when the two differ. It is empty when they are equal. -/
noncomputable def roundBad [Fintype K] (p t : K → K) : Finset K :=
  if p = t then ∅ else Finset.univ.filter fun c => p c = t c

end ProtogaLattice.Protocols.HashAccumulation
