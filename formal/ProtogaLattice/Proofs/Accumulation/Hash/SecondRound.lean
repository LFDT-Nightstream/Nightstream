import ProtogaLattice.Proofs.Accumulation.Hash.FirstRound

/-!
# The true rounds of the second sum-check and their degree

Paper: ePrint 2025/753, Construction 8.2: the sum-check of `∑_a eq⋆(a) f̂(a) = σ⁽²⁾`, which
batches the evaluation claims of one word, with quadratic prover messages.

* `eqStar_update_polyFn`, `mleVal_update_polyFn`: `eq⋆(X)` and `f̂(X)` are of degree at most `1`
  in each coordinate of `X`.
* `secondSummand_coordPolyFn`: the second summand is a polynomial function of degree at most `2`
  of each coordinate.
* `secondRound_truth`: `secondRound` gives the true round polynomials of the partial sums
  `secondPartial`, of degree at most `2`.
* `secondPartial_nil`, `secondPartial_halves`, `secondPartial_full`: the second partial sum is the
  sum of the summand over the cube; a true round's values at `0` and `1` add to the partial sum
  before it; and after `ν` challenges the partial sum is the summand at the challenge point,
  which `secondSummand_fold` reads as `µ eq⋆(α)`.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset ProtogaLattice.RoK

section Degree

variable {K : Type*} [Field K] {ν ρ : ℕ}

/-- `eq⋆(X)` is of degree at most `1` in each coordinate of `X`. -/
theorem eqStar_update_polyFn (ξ : Fin ρ → K) (ζs : (Fin ρ → Bool) → Fin ν → K) (X : Fin ν → K)
    (i : Fin ν) : PolyFn 1 fun c => eqStar ξ ζs (Function.update X i c) :=
  PolyFn.sum univ _ fun b _ => (eqVal_update_polyFn (ζs b) X i).const_mul _

/-- `f̂(X)` is of degree at most `1` in each coordinate of `X`. -/
theorem mleVal_update_polyFn (f : (Fin ν → Bool) → K) (X : Fin ν → K) (i : Fin ν) :
    PolyFn 1 fun c => mleVal f (Function.update X i c) :=
  PolyFn.sum univ _ fun b _ => (eqVal_update_polyFn (cube b) X i).mul_const (f b)

/-- The second sum-check's summand is a polynomial function of degree at most `2` of each
coordinate of its point. -/
theorem secondSummand_coordPolyFn (ξ : Fin ρ → K) (ζs : (Fin ρ → Bool) → Fin ν → K)
    (f : (Fin ν → Bool) → K) : CoordPolyFn 2 (secondSummand ξ ζs f) := fun X i =>
  (eqStar_update_polyFn ξ ζs X i).mul (mleVal_update_polyFn f X i)

end Degree

section Partial

variable {K : Type*} [Field K] {ν ρ : ℕ} (ξ : Fin ρ → K) (ζs : (Fin ρ → Bool) → Fin ν → K)
  (f : (Fin ν → Bool) → K)

/-- Before any challenge the second partial sum is the sum of the summand over the cube, the left
side of the second sum-check's claim. -/
theorem secondPartial_nil : secondPartial ξ ζs f [] = ∑ a, secondSummand ξ ζs f (cube a) :=
  partialSum_nil _

/-- The true round function's values at `0` and `1` add to the partial sum before the round. -/
theorem secondPartial_halves {pre : List K} (h : pre.length < ν) :
    secondPartial ξ ζs f (pre ++ [0]) + secondPartial ξ ζs f (pre ++ [1]) =
      secondPartial ξ ζs f pre :=
  partialSum_halves _ h

/-- After `ν` challenges the second partial sum is the summand at the challenge point. -/
theorem secondPartial_full {pre : List K} (h : ν ≤ pre.length) :
    secondPartial ξ ζs f pre = secondSummand ξ ζs f (listPoint pre) :=
  partialSum_full _ h

/-- Every true round function of the second sum-check is a polynomial function of degree at most
`2`. -/
theorem secondPartial_polyFn (pre : List K) :
    PolyFn 2 fun c => secondPartial ξ ζs f (pre ++ [c]) :=
  partialSum_polyFn (secondSummand_coordPolyFn ξ ζs f) pre

end Partial

section Truth

open ProtogaLattice.Compression.Lib

variable {K : Type} [Field K] {ν ρ : ℕ}

/-- `secondRound` gives the true round polynomials of the second sum-check: of degree at most `2`,
with values at `0` and `1` that add to the partial sum before the round, and with the next partial
sum as the value at the challenge. -/
theorem secondRound_truth (ξ : Fin ρ → K) (ζs : (Fin ρ → Bool) → Fin ν → K)
    (f : (Fin ν → Bool) → K) :
    RoundTruth 2 ν (secondPartial ξ ζs f) (secondRound ξ ζs f) :=
  roundTruth_partialSum (secondSummand_coordPolyFn ξ ζs f)

end Truth

end ProtogaLattice.Protocols.HashAccumulation
