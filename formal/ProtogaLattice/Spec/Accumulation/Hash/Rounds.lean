import ProtogaLattice.Spec.Accumulation.Hash.Step
import ProtogaLattice.Spec.Accumulation.Hash.PolyFn

/-!
# The rounds of the two sum-checks of hash-based accumulation

Paper: ePrint 2025/753, Construction 6.3 (the first sum-check, of the twin constraint claims) and
Construction 8.2 (the second, of the batched evaluation claims), with the partial sums `Sum_j` of
the proof of Lemma 6.6. Specification only: no prover message, no verifier and no game.

A summand is a function `g` on points of `K^n` (`firstSummand`, `secondSummand`). Round `j + 1`
binds coordinate `j`: after the challenges `pre = (γ_1, …, γ_j)` the partial sum is over the
Boolean values of the coordinates from `j` on. Coordinate `0` is the first coordinate of
`Fin.cons` and the low bit of `binEquiv`.

* `listPoint l` is the point of `K^n` with the coordinates of the list `l`, and `0` past its end.
* `partialSum g pre` is `∑_b g(pre, b)` over the Boolean points `b` of the coordinates that `pre`
  leaves free, the paper's `Sum_j`. The true round function after `pre` is
  `c ↦ partialSum g (pre ++ [c])`.
* `headRound g` is the first round's true function, `c ↦ ∑_i g(c, i)`, on a summand of at least
  one variable. It is `partialSum g [c]` and needs no list.
* `levelSummand` is the first sum-check's summand with the five families that it folds named
  apart: the words, the messages, the evaluation points and the two parts of the circuit
  evaluation points. `firstSummand` is `levelSummand` at the families of the claims and the
  witnesses. Binding the first coordinate gives a `levelSummand` of one variable fewer
  (`Proofs.Accumulation.Hash.PartialFold`), which a `firstSummand` is not: a `Claim` also holds
  the two targets, and they do not fold.
* `firstDegree ν m d` is `1 + max (ν + 1) (m + d)`, the degree of a round of the first sum-check
  for words on `{0,1}^ν` and `2^m` equations of degree `d` (Construction 6.3's
  `1 + max {log n + 1, log M + d}`).
* `firstPartial`, `firstRound`: the partial sums and the true round polynomials of the first
  sum-check, in the form of `Compression.Lib.RoundTruth`.
* `secondPartial`, `secondRound`: the same for the second sum-check, whose rounds have degree
  at most `2` (Construction 8.2's quadratic messages).
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset Polynomial ProtogaLattice.RoK

variable {F K : Type*} [Field F] [Field K] [Algebra F K] {m κ k ν lam ρ n r : ℕ}

/-- The point of `K^n` with the coordinates of `l`, and `0` past the end of `l`. -/
def listPoint (l : List K) : Fin n → K :=
  fun i => l.getD i 0

/-- `∑ h (pre ++ b)` over the lists `b` of `r` values in `{0, 1}`. -/
def cubeTail : ℕ → (List K → K) → List K → K
  | 0, h, pre => h pre
  | r + 1, h, pre => cubeTail r h (pre ++ [0]) + cubeTail r h (pre ++ [1])

/-- The partial sum of `g` after the challenges `pre`: `∑_b g(pre, b)` over the Boolean values `b`
of the coordinates from `pre.length` on (the `Sum_j` of ePrint 2025/753, proof of Lemma 6.6). -/
def partialSum (g : (Fin n → K) → K) (pre : List K) : K :=
  cubeTail (n - pre.length) (fun l => g (listPoint l)) pre

/-- The first round's true function of a summand of `r + 1` variables: `c ↦ ∑_i g(c, i)`. -/
def headRound (g : (Fin (r + 1) → K) → K) (c : K) : K :=
  ∑ i : Fin r → Bool, g (Fin.cons c (cube i))

/-- The first sum-check's summand `eq(τ, I) Ĝ(F̂(I), ŵ(I), Â(I), B̂(I))` on the five families
that it folds: the words `f`, the messages `w`, the evaluation points `A` and the two parts
`Bτ`, `Bx` of the circuit evaluation points. -/
noncomputable def levelSummand (S : EquationSystem F m κ k) (ω : K)
    (f : (Fin lam → Bool) → (Fin ν → Bool) → K) (w : (Fin lam → Bool) → Fin k → K)
    (A : (Fin lam → Bool) → Fin ν → K) (Bτ : (Fin lam → Bool) → Fin m → K)
    (Bx : (Fin lam → Bool) → Fin κ → K) (τ I : Fin lam → K) : K :=
  eqVal τ I * gVal S ω (mlFold I f) (mlFold I w) (mlFold I A) (mlFold I Bτ) (mlFold I Bx)

/-- The degree of a round of the first sum-check, for words on `{0,1}^ν` and `2^m` equations of
degree `d`: Construction 6.3's `1 + max {log n + 1, log M + d}`. -/
def firstDegree (ν m d : ℕ) : ℕ :=
  1 + max (ν + 1) (m + d)

/-- The first sum-check's partial sum after the challenges `pre`. -/
noncomputable def firstPartial (S : EquationSystem F m κ k) (τ : Fin lam → K) (ω : K)
    (cs : (Fin lam → Bool) → Claim K m κ ν) (Ws : (Fin lam → Bool) → AccWitness K k ν)
    (pre : List K) : K :=
  partialSum (firstSummand S τ ω cs Ws) pre

/-- The first sum-check's true round polynomial after the challenges `pre`. -/
noncomputable def firstRound (S : EquationSystem F m κ k) (τ : Fin lam → K) (ω : K)
    (cs : (Fin lam → Bool) → Claim K m κ ν) (Ws : (Fin lam → Bool) → AccWitness K k ν)
    (pre : List K) : K[X] :=
  roundPoly (firstDegree ν m S.degree) fun c => firstPartial S τ ω cs Ws (pre ++ [c])

/-- The second sum-check's partial sum after the challenges `pre`. -/
def secondPartial (ξ : Fin ρ → K) (ζs : (Fin ρ → Bool) → Fin ν → K) (f : (Fin ν → Bool) → K)
    (pre : List K) : K :=
  partialSum (secondSummand ξ ζs f) pre

/-- The second sum-check's true round polynomial after the challenges `pre`. -/
noncomputable def secondRound (ξ : Fin ρ → K) (ζs : (Fin ρ → Bool) → Fin ν → K)
    (f : (Fin ν → Bool) → K) (pre : List K) : K[X] :=
  roundPoly 2 fun c => secondPartial ξ ζs f (pre ++ [c])

end ProtogaLattice.Protocols.HashAccumulation
