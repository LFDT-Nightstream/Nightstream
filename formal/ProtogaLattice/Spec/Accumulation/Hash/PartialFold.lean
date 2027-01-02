import ProtogaLattice.Spec.Accumulation.Hash.Rounds
import ProtogaLattice.Spec.Transcript.Code.Agreement

/-!
# Partial folds of a family

Paper: ePrint 2025/753, proof of Lemma 6.6: with `f_{0,i} := f_i`, the family after `j` challenges
of the first sum-check is `f_{j,i} := ∑_b eq(γ_j, b) f_{j−1,(b,i)}`, and the new accumulator's word
is the family after all `λ`. Specification only.

A family is indexed by `{0,1}^λ`, and challenge `j + 1` folds coordinate `j`. Two forms are given.

* `foldHead c v` folds the first coordinate with `c`: the family
  `i ↦ (1 − c) v_(0,i) + c v_(1,i)` on one coordinate fewer. In the binary order of `binEquiv` it
  combines the neighbours `2 i` and `2 i + 1`. `headPair v i` is that pair of words, in the shape
  that `Code.AgreementFails` reads.
* `mixPoint pre b` is the point with the challenges `pre` on its first coordinates and the bits of
  `b` on the others, and `prefixFold pre v` is the family folded with the prefix `pre`,
  `b ↦ ∑_i eq(mixPoint pre b, i) v_i`. It is indexed by the whole cube and reads only the
  coordinates of `b` from `pre.length` on. `prefixPair pre v b` is the pair that the next
  challenge combines.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open ProtogaLattice.RoK

variable {K : Type*} [Field K] {lam : ℕ}

/-- The family with its first coordinate folded with `c`: `i ↦ (1 − c) v_(0,i) + c v_(1,i)`
(ePrint 2025/753, proof of Lemma 6.6, `f_{j,i} = ∑_b eq(γ_j, b) f_{j−1,(b,i)}`). -/
def foldHead {V : Type*} [AddCommMonoid V] [Module K V] (c : K)
    (v : (Fin (lam + 1) → Bool) → V) (i : Fin lam → Bool) : V :=
  (1 - c) • v (Fin.cons false i) + c • v (Fin.cons true i)

/-- The two words that folding the first coordinate combines at `i`. -/
def headPair {ι : Type*} (v : (Fin (lam + 1) → Bool) → ι → K) (i : Fin lam → Bool) :
    Fin 2 → ι → K :=
  ![v (Fin.cons false i), v (Fin.cons true i)]

/-- The point with the challenges `pre` on its first coordinates and the bits of `b` on the
others. -/
def mixPoint (pre : List K) (b : Fin lam → Bool) : Fin lam → K :=
  fun i => if h : (i : ℕ) < pre.length then pre[i] else cube b i

/-- The family folded with the prefix `pre` of the challenges: `b ↦ ∑_i eq(mixPoint pre b, i) v_i`.
It reads only the coordinates of `b` from `pre.length` on. -/
def prefixFold {V : Type*} [AddCommMonoid V] [Module K V] (pre : List K)
    (v : (Fin lam → Bool) → V) (b : Fin lam → Bool) : V :=
  mlFold (mixPoint pre b) v

/-- The two words that the challenge after `pre` combines at `b`: the folds with the prefix `pre`
at coordinate `j` of `b` set to `0` and to `1`. -/
def prefixPair {ι : Type*} (pre : List K) (v : (Fin lam → Bool) → ι → K) (j : Fin lam)
    (b : Fin lam → Bool) : Fin 2 → ι → K :=
  ![prefixFold pre v (Function.update b j false), prefixFold pre v (Function.update b j true)]

end ProtogaLattice.Protocols.HashAccumulation
