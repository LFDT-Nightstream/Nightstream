import ProtogaLattice.Spec.Transcript.Code.Basic
import Mathlib.LinearAlgebra.Lagrange

/-!
# The Reed-Solomon code on distinct points

The code of `paper/decisions/DR-041-refresh-certificate.md`, section 1, step 2: the evaluations
at `n` points `x` of the polynomials of degree below `k`, over any field. Nothing here asks for a
subgroup of the field or a fast transform. The encoder is systematic (ePrint 2025/753,
Definition 3.8): a message is the codeword's first `k` symbols, so decoding reads them back.

* `lagrangeAt x S v y`: the value at `y` of the polynomial of degree below `#S` through the
  points `(x s, v s)`, `s ∈ S`, by Lagrange's formula in field operations.
* `words x k`: the codewords, a subspace.
* `encode x hk`, `decode hk`: the systematic encoder and its decoder.
* `correct x k`: erasure correction by interpolation through the first `k` kept positions.
* `geomPoints g n`: the points `1, g, …, g^(n-1)` of a geometric progression.
-/

namespace ProtogaLattice.RoK.Code.ReedSolomon

open Finset

variable {F : Type*} [Field F]

/-- The value at `y` of the polynomial of degree below `#S` that takes the value `v s` at `x s`
for each `s ∈ S`. -/
def lagrangeAt {ι : Type*} [DecidableEq ι] (x : ι → F) (S : Finset ι) (v : ι → F) (y : F) : F :=
  ∑ s ∈ S, v s * ∏ t ∈ S.erase s, (x s - x t)⁻¹ * (y - x t)

variable {n : ℕ}

/-- The Reed-Solomon codewords on the points `x`: the evaluations of the polynomials of degree
below `k`. -/
noncomputable def words (x : Fin n → F) (k : ℕ) : Submodule F (Fin n → F) :=
  (Polynomial.degreeLT F k).map (LinearMap.pi fun j => Polynomial.leval (x j))

/-- The systematic encoder: the codeword whose first `k` symbols are the message. -/
def encode (x : Fin n → F) {k : ℕ} (hk : k ≤ n) : (Fin k → F) →ₗ[F] (Fin n → F) where
  toFun m j := lagrangeAt (fun s : Fin k => x (Fin.castLE hk s)) univ m (x j)
  map_add' m m' := by
    funext j
    simp [lagrangeAt, add_mul, sum_add_distrib]
  map_smul' a m := by
    funext j
    simp [lagrangeAt, mul_sum, mul_assoc]

/-- The decoder: a codeword's first `k` symbols. -/
def decode {k : ℕ} (hk : k ≤ n) (w : Fin n → F) : Fin k → F :=
  fun s => w (Fin.castLE hk s)

/-- The positions a word with erasures keeps, in order. -/
def keptList {A : Type*} (f : Fin n → Option A) : List (Fin n) :=
  (List.finRange n).filter fun j => (f j).isSome

/-- The evaluations of the polynomial of degree below `k` through the first `k` kept symbols. -/
def candidate (x : Fin n → F) (k : ℕ) (f : Fin n → Option F) : Fin n → F :=
  fun j => lagrangeAt x ((keptList f).take k).toFinset (fun s => (f s).getD 0) (x j)

/-- **Erasure correction by interpolation.** With at least `k` kept symbols, interpolate the
first `k` and return the evaluations if they have every kept symbol. -/
def correct [DecidableEq F] (x : Fin n → F) (k : ℕ) (f : Fin n → Option F) :
    Option (Fin n → F) :=
  if k ≤ (keptList f).length ∧ Consistent f (candidate x k f) then some (candidate x k f)
  else none

/-- The points `1, g, …, g^(n-1)`. -/
def geomPoints (g : F) (n : ℕ) : Fin n → F := fun j => g ^ (j : ℕ)

end ProtogaLattice.RoK.Code.ReedSolomon
