import Mathlib.InformationTheory.Hamming
import Mathlib.Algebra.Module.Submodule.Range
import Mathlib.Algebra.Field.Rat
import Mathlib.Order.Lattice.Nat
import Mathlib.Data.Fintype.Pi

/-!
# Codes: distance, erasure correction and linear codes

The codes of `paper/decisions/DR-041-refresh-certificate.md`, section 1, in the terms of WARP
(Bünz, Chiesa, Fenzi and Wang, ePrint 2025/753), Section 3.4. A code is a set of words
`ι → A` over an alphabet `A`; distance is Mathlib's `hammingDist`, a count of positions.

* `HasDist C d`: two distinct words of `C` differ in at least `d` positions. `minDist C` is the
  least distance between two (Definition 3.7), `relDist C` its share of the length, and
  `distTo C w` the distance from a word to the code.
* `uniqueRadius d`: the largest `e` with `2 e < d`.
* `erasures f`, `Consistent f u`, `disagree f u`: for a word `f` with erased positions, the
  erased positions, "`u` has every symbol `f` keeps", and the positions where `f` does not have
  `u`'s symbol.
* `IsErasureCorrector C d ec`: Definition 3.9. `correct C d` is the corrector of any code, chosen
  classically. `restrict S f` erases the positions outside `S`.
* `LinearCode F k n`: Definition 3.6, a linear encoder of messages of length `k` into words of
  length `n` with a decoder. `words` is its image, `rate` is `k / n`.
-/

namespace ProtogaLattice.RoK.Code

open Finset

section Words

variable {ι A : Type*} [Fintype ι] [DecidableEq A]

/-- Two distinct words of `C` differ in at least `d` positions. -/
def HasDist (C : Set (ι → A)) (d : ℕ) : Prop :=
  ∀ u ∈ C, ∀ v ∈ C, u ≠ v → d ≤ hammingDist u v

/-- The minimum distance of `C` (ePrint 2025/753, Definition 3.7), as a count of positions: the
least distance between two distinct words, and `0` for a code with at most one word. -/
noncomputable def minDist (C : Set (ι → A)) : ℕ :=
  sInf {d | ∃ u ∈ C, ∃ v ∈ C, u ≠ v ∧ hammingDist u v = d}

/-- The minimum distance as a share of the length, the `δ(C)` of ePrint 2025/753,
Definition 3.7. -/
noncomputable def relDist (C : Set (ι → A)) : ℚ :=
  minDist C / Fintype.card ι

/-- The distance from the word `w` to the code `C`, and `0` for the empty code. -/
noncomputable def distTo (C : Set (ι → A)) (w : ι → A) : ℕ :=
  sInf {d | ∃ u ∈ C, hammingDist w u = d}

/-- The unique decoding radius of a code of distance `d`: the largest `e` with `2 e < d`. -/
def uniqueRadius (d : ℕ) : ℕ := (d - 1) / 2

/-- The erased positions of a word with erasures. -/
def erasures (f : ι → Option A) : Finset ι := univ.filter fun j => f j = none

/-- The word `u` has every symbol that `f` keeps. -/
def Consistent (f : ι → Option A) (u : ι → A) : Prop := ∀ j, f j = none ∨ f j = some (u j)

instance (f : ι → Option A) (u : ι → A) : Decidable (Consistent f u) :=
  inferInstanceAs (Decidable (∀ _, _))

/-- The positions where `f` does not have the symbol of `u`: erased, or another symbol. -/
def disagree (f : ι → Option A) (u : ι → A) : Finset ι := univ.filter fun j => f j ≠ some (u j)

/-- `f` with the positions outside `S` erased. -/
def restrict [DecidableEq ι] (S : Finset ι) (f : ι → Option A) : ι → Option A :=
  fun j => if j ∈ S then f j else none

/-- **Erasure correction** (ePrint 2025/753, Definition 3.9) for a code `C` of distance `d`: `ec`
returns `u` exactly when fewer than `d` positions of the input are erased and `u` is a word of
`C` with every symbol the input keeps. Otherwise it returns `none`. -/
def IsErasureCorrector (C : Set (ι → A)) (d : ℕ) (ec : (ι → Option A) → Option (ι → A)) : Prop :=
  ∀ f u, ec f = some u ↔ #(erasures f) < d ∧ u ∈ C ∧ Consistent f u

open Classical in
/-- The erasure corrector of any code, by choice: a word of `C` with every symbol the input
keeps, when fewer than `d` positions are erased. `isErasureCorrector_correct` is its
correctness for a code of distance `d`. -/
noncomputable def correct (C : Set (ι → A)) (d : ℕ) (f : ι → Option A) : Option (ι → A) :=
  if h : #(erasures f) < d ∧ ∃ u, u ∈ C ∧ Consistent f u then some h.2.choose else none

end Words

/-- A linear code over a field (ePrint 2025/753, Definition 3.6) with message length `k` and
codeword length `n`: a linear encoder and a decoder that inverts it, so the encoder is
injective. -/
structure LinearCode (F : Type*) [Field F] (k n : ℕ) where
  enc : (Fin k → F) →ₗ[F] (Fin n → F)
  dec : (Fin n → F) → Fin k → F
  dec_enc : ∀ m, dec (enc m) = m

namespace LinearCode

variable {F : Type*} [Field F] {k n : ℕ}

/-- The codewords: the encoder's image, a subspace of dimension `k` (`finrank_words`). -/
def words (C : LinearCode F k n) : Submodule F (Fin n → F) := LinearMap.range C.enc

/-- The rate `k / n`. -/
def rate (_C : LinearCode F k n) : ℚ := k / n

end LinearCode

end ProtogaLattice.RoK.Code
