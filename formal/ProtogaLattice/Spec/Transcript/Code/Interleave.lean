import ProtogaLattice.Spec.Transcript.Code.Basic

/-!
# Interleaved codes

The `m`-interleaving of a code (ePrint 2025/753, Definition 3.12): `m` codewords as one word
over the alphabet `Fin m → A`, a position's symbol being the `m` symbols the codewords have
there. Distance counts positions of this alphabet. DR-041 (section 1, step 3) hashes one such
symbol into one leaf of its tree.

* `interleave C m`: the words whose every row is a word of `C`.
* `eraseRow f i`: row `i` of a word with erasures. `correctRows ec`: the erasure corrector of the
  interleaved code that corrects each row with `ec`.
* `LinearCode.encodeRows`, `LinearCode.decodeRows`: `m` messages to an interleaved codeword and
  back.
-/

namespace ProtogaLattice.RoK.Code

variable {ι A : Type*} {m : ℕ}

/-- The `m`-interleaving of `C`: the words over `Fin m → A` whose row `i`, the symbols
`W j i` over the positions `j`, is a word of `C` for each `i`. -/
def interleave (C : Set (ι → A)) (m : ℕ) : Set (ι → Fin m → A) :=
  {W | ∀ i, (fun j => W j i) ∈ C}

/-- Row `i` of a word with erasures over `Fin m → A`, erased at the same positions. -/
def eraseRow (f : ι → Option (Fin m → A)) (i : Fin m) : ι → Option A :=
  fun j => (f j).map fun a => a i

/-- Erasure correction of the interleaved code, a row at a time: the word whose rows are the
corrections of the rows, if `ec` corrects them all. -/
def correctRows (ec : (ι → Option A) → Option (ι → A)) (f : ι → Option (Fin m → A)) :
    Option (ι → Fin m → A) :=
  if h : ∀ i, (ec (eraseRow f i)).isSome then some fun j i => (ec (eraseRow f i)).get (h i) j
  else none

namespace LinearCode

variable {F : Type*} [Field F] {k n : ℕ}

/-- The interleaved codeword of `m` messages: row `i` is the encoding of `msgs i`. -/
def encodeRows (C : LinearCode F k n) (msgs : Fin m → Fin k → F) : Fin n → Fin m → F :=
  fun j i => C.enc (msgs i) j

/-- The messages of an interleaved word: the decoding of each row. -/
def decodeRows (C : LinearCode F k n) (W : Fin n → Fin m → F) : Fin m → Fin k → F :=
  fun i => C.dec fun j => W j i

end LinearCode

end ProtogaLattice.RoK.Code
