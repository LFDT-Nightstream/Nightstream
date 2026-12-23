import ProtogaLattice.Spec.Transcript.HashTree.Tree
import ProtogaLattice.Spec.Transcript.Code.Interleave

/-!
# Committing an interleaved word in a hash tree

The commitment of `paper/decisions/DR-041-refresh-certificate.md`, section 1, step 3: one hash
tree (`Spec.Transcript.HashTree.Tree`) whose leaf at position `j` is the `j`-th symbol of an
interleaved word, a row of `T.width` field elements, one from each of `T.width` codewords
(`Spec.Transcript.Code.Interleave`).

* `digits a h j`: the position of the `j`-th leaf of a tree of arity `a` and height `h`, the
  digits of `j` in base `a`, the first child first.
* `SpongeTree.wordLeaves W`: the tree's leaves for a word `W` of `n` symbols, zero rows past the
  word's end.
* `SpongeTree.commit O h W`: the root. `SpongeTree.openAt O h W j`: the honest path to symbol
  `j`.
-/

namespace ProtogaLattice.RoK.HashTree

/-- The position of the `j`-th leaf, left to right, of a tree of arity `a` and height `h`. -/
def digits (a : ℕ) : ℕ → ℕ → List (Fin a)
  | 0, _ => []
  | h + 1, j =>
    if ha : 0 < a then ⟨j / a ^ h % a, Nat.mod_lt _ ha⟩ :: digits a h (j % a ^ h) else []

namespace SpongeTree

variable {F : Type*} [Add F] [Zero F] {r c : ℕ} (T : SpongeTree F c) {n : ℕ}

/-- The leaves of the tree that holds the word `W`: symbol `j` at the `j`-th position, and a
zero row at every position past the word's end. -/
def wordLeaves (W : Fin n → T.Leaf) : List (Fin T.arity) → T.Leaf :=
  fun pos => if h : index pos < n then W ⟨index pos, h⟩ else fun _ => 0

variable (O : Block F r c → Block F r c)

/-- **The commitment** to the word `W`: the root of the tree of height `h` over its symbols,
with `O` answering the permutation's calls. -/
def commit (h : ℕ) (W : Fin n → T.Leaf) : T.Digest :=
  T.rootOn O h (T.wordLeaves W)

/-- The honest opening of symbol `j` of `W`. -/
def openAt (h : ℕ) (W : Fin n → T.Leaf) (j : Fin n) : List (Step T.Digest T.arity) :=
  T.openOn O h (T.wordLeaves W) (digits T.arity h j)

end SpongeTree

end ProtogaLattice.RoK.HashTree
