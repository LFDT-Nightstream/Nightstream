import ProtogaLattice.Spec.Transcript.Code.Commit

/-!
# The root of a hash tree as a computation on the permutation

`Spec.Transcript.HashTree.Tree` states the root of a tree over a table `O` that answers the
permutation's calls (`SpongeTree.rootOn`). Here the same root is a computation whose queries are
those calls, so its cost and its trace can be stated. Specification only.

* `OracleComp.collect n f`: the computations `f 0, …, f (n − 1)` in order, their results as a
  function on `Fin n`.
* `SpongeTree.rootM h leaves`: every leaf's hash and every node's hash of the tree of height `h`
  over `leaves`, the children of a node before the node, the first child first. It hashes each
  node of the tree once.
* `SpongeTree.commitM h W`: the same for the tree that holds the word `W`
  (`Spec.Transcript.Code.Commit`), zero rows past the word's end.
* `SpongeTree.rootCalls r h`: `arity ^ h` leaf hashes and `1 + arity + … + arity ^ (h − 1)` node
  hashes at rate `r`.
-/

namespace ProtogaLattice.RoK

namespace OracleComp

variable {T F α : Type*}

/-- The computations `f 0, …, f (n − 1)` one after the other, their results in order. -/
def collect : (n : ℕ) → (Fin n → OracleComp T F α) → OracleComp T F (Fin n → α)
  | 0, _ => .pure Fin.elim0
  | n + 1, f =>
    (f 0).bind fun x => (collect n fun i => f i.succ).bind fun xs => .pure (Fin.cons x xs)

end OracleComp

namespace HashTree.SpongeTree

variable {F : Type*} [Add F] [Zero F] {r c : ℕ} (T : SpongeTree F c)

/-- **The root of the tree of height `h` over `leaves`, recomputed from the leaves**: the roots
of a node's children, the first child first, and then the node's hash. -/
def rootM : ℕ → (List (Fin T.arity) → T.Leaf) → BlockComp F r c T.Digest
  | 0, leaves => T.leafHash (leaves [])
  | h + 1, leaves =>
    (OracleComp.collect T.arity fun i => rootM h fun pos => leaves (i :: pos)).bind T.nodeHash

/-- The commitment to the word `W` recomputed from its symbols: the root of the tree of height
`h` over them. -/
def commitM {n : ℕ} (h : ℕ) (W : Fin n → T.Leaf) : BlockComp F r c T.Digest :=
  T.rootM h (T.wordLeaves W)

/-- The permutation's calls in recomputing the root of a tree of height `h` at rate `r`: one
leaf hash for each of the `arity ^ h` leaves and one node hash for each of the
`1 + arity + … + arity ^ (h − 1)` nodes above them. -/
def rootCalls (r h : ℕ) : ℕ :=
  T.arity ^ h * Duplex.hashCalls r T.width T.digest +
    (∑ i ∈ Finset.range h, T.arity ^ i) * Duplex.hashCalls r (T.arity * T.digest) T.digest

end HashTree.SpongeTree

end ProtogaLattice.RoK
