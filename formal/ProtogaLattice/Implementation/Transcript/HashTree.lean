import ProtogaLattice.Implementation.Transcript.FiatShamir.Duplex
import ProtogaLattice.Spec.Transcript.HashTree.Tree

/-!
# The hash tree's tags on DR-008's sponge over `F_q`

`Spec.Transcript.HashTree.Tree` hashes leaves and nodes with DR-008's sponge from two capacities.
Here they are DR-008's tags (`paper/decisions/DR-008-recursion-transcript.md`) of two new domains,
so a leaf hash, a node hash and a transcript start from three different capacities.

* `leafTag`, `nodeTag`: the tags of the patterns "absorb a row, squeeze a digest" and "absorb the
  children, squeeze a digest", which bind the leaf width, the arity and the digest length.
* `shape`: the tree on rate 12 and capacity 4 with those tags. Its functions run on a permutation
  `S.permute` of a `Duplex.Sponge`, DR-008's `Duplex.v1` or any other.
-/

namespace ProtogaLattice.Exec.HashTree

open Duplex

variable {q : Nat} [NeZero q]

/-- The tag of a leaf hash: absorb a row of `width` elements, squeeze `digest` elements. -/
def leafTag (params : List Nat) (width digest : Nat) : Fin q × Fin q :=
  tag "ProtogaLattice/v1/tree-leaf/poseidon2" params
    [absorbPattern "tree/leaf" width, squeezePattern "tree/digest" kindF digest]

/-- The tag of a node hash: absorb `arity` children of `digest` elements, squeeze `digest`. -/
def nodeTag (params : List Nat) (arity digest : Nat) : Fin q × Fin q :=
  tag "ProtogaLattice/v1/tree-node/poseidon2" params
    [absorbPattern "tree/children" (arity * digest), squeezePattern "tree/digest" kindF digest]

/-- The tree of the given arity, leaf width and digest length on DR-008's sponge, its leaf and
node hashes starting from the two tags. -/
abbrev shape (params : List Nat) (arity width digest : Nat) :
    RoK.HashTree.SpongeTree (Fin q) capacity where
  arity := arity
  width := width
  digest := digest
  leafRoot := rootOf (leafTag params width digest)
  nodeRoot := rootOf (nodeTag params arity digest)

end ProtogaLattice.Exec.HashTree
