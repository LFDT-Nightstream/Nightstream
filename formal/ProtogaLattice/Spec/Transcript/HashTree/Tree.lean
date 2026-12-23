import ProtogaLattice.Spec.Transcript.Duplex.Model
import Mathlib.Logic.Equiv.Fin.Basic

/-!
# A Merkle tree on DR-008's duplex sponge

A hash tree of fixed arity and height, first over any leaf hash and node hash, then over DR-008's
sponge (`Spec.Transcript.Duplex.Model`) under two capacities, one for leaves and one for nodes
(DR-008's tags, `paper/decisions/DR-008-recursion-transcript.md`). A position is the list of
children taken from the root down.

* `HashTree.root leafHash nodeHash h leaves`: the root of the tree of height `h` over the leaves
  `leaves pos`. `ofList` indexes a list of leaves by position.
* `HashTree.Step`, `pathDigest`, `Verifies`: an authentication path, the root down, each level
  the child taken and the node's children; the digest it gives a leaf; and the check against a
  root. `openPath` is the honest path, and `pathNodes` lists the nodes a path hashes.
* `Duplex.hashVec`: the sponge's hash of a vector of field elements, as a digest of `d` elements.
  `flat` and `unflat` write a node's children as one vector and read them back.
* `SpongeTree`: the arity, the leaf width, the digest length and the two capacities.
  `SpongeTree.leafHash`, `nodeHash` and `pathDigestM` are computations whose queries are the
  permutation's calls. `leafOn`, `nodeOn`, `rootOn` and `VerifiesOn` answer the calls with `O`.
-/

namespace ProtogaLattice.RoK

namespace HashTree

variable {L D : Type*} {a : ℕ}

/-- One level of an authentication path: the child taken, and the node's children. The entry at
the child taken is not read. -/
abbrev Step (D : Type*) (a : ℕ) := Fin a × (Fin a → D)

/-- The root of the tree of height `h` whose leaf at the position `pos`, the children taken from
the root down, is `leaves pos`. -/
def root (leafHash : L → D) (nodeHash : (Fin a → D) → D) : ℕ → (List (Fin a) → L) → D
  | 0, leaves => leafHash (leaves [])
  | h + 1, leaves => nodeHash fun i => root leafHash nodeHash h fun pos => leaves (i :: pos)

/-- The digest an authentication path, the root down, gives the leaf `leaf`. -/
def pathDigest (leafHash : L → D) (nodeHash : (Fin a → D) → D) (leaf : L) : List (Step D a) → D
  | [] => leafHash leaf
  | (i, kids) :: path =>
    nodeHash (Function.update kids i (pathDigest leafHash nodeHash leaf path))

/-- The nodes an authentication path hashes for the leaf `leaf`, the root's first. -/
def pathNodes (leafHash : L → D) (nodeHash : (Fin a → D) → D) (leaf : L) :
    List (Step D a) → List (Fin a → D)
  | [] => []
  | (i, kids) :: path =>
    Function.update kids i (pathDigest leafHash nodeHash leaf path) ::
      pathNodes leafHash nodeHash leaf path

/-- The path opens `leaf` against the root `rt`, at the position `path.map Prod.fst`. -/
def Verifies (leafHash : L → D) (nodeHash : (Fin a → D) → D) (rt : D) (leaf : L)
    (path : List (Step D a)) : Prop :=
  pathDigest leafHash nodeHash leaf path = rt

instance [DecidableEq D] (leafHash : L → D) (nodeHash : (Fin a → D) → D) (rt : D) (leaf : L)
    (path : List (Step D a)) : Decidable (Verifies leafHash nodeHash rt leaf path) :=
  inferInstanceAs (Decidable (_ = _))

/-- The honest authentication path to the position `pos` in the tree of height `h` over
`leaves`. -/
def openPath (leafHash : L → D) (nodeHash : (Fin a → D) → D) :
    ℕ → (List (Fin a) → L) → List (Fin a) → List (Step D a)
  | h + 1, leaves, i :: pos =>
    (i, fun j => root leafHash nodeHash h fun p => leaves (j :: p)) ::
      openPath leafHash nodeHash h (fun p => leaves (i :: p)) pos
  | _, _, _ => []

/-- A position's index among the leaves, left to right. -/
def index (pos : List (Fin a)) : ℕ :=
  pos.foldl (fun n i => n * a + i) 0

/-- A list of leaves by position, `pad` past its end. -/
def ofList (pad : L) (leaves : List L) (pos : List (Fin a)) : L :=
  leaves.getD (index pos) pad

end HashTree

namespace Duplex

variable {F : Type*} {r c : ℕ}

/-- The sponge's hash of the vector `v` from the capacity `root`, as a digest of `d` elements. -/
def hashVec [Add F] [Zero F] (d : ℕ) (root : Fin c → F) {n : ℕ} (v : Fin n → F) :
    BlockComp F r c (Fin d → F) :=
  (fun out i => out.getD i 0) <$> hash root (List.ofFn v) d

/-- A node's `a` children of `d` elements each as one vector, the first child first. -/
def flat {a d : ℕ} (kids : Fin a → Fin d → F) : Fin (a * d) → F :=
  fun k => kids (finProdFinEquiv.symm k).1 (finProdFinEquiv.symm k).2

/-- A vector of `a d` elements as `a` children of `d` elements each. -/
def unflat {a d : ℕ} (v : Fin (a * d) → F) : Fin a → Fin d → F :=
  fun i j => v (finProdFinEquiv (i, j))

@[simp] theorem unflat_flat {a d : ℕ} (kids : Fin a → Fin d → F) : unflat (flat kids) = kids := by
  funext i j
  simp [unflat, flat]

end Duplex

namespace HashTree

/-- A hash tree on the sponge: the arity, the leaf width, the digest length, and the capacities
that leaf hashes and node hashes start from. -/
structure SpongeTree (F : Type*) (c : ℕ) where
  arity : ℕ
  width : ℕ
  digest : ℕ
  leafRoot : Fin c → F
  nodeRoot : Fin c → F

namespace SpongeTree

variable {F : Type*} [Add F] [Zero F] {r c : ℕ} (T : SpongeTree F c)

/-- A leaf of the tree: a row of `width` field elements. -/
abbrev Leaf : Type _ := Fin T.width → F

/-- A digest of the tree: `digest` field elements. -/
abbrev Digest : Type _ := Fin T.digest → F

/-- A leaf's digest: the sponge's hash of the row from the leaf capacity. -/
def leafHash (row : T.Leaf) : BlockComp F r c T.Digest :=
  Duplex.hashVec T.digest T.leafRoot row

/-- A node's digest: the sponge's hash of its children from the node capacity. -/
def nodeHash (kids : Fin T.arity → T.Digest) : BlockComp F r c T.Digest :=
  Duplex.hashVec T.digest T.nodeRoot (Duplex.flat kids)

/-- The digest an authentication path gives a leaf, the leaf's hash first and the root's last. -/
def pathDigestM (leaf : T.Leaf) : List (Step T.Digest T.arity) → BlockComp F r c T.Digest
  | [] => T.leafHash leaf
  | (i, kids) :: path =>
    pathDigestM leaf path >>= fun g => T.nodeHash (Function.update kids i g)

variable (O : Block F r c → Block F r c)

/-- A leaf's digest with `O` answering the permutation's calls. -/
def leafOn (row : T.Leaf) : T.Digest :=
  (T.leafHash row).run O

/-- A node's digest with `O` answering the permutation's calls. -/
def nodeOn (kids : Fin T.arity → T.Digest) : T.Digest :=
  (T.nodeHash kids).run O

/-- The root of the tree of height `h` over `leaves`, with `O` answering the calls. -/
def rootOn (h : ℕ) (leaves : List (Fin T.arity) → T.Leaf) : T.Digest :=
  root (T.leafOn O) (T.nodeOn O) h leaves

/-- The path opens `leaf` against `rt`, with `O` answering the calls. -/
def VerifiesOn (rt : T.Digest) (leaf : T.Leaf) (path : List (Step T.Digest T.arity)) : Prop :=
  Verifies (T.leafOn O) (T.nodeOn O) rt leaf path

instance [DecidableEq F] (rt : T.Digest) (leaf : T.Leaf) (path : List (Step T.Digest T.arity)) :
    Decidable (T.VerifiesOn O rt leaf path) :=
  inferInstanceAs (Decidable (Verifies _ _ _ _ _))

/-- The honest path to `pos` in the tree of height `h` over `leaves`, with `O` answering. -/
def openOn (h : ℕ) (leaves : List (Fin T.arity) → T.Leaf) (pos : List (Fin T.arity)) :
    List (Step T.Digest T.arity) :=
  openPath (T.leafOn O) (T.nodeOn O) h leaves pos

end SpongeTree

end HashTree

end ProtogaLattice.RoK
