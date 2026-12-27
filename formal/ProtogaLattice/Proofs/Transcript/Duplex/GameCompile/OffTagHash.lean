import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.JointChecked
import ProtogaLattice.Spec.Transcript.HashTree.Tree

/-!
# The sponge's hashes and a hash tree's paths query off the tag

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

`Game.compiled_aux_checked` (`Proofs.Transcript.Duplex.GameCompile.JointAux`) asks of the check
that each of its queries is at a state with a chain from a root other than the sponge's tag
(`OffTag`). `OffTag.run` gives it for the sponge's operations from another root. Here it is
carried to the computations that a verifier of hash trees is made of.

* `OffTag.of_trace`, `OffTag.map`, `OffTag.ite`: a computation with the calls of another, a
  mapped result, and a branch on a proposition.
* `Duplex.trace_hash`, `OffTag.hash`, `OffTag.hashVec`: the sponge as a hash from a root other
  than the tag.
* `OffTag.leafHash`, `OffTag.nodeHash`, `OffTag.pathDigestM`: **a hash tree's leaf, node and
  path** when the tree's two roots are roots other than the tag.
-/

namespace ProtogaLattice.Compression.Game

open ProtogaLattice.RoK ProtogaLattice.RoK.HashTree

variable {F : Type} [AddCommGroup F] {r c : ℕ} {roots : Finset (Fin c → F)} {tag : Fin c → F}

omit [AddCommGroup F] in
/-- A computation with the calls of a computation off the tag is off the tag. -/
theorem OffTag.of_trace {β δ : Type} {A : BlockComp F r c β} {B : BlockComp F r c δ}
    (hA : OffTag roots tag A) (same : ∀ O, B.trace O = A.trace O) : OffTag roots tag B := by
  intro O p hp
  rw [same O] at hp ⊢
  exact hA O p hp

omit [AddCommGroup F] in
/-- A mapped result keeps the calls. -/
theorem OffTag.map {β δ : Type} {A : BlockComp F r c β} (hA : OffTag roots tag A) (f : β → δ) :
    OffTag roots tag (f <$> A) :=
  hA.of_trace fun O => OracleComp.trace_map f A O

omit [AddCommGroup F] in
/-- A branch on a proposition is off the tag when both sides are. -/
theorem OffTag.ite {β : Type} {A B : BlockComp F r c β} (p : Prop) [Decidable p]
    (hA : OffTag roots tag A) (hB : OffTag roots tag B) :
    OffTag roots tag (if p then A else B) := by
  split
  · exact hA
  · exact hB

end ProtogaLattice.Compression.Game

namespace ProtogaLattice.RoK.Duplex

variable {F : Type} [AddCommGroup F] {r c : ℕ}

/-- The sponge as a hash has the calls of an absorb and a squeeze from the root. -/
theorem trace_hash (root : Fin c → F) (xs : List F) (n : ℕ) (O : Block F r c → Block F r c) :
    (hash (r := r) root xs n).trace O = (run (r := r) root [.absorb xs, .squeeze n]).trace O := by
  simp only [run, hash, List.foldlM_cons, List.foldlM_nil, step, OracleComp.bind_eq,
    OracleComp.trace_bind, OracleComp.run_map, OracleComp.trace_map]
  exact (congrArg₂ List.append rfl (List.append_nil _)).symm

end ProtogaLattice.RoK.Duplex

namespace ProtogaLattice.Compression.Game

open ProtogaLattice.RoK ProtogaLattice.RoK.HashTree

variable {F : Type} [AddCommGroup F] {r c : ℕ} {roots : Finset (Fin c → F)} {tag : Fin c → F}

/-- **The sponge as a hash from a root other than the tag.** -/
theorem OffTag.hash {root : Fin c → F} (hroot : root ∈ roots) (hne : root ≠ tag) (xs : List F)
    (n : ℕ) : OffTag roots tag (Duplex.hash (r := r) root xs n) :=
  (OffTag.run hroot hne [.absorb xs, .squeeze n]).of_trace fun O => Duplex.trace_hash root xs n O

/-- The hash of a vector from a root other than the tag. -/
theorem OffTag.hashVec {root : Fin c → F} (hroot : root ∈ roots) (hne : root ≠ tag) (d : ℕ)
    {n : ℕ} (v : Fin n → F) : OffTag roots tag (Duplex.hashVec (r := r) d root v) :=
  (OffTag.hash hroot hne (List.ofFn v) d).map _

variable (T : SpongeTree F c)

/-- A leaf's hash, for a tree whose leaf root is a root other than the tag. -/
theorem OffTag.leafHash (hroot : T.leafRoot ∈ roots) (hne : T.leafRoot ≠ tag) (row : T.Leaf) :
    OffTag roots tag (T.leafHash (r := r) row) :=
  OffTag.hashVec hroot hne _ _

/-- A node's hash, for a tree whose node root is a root other than the tag. -/
theorem OffTag.nodeHash (hroot : T.nodeRoot ∈ roots) (hne : T.nodeRoot ≠ tag)
    (kids : Fin T.arity → T.Digest) : OffTag roots tag (T.nodeHash (r := r) kids) :=
  OffTag.hashVec hroot hne _ _

/-- **A path's digest**, for a tree whose two roots are roots other than the tag. -/
theorem OffTag.pathDigestM (hleaf : T.leafRoot ∈ roots) (leafNe : T.leafRoot ≠ tag)
    (hnode : T.nodeRoot ∈ roots) (nodeNe : T.nodeRoot ≠ tag) (leaf : T.Leaf) :
    ∀ path : List (Step T.Digest T.arity), OffTag roots tag (T.pathDigestM (r := r) leaf path)
  | [] => OffTag.leafHash T hleaf leafNe leaf
  | (_, _) :: path =>
    (OffTag.pathDigestM hleaf leafNe hnode nodeNe leaf path).bind fun _ =>
      OffTag.nodeHash T hnode nodeNe _

end ProtogaLattice.Compression.Game
