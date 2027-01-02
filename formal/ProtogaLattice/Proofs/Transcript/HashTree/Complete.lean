import ProtogaLattice.Spec.Transcript.HashTree.Tree

/-!
# Completeness of the hash tree's authentication paths

* `pathDigest_openPath`, `verifies_openPath`: the honest path to a position of the tree's height
  gives its leaf the tree's root, so it verifies. `map_fst_openPath`: it is a path to that
  position.
* `SpongeTree.run_pathDigestM`: the sponge's path computation, with `O` answering its calls, is
  the path digest over the leaf and node hashes on `O`. `SpongeTree.verifiesOn_openOn`: the
  honest path on the sponge verifies, whatever answers the permutation's calls.
-/

namespace ProtogaLattice.RoK.HashTree

variable {L D : Type*} {a : ℕ} (leafHash : L → D) (nodeHash : (Fin a → D) → D)

/-- The honest path to a position of the tree's height gives its leaf the tree's root. -/
theorem pathDigest_openPath :
    ∀ (h : ℕ) (leaves : List (Fin a) → L) (pos : List (Fin a)), pos.length = h →
      pathDigest leafHash nodeHash (leaves pos) (openPath leafHash nodeHash h leaves pos) =
        root leafHash nodeHash h leaves
  | 0, _, [], _ => rfl
  | 0, _, _ :: _, hp => by simp at hp
  | _ + 1, _, [], hp => by simp at hp
  | h + 1, leaves, i :: pos, hp => by
    simp only [openPath, pathDigest, root]
    rw [pathDigest_openPath h (fun p => leaves (i :: p)) pos (by simpa using hp),
      Function.update_eq_self]

/-- **Completeness.** The honest path to a position of the tree's height verifies against the
tree's root. -/
theorem verifies_openPath (h : ℕ) (leaves : List (Fin a) → L) (pos : List (Fin a))
    (hp : pos.length = h) :
    Verifies leafHash nodeHash (root leafHash nodeHash h leaves) (leaves pos)
      (openPath leafHash nodeHash h leaves pos) :=
  pathDigest_openPath leafHash nodeHash h leaves pos hp

/-- The honest path to a position of the tree's height takes that position's children. -/
theorem map_fst_openPath :
    ∀ (h : ℕ) (leaves : List (Fin a) → L) (pos : List (Fin a)), pos.length = h →
      (openPath leafHash nodeHash h leaves pos).map Prod.fst = pos
  | 0, _, [], _ => rfl
  | 0, _, _ :: _, hp => by simp at hp
  | _ + 1, _, [], hp => by simp at hp
  | h + 1, leaves, i :: pos, hp => by
    simp only [openPath, List.map_cons]
    rw [map_fst_openPath h (fun p => leaves (i :: p)) pos (by simpa using hp)]

namespace SpongeTree

variable {F : Type*} [Add F] [Zero F] {r c : ℕ} (T : SpongeTree F c)
  (O : Block F r c → Block F r c)

/-- The sponge's path computation on `O` is the path digest over the hashes on `O`. -/
theorem run_pathDigestM (leaf : T.Leaf) :
    ∀ path : List (Step T.Digest T.arity),
      (T.pathDigestM leaf path).run O = pathDigest (T.leafOn O) (T.nodeOn O) leaf path
  | [] => rfl
  | (i, kids) :: path => by
    simp only [pathDigestM, OracleComp.bind_eq, OracleComp.run_bind, pathDigest]
    rw [run_pathDigestM leaf path]
    rfl

/-- **Completeness on the sponge.** Whatever answers the permutation's calls, the honest path to
a position of the tree's height verifies against the tree's root. -/
theorem verifiesOn_openOn (h : ℕ) (leaves : List (Fin T.arity) → T.Leaf)
    (pos : List (Fin T.arity)) (hp : pos.length = h) :
    T.VerifiesOn O (T.rootOn O h leaves) (leaves pos) (T.openOn O h leaves pos) :=
  verifies_openPath _ _ h leaves pos hp

end SpongeTree

end ProtogaLattice.RoK.HashTree
