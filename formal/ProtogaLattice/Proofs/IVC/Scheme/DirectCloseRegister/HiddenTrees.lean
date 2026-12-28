import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenSums
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.PointTable

/-!
# The trees of the committed points, and the tables that the register's sums read

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 11. Each
kind's accumulator has four tied trees in the packed table: of the first `lo` and the last `hi`
coordinates of `τ`, and of the same two halves of `α` padded with zeros to the length of `τ`.
Each tree is tied to the cells that hold the first message's points (`pointCell`), so the
verifier reads no coordinate of a point.

* `treeCoord`, `hiddenTrees`: **the layout**: tree `4 k + j` is tree `j` of the kind of
  index `k`.
* `hiddenTrees_point`, `hiddenTrees_coord_inside`, `hiddenTrees_node_inside`: the point that a
  tree is tied to is the first message's, and where the trees' cells are.
* `tieNode_leaf`, `hiddenTrees_tied`: **the four trees of a kind are tied to its `τ` and its
  padded `α`**, when every tree of the layout is tied to the point in its cells.
* `leafTable`, `leafWindow`, `leafMember`: **the six tables of a kind that the register's sums
  read**: the leaves of its four trees, the symbols of its word, and its `µ`; and the three
  members that name them.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh

local notation "Q" => Params.v1Modulus

variable {r D m ν ℓz : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]

/-- The first coordinate of a tree's half of its point: `0` for a tree of the first `lo`
coordinates and `lo` for a tree of the last. -/
def treeOffset (lo j : ℕ) : ℕ :=
  if j % 2 = 0 then 0 else lo

/-- **The cells of coordinate `s` of the point of a kind's tree `j`**: of `τ` for the trees `0`
and `1`, and of `α` for the trees `2` and `3`, with none past the end of the point. -/
def treeCoord (qbase m ν lo : ℕ) (kind : CircuitKind) (j s : ℕ) : Option (Fin 4 → ℕ) :=
  if j < 2 then
    if treeOffset lo j + s < m then some (pointCell qbase m ν kind (ν + (treeOffset lo j + s)))
    else none
  else if treeOffset lo j + s < ν then some (pointCell qbase m ν kind (treeOffset lo j + s))
  else none

/-- **The layout of the eight trees**, their nodes' cells from `tbase`. -/
def hiddenTrees (qbase m ν lo hi tbase : ℕ) : TieTrees where
  count := 8
  depth u := if u % 2 = 0 then lo else hi
  span := max lo hi
  base := tbase
  coord u s := treeCoord qbase m ν lo (kindAt (u / 4)) (u % 4) s

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
theorem hiddenTrees_depth (qbase m ν lo hi tbase k j : ℕ) :
    (hiddenTrees qbase m ν lo hi tbase).depth (4 * k + j) = if j % 2 = 0 then lo else hi := by
  have parity : (4 * k + j) % 2 = j % 2 := by omega
  unfold hiddenTrees
  simp only [parity]

variable {qbase : ℕ} {first : CircuitKind → Option (AccEntry r D m ν ℓz)} {kind : CircuitKind}
  {t : AccEntry r D m ν ℓz}

/-- **The point that a kind's tree is tied to is the first message's**: `τ` for the trees `0`
and `1`, and `α` for the trees `2` and `3`, each padded with zeros. -/
theorem hiddenTrees_point {a fbase : ℕ} (W : ℕ → ZMod Q) (entry : first kind = some t)
    (apart : qbase + 2 * pointWidth m ν ≤ fbase ∨ fbase + firstWidth ℓz a ≤ qbase)
    (lo hi tbase j : ℕ) (part : j < 4) (s : ℕ) :
    tiePoint (r := r) (hiddenTrees qbase m ν lo hi tbase)
        (accTable a fbase first (pointTable qbase first W)) (4 * kindIndex kind + j) s =
      if j < 2 then padPoint t.1.claim.τ (treeOffset lo j + s)
      else padPoint t.1.claim.α (treeOffset lo j + s) := by
  have quotient : (4 * kindIndex kind + j) / 4 = kindIndex kind := by omega
  have rest : (4 * kindIndex kind + j) % 4 = j := by omega
  unfold tiePoint hiddenTrees
  simp only [quotient, rest, kindAt_kindIndex]
  unfold treeCoord padPoint
  by_cases tau : j < 2
  · rw [ite_eq_left tau, ite_eq_left tau]
    by_cases small : treeOffset lo j + s < m
    · rw [ite_eq_left small, dite_eq_left small]
      refine (cellK_coords _ _ _ fun b =>
        accTable_point W entry apart (Nat.add_lt_add_left small ν) b).trans ?_
      exact pointAt_tau t.1 ⟨_, small⟩
    · rw [ite_eq_right small, dite_eq_right small]
      rfl
  · rw [ite_eq_right tau, ite_eq_right tau]
    by_cases short : treeOffset lo j + s < ν
    · rw [ite_eq_left short, dite_eq_left short]
      refine (cellK_coords _ _ _ fun b =>
        accTable_point W entry apart (Nat.lt_of_lt_of_le short (Nat.le_add_right _ _)) b).trans ?_
      exact pointAt_alpha t.1 ⟨_, short⟩
    · rw [ite_eq_right short, dite_eq_right short]
      rfl

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
/-- **The cells of a tree's point are cells of the points.** -/
theorem hiddenTrees_coord_inside (qbase m ν lo hi tbase u s : ℕ) (addr : Fin 4 → ℕ)
    (cells : (hiddenTrees qbase m ν lo hi tbase).coord u s = some addr) (b : Fin 4) :
    addr b < qbase + 2 * pointWidth m ν := by
  unfold hiddenTrees treeCoord at cells
  simp only at cells
  split_ifs at cells with tau small short
  · rw [← Option.some.inj cells]
    exact (pointCell_inside _ (Nat.add_lt_add_left small ν) b).2
  · rw [← Option.some.inj cells]
    exact (pointCell_inside _ (Nat.lt_of_lt_of_le short (Nat.le_add_right _ _)) b).2

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
/-- **The cells of a tree's nodes are below the end of the trees' cells.** -/
theorem hiddenTrees_node_inside (qbase m ν lo hi tbase u h : ℕ) (tree : u < 8)
    (node : h < 2 ^ (max lo hi + 1)) (b : Fin 4) :
    (hiddenTrees qbase m ν lo hi tbase).nodeAddr u h b <
      tbase + 4 * (8 * 2 ^ (max lo hi + 1)) := by
  have rows : u * 2 ^ (max lo hi + 1) ≤ 7 * 2 ^ (max lo hi + 1) :=
    Nat.mul_le_mul_right _ (by omega)
  have coordinate := b.isLt
  unfold TieTrees.nodeAddr hiddenTrees
  simp only
  omega

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
/-- **A leaf of a tree of positive depth is in its cells.** -/
theorem tieNode_leaf (L : TieTrees) (W : ℕ → ZMod Q) (u d j : ℕ) (positive : 1 ≤ d) :
    tieNode (r := r) L W u d j = cellK W (L.nodeAddr u (2 ^ d + j)) :=
  ite_eq_right (by omega)

/-- **The four trees of a kind are tied to its `τ` and its padded `α`**, when every tree of the
layout is tied to the point in its cells. -/
theorem hiddenTrees_tied {a fbase : ℕ} (W : ℕ → ZMod Q) (entry : first kind = some t)
    (apart : qbase + 2 * pointWidth m ν ≤ fbase ∨ fbase + firstWidth ℓz a ≤ qbase)
    (lo hi tbase : ℕ)
    (tied : ∀ u < 8, EqTied ((hiddenTrees qbase m ν lo hi tbase).depth u)
      (tiePoint (r := r) (hiddenTrees qbase m ν lo hi tbase)
        (accTable a fbase first (pointTable qbase first W)) u)
      (tieNode (r := r) (hiddenTrees qbase m ν lo hi tbase)
        (accTable a fbase first (pointTable qbase first W)) u)) :
    EqTied lo (padPoint t.1.claim.τ)
        (tieNode (r := r) (hiddenTrees qbase m ν lo hi tbase)
          (accTable a fbase first (pointTable qbase first W)) (4 * kindIndex kind + 0)) ∧
      EqTied hi (fun s => padPoint t.1.claim.τ (lo + s))
        (tieNode (r := r) (hiddenTrees qbase m ν lo hi tbase)
          (accTable a fbase first (pointTable qbase first W)) (4 * kindIndex kind + 1)) ∧
      EqTied lo (padPoint t.1.claim.α)
        (tieNode (r := r) (hiddenTrees qbase m ν lo hi tbase)
          (accTable a fbase first (pointTable qbase first W)) (4 * kindIndex kind + 2)) ∧
      EqTied hi (fun s => padPoint t.1.claim.α (lo + s))
        (tieNode (r := r) (hiddenTrees qbase m ν lo hi tbase)
          (accTable a fbase first (pointTable qbase first W)) (4 * kindIndex kind + 3)) := by
  have index := kindIndex_lt_two kind
  have tree := fun (j d : ℕ) (part : j < 4) (depth : (if j % 2 = 0 then lo else hi) = d) => by
    have at_tree := tied (4 * kindIndex kind + j) (by omega)
    rwa [hiddenTrees_depth, depth] at at_tree
  refine ⟨?_, ?_, ?_, ?_⟩
  · refine (tree 0 lo (by norm_num) (by simp)).congr fun s small => ?_
    rw [hiddenTrees_point W entry apart lo hi tbase 0 (by norm_num) s]
    simp [treeOffset]
  · refine (tree 1 hi (by norm_num) (by simp)).congr fun s small => ?_
    rw [hiddenTrees_point W entry apart lo hi tbase 1 (by norm_num) s]
    simp [treeOffset]
  · refine (tree 2 lo (by norm_num) (by simp)).congr fun s small => ?_
    rw [hiddenTrees_point W entry apart lo hi tbase 2 (by norm_num) s]
    simp [treeOffset]
  · refine (tree 3 hi (by norm_num) (by simp)).congr fun s small => ?_
    rw [hiddenTrees_point W entry apart lo hi tbase 3 (by norm_num) s]
    simp [treeOffset]

/-- **The weights of the six tables of the kind of index `k`**: for each coordinate `e`, row
`j` reads the leaf `j` of a tree, the symbol `j` of the word of the coefficients in the cells
`cAddr`, or the `µ` in the cells `muAddr`. Tables `(0, ·)` are the leaves of the trees of `τ`,
tables `(1, ·)` those of `α`, and tables `(2, ·)` the word and `µ`. -/
noncomputable def leafTable (L : TieTrees) (lo hi : ℕ) (cAddr : Fin (2 ^ ℓz) → Fin 4 → ℕ)
    (muAddr : Fin 4 → ℕ) (g : Fq4 Q r) (k : ℕ) :
    Fin 3 → Fin 2 → Fin 2 → ℕ → ℕ → Fq2 Q r :=
  ![![fun e j x => cellWeight e (L.nodeAddr (4 * k + 0) (2 ^ lo + j)) x,
      fun e j x => cellWeight e (L.nodeAddr (4 * k + 1) (2 ^ hi + j)) x],
    ![fun e j x => cellWeight e (L.nodeAddr (4 * k + 2) (2 ^ lo + j)) x,
      fun e j x => cellWeight e (L.nodeAddr (4 * k + 3) (2 ^ hi + j)) x],
    ![fun e j x => formWeight ((Fq4.towerBasis (q := Q) (r := r)).coord e) cAddr
        (fun n => (g ^ j) ^ n.val) x,
      fun e _ x => cellWeight e muAddr x]]

/-- **The window of the row's bits that numbers each table's rows.** -/
def leafWindow (lo hi : ℕ) : Fin 3 → Fin 2 → ℕ × ℕ :=
  ![![(0, lo), (lo, hi)], ![(0, lo), (lo, hi)], ![(0, lo + hi), (0, lo + hi)]]

/-- **The weights of the member that names the tables `(t, 0)` and `(t, 1)`**: values `0` and
`1` are the two coordinates of the first and values `2` and `3` those of the second, each at
the row that the table's window of the batch's row numbers. -/
noncomputable def leafMember (L : TieTrees) (lo hi : ℕ) (cAddr : Fin (2 ^ ℓz) → Fin 4 → ℕ)
    (muAddr : Fin 4 → ℕ) (g : Fq4 Q r) (k : ℕ) (t : Fin 3) : Fin 4 → ℕ → ℕ → Fq2 Q r :=
  Fin.append
    (fun (e : Fin 2) i x => leafTable L lo hi cAddr muAddr g k t 0 e
      (i / 2 ^ (leafWindow lo hi t 0).1 % 2 ^ (leafWindow lo hi t 0).2) x)
    (fun (e : Fin 2) i x => leafTable L lo hi cAddr muAddr g k t 1 e
      (i / 2 ^ (leafWindow lo hi t 1).1 % 2 ^ (leafWindow lo hi t 1).2) x)

end ProtogaLattice.Exec.Circuit.TwoSlotStep
