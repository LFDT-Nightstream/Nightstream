import ProtogaLattice.Proofs.Compression.Fresh.Direct.TowerTieRows
import ProtogaLattice.Proofs.Compression.Fresh.Direct.EqTieRows
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccForms

/-!
# The tie members of committed trees on the packed table

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 11. A point of
`K = F_{q^4}` that the register keeps committed has a tree of partial products of `eq` in cells
of the packed table (`EqTied`). Several trees share the two tie members of `Extension.ties`.
Tree `u` has the rows from `u · 2^span`: row `u · 2^span + h` is the node of heap number `h`,
from `1` for the root, whose children are the nodes `2 h` and `2 h + 1`. A node of level `k` is
tied to the coordinate `depth u − 1 − k` of the tree's point. The root is not a cell: it is
the known value 1 of the first tie member.

* `TieTrees`: the trees' count, depths, rows, cells, and the cells of each point's coordinates.
* `cellWeight`, `cubeSum_cellWeight`, `tower_value`: the weights that read a coordinate over
  `F_{q^2}` of an element on four cells.
* `tieWeightsA`, `tieWeightsB`, `tieRoot`: **the weights and the known part of the tie
  members.**
* `tieNode`, `tiePoint`: the tree and the point that the cells hold.
* `ties_tied`: **a table that clears the two tie members holds tied trees** of the points in
  the cells.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset ProtogaLattice.Exec ProtogaLattice.Compression.Lib

variable {q r : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [Fact (TowerNonSquare q r)]

/-- **The weight of the cell `x`** in coordinate `e` over `F_{q^2}` of the element on the four
cells `addr`. -/
noncomputable def cellWeight (e : Fin 2) (addr : Fin 4 → ℕ) (x : ℕ) : Fq2 q r :=
  formWeight ((Fq4.towerBasis (q := q) (r := r)).coord e) (fun _ : Unit => addr) (fun _ => 1) x

/-- **The table against a coordinate's weights is the coordinate of the element in the
cells.** -/
theorem cubeSum_cellWeight (e : Fin 2) (addr : Fin 4 → ℕ) (w : ℕ) (W : ℕ → ZMod q)
    (inside : ∀ b, addr b < 2 ^ w) :
    cubeSum w (fun x => algebraMap (ZMod q) (Fq2 q r) (W x) * cellWeight e addr x) =
      (Fq4.towerBasis (q := q) (r := r)).coord e (cellK W addr) := by
  unfold cellWeight
  rw [cubeSum_formWeight _ _ _ w W fun _ b => inside b]
  simp

/-- An element of `F_{q^4}` is its two coordinates over `F_{q^2}` on `1` and the generator. -/
theorem tower_value (x : Fq4 q r) :
    algebraMap (Fq2 q r) (Fq4 q r) ((Fq4.towerBasis (q := q) (r := r)).coord 0 x) +
      algebraMap (Fq2 q r) (Fq4 q r) ((Fq4.towerBasis (q := q) (r := r)).coord 1 x) * Fq4.gen =
        x := by
  have sum := (Fq4.towerBasis (q := q) (r := r)).sum_repr x
  rw [Fin.sum_univ_two, Fq4.towerBasis_zero, Fq4.towerBasis_one, Algebra.smul_def,
    Algebra.smul_def, mul_one] at sum
  exact sum

/-- **The layout of the committed trees**: `count` trees, tree `u` of depth `depth u` on the
rows from `u · 2^span`, its nodes' cells from `base`, and the four cells `coord u s` of the
coordinate `s` of its point, or none for a coordinate that is zero. -/
structure TieTrees where
  count : ℕ
  depth : ℕ → ℕ
  span : ℕ
  base : ℕ
  coord : ℕ → ℕ → Option (Fin 4 → ℕ)

namespace TieTrees

variable (L : TieTrees)

/-- The four cells of node `h` of tree `u`. -/
def nodeAddr (u h : ℕ) (b : Fin 4) : ℕ :=
  L.base + (4 * (u * 2 ^ (L.span + 1) + h) + b.val)

/-- Row `i` is a node with children of one of the trees. -/
def Internal (i : ℕ) : Prop :=
  i / 2 ^ L.span < L.count ∧ 1 ≤ i % 2 ^ L.span ∧
    i % 2 ^ L.span < 2 ^ L.depth (i / 2 ^ L.span)

instance (i : ℕ) : Decidable (L.Internal i) := by
  unfold Internal
  infer_instance

end TieTrees

variable (L : TieTrees)

/-- **The weights of the first tie member**: the two coordinates of the row's node, unless it
is a root, and of the coordinate of the point that the node's level is tied to. -/
noncomputable def tieWeightsA : Fin 4 → ℕ → ℕ → Fq2 q r :=
  ![fun i x => if L.Internal i ∧ 2 ≤ i % 2 ^ L.span then
        cellWeight 0 (L.nodeAddr (i / 2 ^ L.span) (i % 2 ^ L.span)) x else 0,
    fun i x => if L.Internal i ∧ 2 ≤ i % 2 ^ L.span then
        cellWeight 1 (L.nodeAddr (i / 2 ^ L.span) (i % 2 ^ L.span)) x else 0,
    fun i x => if L.Internal i then
        (L.coord (i / 2 ^ L.span)
          (L.depth (i / 2 ^ L.span) - 1 - Nat.log 2 (i % 2 ^ L.span))).elim 0
            fun addr => cellWeight 0 addr x else 0,
    fun i x => if L.Internal i then
        (L.coord (i / 2 ^ L.span)
          (L.depth (i / 2 ^ L.span) - 1 - Nat.log 2 (i % 2 ^ L.span))).elim 0
            fun addr => cellWeight 1 addr x else 0]

/-- **The weights of the second tie member**: the two coordinates of the row's odd child and
of its even child. -/
noncomputable def tieWeightsB : Fin 4 → ℕ → ℕ → Fq2 q r :=
  ![fun i x => if L.Internal i then
        cellWeight 0 (L.nodeAddr (i / 2 ^ L.span) (2 * (i % 2 ^ L.span) + 1)) x else 0,
    fun i x => if L.Internal i then
        cellWeight 1 (L.nodeAddr (i / 2 ^ L.span) (2 * (i % 2 ^ L.span) + 1)) x else 0,
    fun i x => if L.Internal i then
        cellWeight 0 (L.nodeAddr (i / 2 ^ L.span) (2 * (i % 2 ^ L.span))) x else 0,
    fun i x => if L.Internal i then
        cellWeight 1 (L.nodeAddr (i / 2 ^ L.span) (2 * (i % 2 ^ L.span))) x else 0]

/-- **The known part of the first tie member**: 1 at each tree's root. -/
def tieRoot (i : ℕ) : Fq2 q r :=
  if L.Internal i ∧ i % 2 ^ L.span = 1 then 1 else 0

/-- **The tree that the cells hold**: 1 at the root, and node `j` of level `k` in the cells of
heap number `2^k + j`. -/
noncomputable def tieNode (W : ℕ → ZMod q) (u k j : ℕ) : Fq4 q r :=
  if k = 0 then 1 else cellK W (L.nodeAddr u (2 ^ k + j))

/-- **The point that the cells hold**: zero at a coordinate with no cells. -/
noncomputable def tiePoint (W : ℕ → ZMod q) (u s : ℕ) : Fq4 q r :=
  (L.coord u s).elim 0 (cellK W)

/-- **Two columns that read the two coordinates of an element's cells hold the element.** -/
theorem pair_cells (w : ℕ) (W : ℕ → ZMod q) (addr : Fin 4 → ℕ) (inside : ∀ b, addr b < 2 ^ w) :
    algebraMap (Fq2 q r) (Fq4 q r)
        (cubeSum w fun x => algebraMap (ZMod q) (Fq2 q r) (W x) * cellWeight 0 addr x) +
      algebraMap (Fq2 q r) (Fq4 q r)
        (cubeSum w fun x => algebraMap (ZMod q) (Fq2 q r) (W x) * cellWeight 1 addr x) *
          Fq4.gen = cellK W addr := by
  rw [cubeSum_cellWeight _ _ w W inside, cubeSum_cellWeight _ _ w W inside]
  exact tower_value _

omit [Fact q.Prime] [Fact (NonSquare q r)] [Fact (TowerNonSquare q r)] in
theorem tieWeightsA_parent (e : Fin 2) (i x : ℕ) :
    tieWeightsA (r := r) (q := q) L (Fin.castAdd 2 e) i x =
      if L.Internal i ∧ 2 ≤ i % 2 ^ L.span then
        cellWeight e (L.nodeAddr (i / 2 ^ L.span) (i % 2 ^ L.span)) x else 0 := by
  fin_cases e <;> rfl

omit [Fact q.Prime] [Fact (NonSquare q r)] [Fact (TowerNonSquare q r)] in
theorem tieWeightsA_point (e : Fin 2) (i x : ℕ) :
    tieWeightsA (r := r) (q := q) L (Fin.natAdd 2 e) i x =
      if L.Internal i then
        (L.coord (i / 2 ^ L.span)
          (L.depth (i / 2 ^ L.span) - 1 - Nat.log 2 (i % 2 ^ L.span))).elim 0
            fun addr => cellWeight e addr x else 0 := by
  fin_cases e <;> rfl

omit [Fact q.Prime] [Fact (NonSquare q r)] [Fact (TowerNonSquare q r)] in
theorem tieWeightsB_odd (e : Fin 2) (i x : ℕ) :
    tieWeightsB (r := r) (q := q) L (Fin.castAdd 2 e) i x =
      if L.Internal i then
        cellWeight e (L.nodeAddr (i / 2 ^ L.span) (2 * (i % 2 ^ L.span) + 1)) x else 0 := by
  fin_cases e <;> rfl

omit [Fact q.Prime] [Fact (NonSquare q r)] [Fact (TowerNonSquare q r)] in
theorem tieWeightsB_even (e : Fin 2) (i x : ℕ) :
    tieWeightsB (r := r) (q := q) L (Fin.natAdd 2 e) i x =
      if L.Internal i then
        cellWeight e (L.nodeAddr (i / 2 ^ L.span) (2 * (i % 2 ^ L.span))) x else 0 := by
  fin_cases e <;> rfl

/-- **A table that clears the two tie members holds tied trees.** For each tree, the nodes in
the cells are tied to the point in the cells (`EqTied`), so its leaves are `eq` of that
point. -/
theorem ties_tied {k : ℕ} (B : DirectBatch (Fq2 q r) k 4) (leaves d w : ℕ) (W : ℕ → ZMod q)
    (A : Fin k → Fin 4 → ℕ → ℕ → Fq2 q r) (Y : Fin (2 + leaves) → Fin 4 → ℕ → ℕ → Fq2 q r)
    (weightsA : Y (Fin.castAdd leaves 0) = tieWeightsA L)
    (weightsB : Y (Fin.castAdd leaves 1) = tieWeightsB L)
    (rows : L.count * 2 ^ L.span ≤ 2 ^ B.n) (deep : ∀ u < L.count, L.depth u ≤ L.span)
    (nodes : ∀ u < L.count, ∀ h < 2 ^ (L.span + 1), ∀ b, L.nodeAddr u h b < 2 ^ w)
    (coords : ∀ u < L.count, ∀ s addr, L.coord u s = some addr → ∀ b, addr b < 2 ^ w)
    (cleared : ∀ t : Fin 2,
      (∀ i < 2 ^ B.n, ((Extension.ties B Fq2.root leaves (tieRoot L)).extended d).residual
        (((Extension.ties B Fq2.root leaves (tieRoot L)).extended d).lane
          (Fin.natAdd B.members (Fin.castAdd leaves t)))
        (((Extension.ties B Fq2.root leaves (tieRoot L)).extended d).columns w
          (fun x => algebraMap (ZMod q) (Fq2 q r) (W x))
          ((Extension.ties B Fq2.root leaves (tieRoot L)).weights A Y)) i = 0) ∧
      ∀ i < 2 ^ B.n, ((Extension.ties B Fq2.root leaves (tieRoot L)).extended d).residual
        (((Extension.ties B Fq2.root leaves (tieRoot L)).extended d).ccs
          (Fin.natAdd B.members (Fin.castAdd leaves t)))
        (((Extension.ties B Fq2.root leaves (tieRoot L)).extended d).columns w
          (fun x => algebraMap (ZMod q) (Fq2 q r) (W x))
          ((Extension.ties B Fq2.root leaves (tieRoot L)).weights A Y)) i = 0)
    (u : ℕ) (tree : u < L.count) :
    EqTied (L.depth u) (tiePoint (r := r) L W u) (tieNode (r := r) L W u) := by
  refine ⟨ite_eq_left rfl, fun k level j node => ?_⟩
  have top : 2 ^ (k + 1) ≤ 2 ^ L.depth u := Nat.pow_le_pow_right two_pos level
  have wide : 2 ^ L.depth u ≤ 2 ^ L.span := Nat.pow_le_pow_right two_pos (deep u tree)
  have heap : 2 ^ k + j < 2 ^ (k + 1) := by rw [pow_succ]; omega
  have positive : 1 ≤ 2 ^ k + j := Nat.le_add_right_of_le (Nat.one_le_two_pow)
  have quotient : (u * 2 ^ L.span + (2 ^ k + j)) / 2 ^ L.span = u := by
    rw [Nat.mul_comm, Nat.mul_add_div (Nat.two_pow_pos _), Nat.div_eq_of_lt (by omega), add_zero]
  have remainder : (u * 2 ^ L.span + (2 ^ k + j)) % 2 ^ L.span = 2 ^ k + j := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)]
  have internal : L.Internal (u * 2 ^ L.span + (2 ^ k + j)) := by
    unfold TieTrees.Internal
    rw [quotient, remainder]
    exact ⟨tree, positive, by omega⟩
  have row : u * 2 ^ L.span + (2 ^ k + j) < 2 ^ B.n := by
    have next : (u + 1) * 2 ^ L.span ≤ L.count * 2 ^ L.span := Nat.mul_le_mul_right _ tree
    rw [Nat.add_mul, one_mul] at next
    omega
  have log : Nat.log 2 (2 ^ k + j) = k :=
    Nat.log_eq_of_pow_le_of_lt_pow (Nat.le_add_right _ _) heap
  have column := Extension.ties_column B Fq2.root leaves (tieRoot L) d w
    (fun x => algebraMap (ZMod q) (Fq2 q r) (W x)) A Y
  have parent : algebraMap (Fq2 q r) (Fq4 q r)
        (((Extension.ties B Fq2.root leaves (tieRoot L)).extended d).columns w
          (fun x => algebraMap (ZMod q) (Fq2 q r) (W x))
          ((Extension.ties B Fq2.root leaves (tieRoot L)).weights A Y)
          (Fin.natAdd B.members (Fin.castAdd leaves 0), some (Fin.castAdd 2 (0 : Fin 2)))
          (u * 2 ^ L.span + (2 ^ k + j))) +
      algebraMap (Fq2 q r) (Fq4 q r)
        (((Extension.ties B Fq2.root leaves (tieRoot L)).extended d).columns w
          (fun x => algebraMap (ZMod q) (Fq2 q r) (W x))
          ((Extension.ties B Fq2.root leaves (tieRoot L)).weights A Y)
          (Fin.natAdd B.members (Fin.castAdd leaves 0), some (Fin.castAdd 2 (1 : Fin 2)))
          (u * 2 ^ L.span + (2 ^ k + j))) * Fq4.gen =
        tieNode L W u k j := by
    rw [column 0, column 0, Extension.ties_known_root, Extension.ties_known_root, weightsA]
    simp only [tieWeightsA_parent, quotient, remainder]
    unfold tieRoot tieNode
    rw [remainder]
    by_cases first : k = 0
    · subst first
      have zero : j = 0 := by simpa using node
      subst zero
      have shallow : ¬(L.Internal (u * 2 ^ L.span + (2 ^ 0 + 0)) ∧ 2 ≤ 2 ^ 0 + 0) :=
        fun both => by have := both.2; norm_num at this
      have isRoot : L.Internal (u * 2 ^ L.span + (2 ^ 0 + 0)) ∧ 2 ^ 0 + 0 = 1 :=
        ⟨internal, by norm_num⟩
      simp only [ite_eq_right shallow, ite_eq_left isRoot, mul_zero, cubeSum_zero]
      change algebraMap (Fq2 q r) (Fq4 q r) ((if some (0 : Fin 4) = some 0 then 1 else 0) + 0) +
        algebraMap (Fq2 q r) (Fq4 q r) ((if some (1 : Fin 4) = some 0 then 1 else 0) + 0) *
          Fq4.gen = 1
      rw [ite_eq_left rfl, ite_eq_right (by simp)]
      simp
    · have deeper : L.Internal (u * 2 ^ L.span + (2 ^ k + j)) ∧ 2 ≤ 2 ^ k + j := by
        have := Nat.pow_le_pow_right two_pos (Nat.one_le_iff_ne_zero.mpr first)
        exact ⟨internal, by omega⟩
      have notRoot : ¬(L.Internal (u * 2 ^ L.span + (2 ^ k + j)) ∧ 2 ^ k + j = 1) :=
        fun both => by have := deeper.2; omega
      simp only [ite_eq_left deeper, ite_eq_right notRoot, ite_eq_right first, ite_self, zero_add]
      exact pair_cells w W _ (nodes u tree (2 ^ k + j) (by rw [pow_succ]; omega))
  have point : algebraMap (Fq2 q r) (Fq4 q r)
        (((Extension.ties B Fq2.root leaves (tieRoot L)).extended d).columns w
          (fun x => algebraMap (ZMod q) (Fq2 q r) (W x))
          ((Extension.ties B Fq2.root leaves (tieRoot L)).weights A Y)
          (Fin.natAdd B.members (Fin.castAdd leaves 0), some (Fin.natAdd 2 (0 : Fin 2)))
          (u * 2 ^ L.span + (2 ^ k + j))) +
      algebraMap (Fq2 q r) (Fq4 q r)
        (((Extension.ties B Fq2.root leaves (tieRoot L)).extended d).columns w
          (fun x => algebraMap (ZMod q) (Fq2 q r) (W x))
          ((Extension.ties B Fq2.root leaves (tieRoot L)).weights A Y)
          (Fin.natAdd B.members (Fin.castAdd leaves 0), some (Fin.natAdd 2 (1 : Fin 2)))
          (u * 2 ^ L.span + (2 ^ k + j))) * Fq4.gen =
        tiePoint L W u (L.depth u - 1 - k) := by
    rw [column 0, column 0, Extension.ties_known_root, Extension.ties_known_root, weightsA]
    simp only [tieWeightsA_point, quotient, remainder, log, ite_eq_left internal]
    have other : ∀ e : Fin 2, (some (Fin.natAdd 2 e) = some (0 : Fin 4)) = False := fun e => by
      fin_cases e <;> simp
    simp only [other, ite_false, zero_add]
    unfold tiePoint
    rcases held : L.coord u (L.depth u - 1 - k) with _ | addr
    · simp [cubeSum_zero]
    · simp only [Option.elim_some]
      exact pair_cells w W addr (coords u tree _ addr held)
  have odd : algebraMap (Fq2 q r) (Fq4 q r)
        (((Extension.ties B Fq2.root leaves (tieRoot L)).extended d).columns w
          (fun x => algebraMap (ZMod q) (Fq2 q r) (W x))
          ((Extension.ties B Fq2.root leaves (tieRoot L)).weights A Y)
          (Fin.natAdd B.members (Fin.castAdd leaves 1), some (Fin.castAdd 2 (0 : Fin 2)))
          (u * 2 ^ L.span + (2 ^ k + j))) +
      algebraMap (Fq2 q r) (Fq4 q r)
        (((Extension.ties B Fq2.root leaves (tieRoot L)).extended d).columns w
          (fun x => algebraMap (ZMod q) (Fq2 q r) (W x))
          ((Extension.ties B Fq2.root leaves (tieRoot L)).weights A Y)
          (Fin.natAdd B.members (Fin.castAdd leaves 1), some (Fin.castAdd 2 (1 : Fin 2)))
          (u * 2 ^ L.span + (2 ^ k + j))) * Fq4.gen =
        tieNode L W u (k + 1) (2 * j + 1) := by
    rw [column 1, column 1, Extension.ties_known_children, Extension.ties_known_children,
      weightsB]
    have number : 2 ^ (k + 1) + (2 * j + 1) = 2 * (2 ^ k + j) + 1 := by rw [pow_succ]; omega
    unfold tieNode
    simp only [tieWeightsB_odd, quotient, remainder, ite_eq_left internal, zero_add,
      ite_eq_right (Nat.succ_ne_zero k), number]
    exact pair_cells w W _ (nodes u tree (2 * (2 ^ k + j) + 1) (by rw [pow_succ]; omega))
  have even : algebraMap (Fq2 q r) (Fq4 q r)
        (((Extension.ties B Fq2.root leaves (tieRoot L)).extended d).columns w
          (fun x => algebraMap (ZMod q) (Fq2 q r) (W x))
          ((Extension.ties B Fq2.root leaves (tieRoot L)).weights A Y)
          (Fin.natAdd B.members (Fin.castAdd leaves 1), some (Fin.natAdd 2 (0 : Fin 2)))
          (u * 2 ^ L.span + (2 ^ k + j))) +
      algebraMap (Fq2 q r) (Fq4 q r)
        (((Extension.ties B Fq2.root leaves (tieRoot L)).extended d).columns w
          (fun x => algebraMap (ZMod q) (Fq2 q r) (W x))
          ((Extension.ties B Fq2.root leaves (tieRoot L)).weights A Y)
          (Fin.natAdd B.members (Fin.castAdd leaves 1), some (Fin.natAdd 2 (1 : Fin 2)))
          (u * 2 ^ L.span + (2 ^ k + j))) * Fq4.gen =
        tieNode L W u (k + 1) (2 * j) := by
    rw [column 1, column 1, Extension.ties_known_children, Extension.ties_known_children,
      weightsB]
    have number : 2 ^ (k + 1) + 2 * j = 2 * (2 ^ k + j) := by rw [pow_succ]; omega
    unfold tieNode
    simp only [tieWeightsB_even, quotient, remainder, ite_eq_left internal, zero_add,
      ite_eq_right (Nat.succ_ne_zero k), number]
    exact pair_cells w W _ (nodes u tree (2 * (2 ^ k + j)) (by rw [pow_succ]; omega))
  have square : (Fq4.gen * Fq4.gen : Fq4 q r) = algebraMap (Fq2 q r) (Fq4 q r) Fq2.root :=
    Fq4.gen_mul_gen
  have product := Extension.ties_product B Fq2.root leaves (tieRoot L) d w
    (fun x => algebraMap (ZMod q) (Fq2 q r) (W x)) A Y Fq4.gen square _
    ((cleared 0).1 _ row) ((cleared 0).2 _ row) _ fun _ => rfl
  have sum := Extension.ties_sum B Fq2.root leaves (tieRoot L) d w
    (fun x => algebraMap (ZMod q) (Fq2 q r) (W x)) A Y (Fq4.gen : Fq4 q r) _
    ((cleared 1).1 _ row) ((cleared 1).2 _ row) _ fun _ => rfl
  exact ⟨sub_eq_zero.mpr ((odd.symm.trans product).trans (by rw [← parent, ← point]; rfl)),
    by rw [← parent, ← odd, ← even]; exact sum⟩

end ProtogaLattice.Exec.IVC.DirectFresh
