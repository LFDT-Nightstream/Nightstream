import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.TieMembers

/-!
# The honest cells of committed trees

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 12.
`ties_tied` goes from two cleared tie members to tied trees. Here is the converse: the trees
of the partial products of `eq` (`eqTree`), written in the nodes' cells, clear the two tie
members at every row, and the members with no rows are cleared by every table.

* `tower_coord_mul`, `tower_coord_one`: the coordinates over `F_{q^2}` of a product and of 1.
* `quadTable`, `quadTable_outside`, `quadTable_cellK`: **a table with elements of `F_{q^4}`
  written on four cells each.**
* `treeCells`, `treeTable`, `treeTable_outside`, `treeTable_held`: **the table with the trees
  written**, for points whose cells are not the trees'.
* `ties_cleared`: **the tie members and the members with no rows vanish at every row** of a
  table whose nodes' cells hold the trees of the points in its cells.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset MvPolynomial ProtogaLattice.Exec ProtogaLattice.Compression.Lib

variable {q r : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [Fact (TowerNonSquare q r)]

omit [Fact q.Prime] [Fact (NonSquare q r)] [Fact (TowerNonSquare q r)] in
/-- An element of `F_{q^4}` with the coordinates `a` and `b` over `F_{q^2}`. -/
theorem tower_pair (a b : Fq2 q r) :
    algebraMap (Fq2 q r) (Fq4 q r) a + algebraMap (Fq2 q r) (Fq4 q r) b * Fq4.gen = ⟨a, b⟩ :=
  (Fq4.eq_lo_add_hi_gen (⟨a, b⟩ : Fq4 q r)).symm

omit [Fact q.Prime] [Fact (NonSquare q r)] [Fact (TowerNonSquare q r)] in
theorem tower_coord (x : Fq4 q r) (e : Fin 2) :
    (Fq4.towerBasis (q := q) (r := r)).coord e x = if e = 0 then x.lo else x.hi :=
  Fq4.towerBasis_repr x e

/-- **The coordinates of a product**: `(a + b g)(c + d g) = (a c + ρ b d) + (a d + b c) g`. -/
theorem tower_coord_mul (x y : Fq4 q r) :
    (Fq4.towerBasis (q := q) (r := r)).coord 0 (x * y) =
        (Fq4.towerBasis (q := q) (r := r)).coord 0 x *
            (Fq4.towerBasis (q := q) (r := r)).coord 0 y +
          Fq2.root * ((Fq4.towerBasis (q := q) (r := r)).coord 1 x *
            (Fq4.towerBasis (q := q) (r := r)).coord 1 y) ∧
      (Fq4.towerBasis (q := q) (r := r)).coord 1 (x * y) =
        (Fq4.towerBasis (q := q) (r := r)).coord 0 x *
            (Fq4.towerBasis (q := q) (r := r)).coord 1 y +
          (Fq4.towerBasis (q := q) (r := r)).coord 1 x *
            (Fq4.towerBasis (q := q) (r := r)).coord 0 y := by
  have square : (Fq4.gen * Fq4.gen : Fq4 q r) = algebraMap (Fq2 q r) (Fq4 q r) Fq2.root :=
    Fq4.gen_mul_gen
  have product : x * y = ⟨x.lo * y.lo + Fq2.root * (x.hi * y.hi), x.lo * y.hi + x.hi * y.lo⟩ := by
    rw [← tower_pair]
    conv_lhs => rw [← tower_value x, ← tower_value y]
    simp only [tower_coord, ite_true, one_ne_zero, ite_false, map_add, map_mul]
    linear_combination (algebraMap (Fq2 q r) (Fq4 q r) x.hi *
      algebraMap (Fq2 q r) (Fq4 q r) y.hi) * square
  simp only [tower_coord, ite_true, one_ne_zero, ite_false, product]
  exact ⟨trivial, trivial⟩

omit [Fact q.Prime] [Fact (NonSquare q r)] [Fact (TowerNonSquare q r)] in
theorem tower_coord_one (e : Fin 2) :
    (Fq4.towerBasis (q := q) (r := r)).coord e (1 : Fq4 q r) = if e = 0 then 1 else 0 := by
  rw [tower_coord]
  rfl

/-! ## Elements written on four cells -/

/-- **The table with `count` elements of `F_{q^4}` written from the cell `base`**, element `n`
on the four cells from `base + 4 n`, and `W` elsewhere. -/
def quadTable (base count : ℕ) (v : ℕ → Fq4 q r) (W : ℕ → ZMod q) (x : ℕ) : ZMod q :=
  if base ≤ x ∧ x < base + 4 * count then
    toZ ((v ((x - base) / 4)).coord ⟨(x - base) % 4, Nat.mod_lt _ (by norm_num)⟩)
  else W x

omit [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [Fact (TowerNonSquare q r)] in
theorem quadTable_outside (base count : ℕ) (v : ℕ → Fq4 q r) (W : ℕ → ZMod q) {x : ℕ}
    (outside : x < base ∨ base + 4 * count ≤ x) : quadTable base count v W x = W x :=
  ite_eq_right fun inside => by omega

omit [Fact q.Prime] [Fact (NonSquare q r)] [Fact (TowerNonSquare q r)] in
/-- **The four cells of a written element hold it.** -/
theorem quadTable_cellK (base count : ℕ) (v : ℕ → Fq4 q r) (W : ℕ → ZMod q) {n : ℕ}
    (small : n < count) :
    cellK (quadTable base count v W) (fun b : Fin 4 => base + (4 * n + b.val)) = v n :=
  cellK_coords _ _ _ fun b => by
    have coordinate := b.isLt
    have inside : base ≤ base + (4 * n + b.val) ∧ base + (4 * n + b.val) < base + 4 * count := by
      omega
    have element : (base + (4 * n + b.val) - base) / 4 = n := by omega
    have number : (⟨(base + (4 * n + b.val) - base) % 4, Nat.mod_lt _ (by norm_num)⟩ : Fin 4) =
        b := Fin.ext (by simp only; omega)
    unfold quadTable
    rw [ite_eq_left inside, element, number]

/-! ## The trees -/

variable (L : TieTrees)

/-- **The trees' nodes by their cells' number**: node `h` of tree `u` is number
`u · 2^(span + 1) + h`, and it is the node `h − 2^k` of level `k = ⌊log₂ h⌋` of the tree of
partial products of the point in the table's cells. -/
noncomputable def treeCells (W : ℕ → ZMod q) (n : ℕ) : Fq4 q r :=
  eqTree (L.depth (n / 2 ^ (L.span + 1))) (tiePoint L W (n / 2 ^ (L.span + 1)))
    (Nat.log 2 (n % 2 ^ (L.span + 1)))
    (n % 2 ^ (L.span + 1) - 2 ^ Nat.log 2 (n % 2 ^ (L.span + 1)))

/-- **The table with the trees written** in the nodes' cells. -/
noncomputable def treeTable (W : ℕ → ZMod q) : ℕ → ZMod q :=
  quadTable L.base (L.count * 2 ^ (L.span + 1)) (treeCells (r := r) L W) W

theorem treeTable_outside (W : ℕ → ZMod q) {x : ℕ}
    (outside : x < L.base ∨ L.base + 4 * (L.count * 2 ^ (L.span + 1)) ≤ x) :
    treeTable (r := r) L W x = W x :=
  quadTable_outside _ _ _ W outside

/-- **The nodes' cells of the table with the trees written hold the trees of the points in
that table's cells**, when no cell of a point's coordinate is a node's cell. -/
theorem treeTable_held (W : ℕ → ZMod q)
    (apart : ∀ u < L.count, ∀ s addr, L.coord u s = some addr → ∀ b,
      addr b < L.base ∨ L.base + 4 * (L.count * 2 ^ (L.span + 1)) ≤ addr b)
    (u : ℕ) (tree : u < L.count) (h : ℕ) (node : h < 2 ^ (L.span + 1)) :
    cellK (treeTable (r := r) L W) (L.nodeAddr u h) =
      eqTree (L.depth u) (tiePoint (r := r) L (treeTable (r := r) L W) u) (Nat.log 2 h)
        (h - 2 ^ Nat.log 2 h) := by
  have number : u * 2 ^ (L.span + 1) + h < L.count * 2 ^ (L.span + 1) := by
    have next : (u + 1) * 2 ^ (L.span + 1) ≤ L.count * 2 ^ (L.span + 1) :=
      Nat.mul_le_mul_right _ tree
    rw [Nat.add_mul, one_mul] at next
    omega
  have quotient : (u * 2 ^ (L.span + 1) + h) / 2 ^ (L.span + 1) = u := by
    rw [Nat.mul_comm, Nat.mul_add_div (Nat.two_pow_pos _), Nat.div_eq_of_lt node, add_zero]
  have remainder : (u * 2 ^ (L.span + 1) + h) % 2 ^ (L.span + 1) = h := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt node]
  have point : tiePoint (r := r) L (treeTable (r := r) L W) u = tiePoint (r := r) L W u := by
    funext s
    unfold tiePoint
    rcases held : L.coord u s with _ | addr
    · rfl
    · simp only [Option.elim_some]
      unfold cellK
      exact sum_congr rfl fun b _ => by
        rw [treeTable_outside L W (apart u tree s addr held b)]
  have written := quadTable_cellK L.base (L.count * 2 ^ (L.span + 1)) (treeCells (r := r) L W) W
    number
  rw [point]
  refine Eq.trans ?_ (written.trans ?_)
  · rfl
  · unfold treeCells
    rw [quotient, remainder]

/-! ## The tie members on the honest cells -/

/-- **The tie members and the members with no rows vanish at every row** of a table whose
nodes' cells hold the trees of partial products of the points in its cells. -/
theorem ties_cleared {k : ℕ} (B : DirectBatch (Fq2 q r) k 4) (leaves d w : ℕ) (W : ℕ → ZMod q)
    (A : Fin k → Fin 4 → ℕ → ℕ → Fq2 q r) (Y : Fin (2 + leaves) → Fin 4 → ℕ → ℕ → Fq2 q r)
    (weightsA : Y (Fin.castAdd leaves 0) = tieWeightsA L)
    (weightsB : Y (Fin.castAdd leaves 1) = tieWeightsB L)
    (deep : ∀ u < L.count, L.depth u ≤ L.span)
    (nodes : ∀ u < L.count, ∀ h < 2 ^ (L.span + 1), ∀ b, L.nodeAddr u h b < 2 ^ w)
    (coords : ∀ u < L.count, ∀ s addr, L.coord u s = some addr → ∀ b, addr b < 2 ^ w)
    (held : ∀ u < L.count, ∀ h < 2 ^ (L.span + 1), cellK W (L.nodeAddr u h) =
      eqTree (L.depth u) (tiePoint (r := r) L W u) (Nat.log 2 h) (h - 2 ^ Nat.log 2 h))
    (t : Fin (2 + leaves)) (i : ℕ) :
    ((Extension.ties B Fq2.root leaves (tieRoot L)).extended d).residual
        (((Extension.ties B Fq2.root leaves (tieRoot L)).extended d).lane
          (Fin.natAdd B.members t))
        (((Extension.ties B Fq2.root leaves (tieRoot L)).extended d).columns w
          (fun x => algebraMap (ZMod q) (Fq2 q r) (W x))
          ((Extension.ties B Fq2.root leaves (tieRoot L)).weights A Y)) i = 0 ∧
      ((Extension.ties B Fq2.root leaves (tieRoot L)).extended d).residual
        (((Extension.ties B Fq2.root leaves (tieRoot L)).extended d).ccs
          (Fin.natAdd B.members t))
        (((Extension.ties B Fq2.root leaves (tieRoot L)).extended d).columns w
          (fun x => algebraMap (ZMod q) (Fq2 q r) (W x))
          ((Extension.ties B Fq2.root leaves (tieRoot L)).weights A Y)) i = 0 := by
  set col : Fin (B.members + (2 + leaves)) × Option (Fin 4) → Fq2 q r := fun s =>
    ((Extension.ties B Fq2.root leaves (tieRoot L)).extended d).columns w
      (fun x => algebraMap (ZMod q) (Fq2 q r) (W x))
      ((Extension.ties B Fq2.root leaves (tieRoot L)).weights A Y) s i with hcol
  have column := Extension.ties_column B Fq2.root leaves (tieRoot L) d w
    (fun x => algebraMap (ZMod q) (Fq2 q r) (W x)) A Y
  obtain ⟨parent, point, odd, even, colParent, colPoint, colOdd, colEven, product, total⟩ :
      ∃ parent point odd even : Fq4 q r,
        (∀ e : Fin 2, col (Extension.tieA B leaves (Fin.castAdd 2 e)) =
          (Fq4.towerBasis (q := q) (r := r)).coord e parent) ∧
        (∀ e : Fin 2, col (Extension.tieA B leaves (Fin.natAdd 2 e)) =
          (Fq4.towerBasis (q := q) (r := r)).coord e point) ∧
        (∀ e : Fin 2, col (Extension.tieB B leaves (Fin.castAdd 2 e)) =
          (Fq4.towerBasis (q := q) (r := r)).coord e odd) ∧
        (∀ e : Fin 2, col (Extension.tieB B leaves (Fin.natAdd 2 e)) =
          (Fq4.towerBasis (q := q) (r := r)).coord e even) ∧
        odd - parent * point = 0 ∧ even + odd - parent = 0 := by
    have other : ∀ e : Fin 2, (some (Fin.natAdd 2 e) = some (0 : Fin 4)) = False := fun e => by
      fin_cases e <;> simp
    by_cases internal : L.Internal i
    · obtain ⟨tree, positive, node⟩ := internal
      have internal : L.Internal i := ⟨tree, positive, node⟩
      set u := i / 2 ^ L.span with hu
      set h := i % 2 ^ L.span with hh
      have wide : 2 ^ L.depth u ≤ 2 ^ L.span := Nat.pow_le_pow_right two_pos (deep u tree)
      have double : 2 ^ (L.span + 1) = 2 * 2 ^ L.span := by rw [pow_succ]; omega
      have nonzero : h ≠ 0 := by omega
      have low : 2 ^ Nat.log 2 h ≤ h := Nat.pow_log_le_self 2 nonzero
      have high : h < 2 ^ (Nat.log 2 h + 1) := Nat.lt_pow_succ_log_self (by norm_num) h
      have high' : h < 2 * 2 ^ Nat.log 2 h := by rw [pow_succ] at high; omega
      have level : Nat.log 2 h < L.depth u :=
        (Nat.pow_lt_pow_iff_right (by norm_num : 1 < 2)).mp (Nat.lt_of_le_of_lt low node)
      have logOdd : Nat.log 2 (2 * h + 1) = Nat.log 2 h + 1 :=
        Nat.log_eq_of_pow_le_of_lt_pow (by rw [pow_succ]; omega)
          (by rw [pow_succ, pow_succ]; omega)
      have logEven : Nat.log 2 (2 * h) = Nat.log 2 h + 1 :=
        Nat.log_eq_of_pow_le_of_lt_pow (by rw [pow_succ]; omega)
          (by rw [pow_succ, pow_succ]; omega)
      have tied := (eqTree_tied (L.depth u) (tiePoint (r := r) L W u)).2 (Nat.log 2 h) level
        (h - 2 ^ Nat.log 2 h) (by omega)
      have numberOdd : 2 * h + 1 - 2 ^ (Nat.log 2 h + 1) = 2 * (h - 2 ^ Nat.log 2 h) + 1 := by
        rw [pow_succ]; omega
      have numberEven : 2 * h - 2 ^ (Nat.log 2 h + 1) = 2 * (h - 2 ^ Nat.log 2 h) := by
        rw [pow_succ]; omega
      refine ⟨eqTree (L.depth u) (tiePoint (r := r) L W u) (Nat.log 2 h) (h - 2 ^ Nat.log 2 h),
        tiePoint (r := r) L W u (L.depth u - 1 - Nat.log 2 h),
        eqTree (L.depth u) (tiePoint (r := r) L W u) (Nat.log 2 h + 1)
          (2 * (h - 2 ^ Nat.log 2 h) + 1),
        eqTree (L.depth u) (tiePoint (r := r) L W u) (Nat.log 2 h + 1)
          (2 * (h - 2 ^ Nat.log 2 h)), fun e => ?_, fun e => ?_, fun e => ?_, fun e => ?_,
        tied.1, tied.2⟩
      · refine (column 0 (Fin.castAdd 2 e) i).trans ?_
        rw [Extension.ties_known_root, weightsA]
        simp only [tieWeightsA_parent]
        unfold tieRoot
        by_cases first : h = 1
        · have shallow : ¬(L.Internal i ∧ 2 ≤ i % 2 ^ L.span) := fun both => by omega
          have isRoot : L.Internal i ∧ i % 2 ^ L.span = 1 := ⟨internal, first⟩
          simp only [ite_eq_right shallow, ite_eq_left isRoot, mul_zero, cubeSum_zero, add_zero]
          rw [first]
          have top : eqTree (L.depth u) (tiePoint (r := r) L W u) (Nat.log 2 1)
              (1 - 2 ^ Nat.log 2 1) = 1 := by
            rw [Nat.log_one_right]
            rfl
          rw [top, tower_coord_one]
          fin_cases e <;> simp
        · have deeper : L.Internal i ∧ 2 ≤ i % 2 ^ L.span := ⟨internal, by omega⟩
          have notRoot : ¬(L.Internal i ∧ i % 2 ^ L.span = 1) := fun both => first both.2
          simp only [ite_eq_left deeper, ite_eq_right notRoot, ite_self, zero_add]
          rw [cubeSum_cellWeight _ _ w W (nodes u tree h (by omega)),
            held u tree h (by omega)]
      · refine (column 0 (Fin.natAdd 2 e) i).trans ?_
        rw [Extension.ties_known_root, weightsA]
        simp only [tieWeightsA_point, ite_eq_left internal, other, ite_false, zero_add]
        unfold tiePoint
        rcases cells : L.coord u (L.depth u - 1 - Nat.log 2 h) with _ | addr
        · simp only [Option.elim_none, mul_zero, cubeSum_zero, map_zero]
        · simp only [Option.elim_some]
          exact cubeSum_cellWeight _ _ w W (coords u tree _ addr cells)
      · refine (column 1 (Fin.castAdd 2 e) i).trans ?_
        rw [Extension.ties_known_children, weightsB]
        simp only [tieWeightsB_odd, ite_eq_left internal, zero_add]
        rw [cubeSum_cellWeight _ _ w W (nodes u tree (2 * h + 1) (by omega)),
          held u tree (2 * h + 1) (by omega), logOdd, numberOdd]
      · refine (column 1 (Fin.natAdd 2 e) i).trans ?_
        rw [Extension.ties_known_children, weightsB]
        simp only [tieWeightsB_even, ite_eq_left internal, zero_add]
        rw [cubeSum_cellWeight _ _ w W (nodes u tree (2 * h) (by omega)),
          held u tree (2 * h) (by omega), logEven, numberEven]
    · have shallow : ¬(L.Internal i ∧ 2 ≤ i % 2 ^ L.span) := fun both => internal both.1
      have notRoot : ¬(L.Internal i ∧ i % 2 ^ L.span = 1) := fun both => internal both.1
      refine ⟨0, 0, 0, 0, fun e => ?_, fun e => ?_, fun e => ?_, fun e => ?_, by ring, by ring⟩
      · refine (column 0 (Fin.castAdd 2 e) i).trans ?_
        rw [Extension.ties_known_root, weightsA]
        simp only [tieWeightsA_parent]
        unfold tieRoot
        simp only [ite_eq_right shallow, ite_eq_right notRoot, ite_self, mul_zero, cubeSum_zero, add_zero,
          map_zero]
      · refine (column 0 (Fin.natAdd 2 e) i).trans ?_
        rw [Extension.ties_known_root, weightsA]
        simp only [tieWeightsA_point, ite_eq_right internal, other, ite_false, mul_zero, cubeSum_zero,
          add_zero, map_zero]
      · refine (column 1 (Fin.castAdd 2 e) i).trans ?_
        rw [Extension.ties_known_children, weightsB]
        simp only [tieWeightsB_odd, ite_eq_right internal, mul_zero, cubeSum_zero, add_zero, map_zero]
      · refine (column 1 (Fin.natAdd 2 e) i).trans ?_
        rw [Extension.ties_known_children, weightsB]
        simp only [tieWeightsB_even, ite_eq_right internal, mul_zero, cubeSum_zero, add_zero, map_zero]
  have mul := tower_coord_mul parent point
  have oddIs : odd = parent * point := sub_eq_zero.mp product
  have evenIs : parent = even + odd := (sub_eq_zero.mp total).symm
  induction t using Fin.addCases with
  | left t =>
    fin_cases t
    · constructor
      · refine (congrArg (eval col) (((Extension.ties B Fq2.root leaves (tieRoot L)).lane_new d (Fin.castAdd leaves 0)).trans
          (Extension.ties_lane_product B Fq2.root leaves (tieRoot L)))).trans ?_
        rw [eval_towerTieLo]
        have a0 := colParent 0
        have a1 := colParent 1
        have p0 := colPoint 0
        have p1 := colPoint 1
        have c0 := colOdd 0
        change col (Extension.tieA B leaves 0) = _ at a0
        change col (Extension.tieA B leaves 1) = _ at a1
        change col (Extension.tieA B leaves 2) = _ at p0
        change col (Extension.tieA B leaves 3) = _ at p1
        change col (Extension.tieB B leaves 0) = _ at c0
        rw [a0, a1, p0, p1, c0, oddIs, mul.1]
        ring
      · refine (congrArg (eval col) (((Extension.ties B Fq2.root leaves (tieRoot L)).ccs_new d (Fin.castAdd leaves 0)).trans
          (Extension.ties_rows_product B Fq2.root leaves (tieRoot L)))).trans ?_
        rw [eval_towerTieHi]
        have a0 := colParent 0
        have a1 := colParent 1
        have p0 := colPoint 0
        have p1 := colPoint 1
        have c1 := colOdd 1
        change col (Extension.tieA B leaves 0) = _ at a0
        change col (Extension.tieA B leaves 1) = _ at a1
        change col (Extension.tieA B leaves 2) = _ at p0
        change col (Extension.tieA B leaves 3) = _ at p1
        change col (Extension.tieB B leaves 1) = _ at c1
        rw [a0, a1, p0, p1, c1, oddIs, mul.2]
        ring
    · constructor
      · refine (congrArg (eval col) (((Extension.ties B Fq2.root leaves (tieRoot L)).lane_new d (Fin.castAdd leaves 1)).trans
          (Extension.ties_lane_sum B Fq2.root leaves (tieRoot L)))).trans ?_
        rw [eval_tieSum]
        have a0 := colParent 0
        have e0 := colEven 0
        have c0 := colOdd 0
        change col (Extension.tieA B leaves 0) = _ at a0
        change col (Extension.tieB B leaves 2) = _ at e0
        change col (Extension.tieB B leaves 0) = _ at c0
        rw [a0, e0, c0, evenIs, map_add]
        ring
      · refine (congrArg (eval col) (((Extension.ties B Fq2.root leaves (tieRoot L)).ccs_new d (Fin.castAdd leaves 1)).trans
          (Extension.ties_rows_sum B Fq2.root leaves (tieRoot L)))).trans ?_
        rw [eval_tieSum]
        have a1 := colParent 1
        have e1 := colEven 1
        have c1 := colOdd 1
        change col (Extension.tieA B leaves 1) = _ at a1
        change col (Extension.tieB B leaves 3) = _ at e1
        change col (Extension.tieB B leaves 1) = _ at c1
        rw [a1, e1, c1, evenIs, map_add]
        ring
  | right t =>
    constructor
    · refine (congrArg (eval col) ((Extension.ties B Fq2.root leaves (tieRoot L)).lane_new d (Fin.natAdd 2 t))).trans ?_
      change eval col (Fin.append _ (fun _ => 0) (Fin.natAdd 2 t)) = 0
      rw [Fin.append_right]
      exact map_zero _
    · refine (congrArg (eval col) ((Extension.ties B Fq2.root leaves (tieRoot L)).ccs_new d (Fin.natAdd 2 t))).trans ?_
      change eval col (Fin.append _ (fun _ => 0) (Fin.natAdd 2 t)) = 0
      rw [Fin.append_right]
      exact map_zero _

end ProtogaLattice.Exec.IVC.DirectFresh
