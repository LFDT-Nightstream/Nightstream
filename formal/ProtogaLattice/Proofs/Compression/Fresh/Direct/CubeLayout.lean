import ProtogaLattice.Proofs.Compression.Fresh.Direct.CubeCells

/-!
# A sparse layout of cube cells

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 10. A batch
of the direct close has many more rows than its table has cells, so a cube lane cannot have a
cell a row. A row needs a cell only where its seventh power is not zero. Here a lane of slots
of `2^n` rows gets one cell for each marked row of each slot, the cells of a slot in the order
of its marked rows, and a table of base-field cells gets the cubes written in those cells.

* `slotCell`: **the cell of a row** in a lane of `count` slots whose marked rows are `p`.
* `slotCell_range`, `slotCell_apart`: the cells are `count * Nat.count p (2^n)` cells from
  `base`, and no two rows share one.
* `cubeAt`: the weights of cube lanes that read those cells.
* `withCubes`, `withCubes_outside`, `withCubes_cell`: **the table with the cubes written.**
* `cubeSum_withCubes_cell`, `cubeSum_withCubes_none`: the table against the weights of a row
  is the cube at a row with a cell, and zero at a row with none.
* `cubeCells_cubeAt`: these weights are `cellWeights` of `Extension.ofCubes_table`.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset ProtogaLattice.Compression.Lib

/-- **The cell of row `i`** in a lane of `count` slots of `2^n` rows whose marked rows are
`p`: slot `i / 2^n` has `Nat.count p (2^n)` cells, and a marked row has the cell of its rank
among the slot's marked rows. A row that is not marked, or of a slot from `count` on, has
none. -/
def slotCell (p : ℕ → Prop) [DecidablePred p] (n count base i : ℕ) : Option ℕ :=
  if i / 2 ^ n < count ∧ p (i % 2 ^ n) then
    some (base + (i / 2 ^ n * Nat.count p (2 ^ n) + Nat.count p (i % 2 ^ n)))
  else none

section SlotCell

variable {p : ℕ → Prop} [DecidablePred p] {n count base i c : ℕ}

theorem slotCell_marked (held : slotCell p n count base i = some c) :
    i / 2 ^ n < count ∧ p (i % 2 ^ n) := by
  unfold slotCell at held
  by_contra absent
  rw [ite_eq_right absent] at held
  cases held

theorem slotCell_eq (held : slotCell p n count base i = some c) :
    c = base + (i / 2 ^ n * Nat.count p (2 ^ n) + Nat.count p (i % 2 ^ n)) := by
  have marked := slotCell_marked held
  unfold slotCell at held
  rw [ite_eq_left marked] at held
  exact (Option.some.inj held).symm

theorem slotCell_none (absent : ¬(i / 2 ^ n < count ∧ p (i % 2 ^ n))) :
    slotCell p n count base i = none :=
  ite_eq_right absent

theorem rank_lt (marked : p (i % 2 ^ n)) : Nat.count p (i % 2 ^ n) < Nat.count p (2 ^ n) :=
  Nat.count_strict_mono marked (Nat.mod_lt _ (by positivity))

/-- **The cells of a lane are `count * Nat.count p (2^n)` cells from `base`.** -/
theorem slotCell_range (held : slotCell p n count base i = some c) :
    base ≤ c ∧ c < base + count * Nat.count p (2 ^ n) := by
  obtain ⟨slot, marked⟩ := slotCell_marked held
  have rank := rank_lt (n := n) marked
  rw [slotCell_eq held]
  refine ⟨Nat.le_add_right _ _, Nat.add_lt_add_left ?_ _⟩
  calc i / 2 ^ n * Nat.count p (2 ^ n) + Nat.count p (i % 2 ^ n)
      < i / 2 ^ n * Nat.count p (2 ^ n) + Nat.count p (2 ^ n) := Nat.add_lt_add_left rank _
    _ = (i / 2 ^ n + 1) * Nat.count p (2 ^ n) := (Nat.succ_mul _ _).symm
    _ ≤ count * Nat.count p (2 ^ n) := Nat.mul_le_mul_right _ slot

/-- **No two rows of a lane share a cell.** -/
theorem slotCell_apart {i' : ℕ} (held : slotCell p n count base i = some c)
    (held' : slotCell p n count base i' = some c) : i = i' := by
  obtain ⟨-, marked⟩ := slotCell_marked held
  obtain ⟨-, marked'⟩ := slotCell_marked held'
  have rank := rank_lt (n := n) marked
  have rank' := rank_lt (n := n) marked'
  have same : i / 2 ^ n * Nat.count p (2 ^ n) + Nat.count p (i % 2 ^ n) =
      i' / 2 ^ n * Nat.count p (2 ^ n) + Nat.count p (i' % 2 ^ n) :=
    Nat.add_left_cancel ((slotCell_eq held).symm.trans (slotCell_eq held'))
  have slots : i / 2 ^ n = i' / 2 ^ n := by
    have left := Nat.add_mul_div_right (Nat.count p (i % 2 ^ n)) (i / 2 ^ n)
      (Nat.zero_lt_of_lt rank)
    have right := Nat.add_mul_div_right (Nat.count p (i' % 2 ^ n)) (i' / 2 ^ n)
      (Nat.zero_lt_of_lt rank)
    rw [Nat.div_eq_of_lt rank, zero_add, Nat.add_comm] at left
    rw [Nat.div_eq_of_lt rank', zero_add, Nat.add_comm] at right
    rw [← left, ← right, same]
  have ranks : Nat.count p (i % 2 ^ n) = Nat.count p (i' % 2 ^ n) := by
    rw [slots] at same
    exact Nat.add_left_cancel same
  have rows : i % 2 ^ n = i' % 2 ^ n := Nat.count_injective marked marked' ranks
  rw [← Nat.div_add_mod i (2 ^ n), ← Nat.div_add_mod i' (2 ^ n), slots, rows]

end SlotCell

/-- **The weights of cube lanes that read one cell a row**: cube `t` at row `i` reads the cell
`cell t i`, and nothing where there is none. -/
def cubeAt {E : Type} [Zero E] [One E] {extra : ℕ} (cell : Fin extra → ℕ → Option ℕ) :
    Fin extra → ℕ → ℕ → E :=
  fun t i z => if cell t i = some z then 1 else 0

/-- **The table with the cubes written**: the cell of cube `t` at row `i` holds the cube of
`val t i`, and every other cell is the table's. -/
noncomputable def withCubes {F : Type} [Monoid F] {extra : ℕ}
    (cell : Fin extra → ℕ → Option ℕ) (val : Fin extra → ℕ → F) (W : ℕ → F) : ℕ → F := by
  classical
  exact fun z => if h : ∃ p : Fin extra × ℕ, cell p.1 p.2 = some z then
    val h.choose.1 h.choose.2 ^ 3 else W z

section Table

variable {F : Type} [Monoid F] {extra : ℕ} {cell : Fin extra → ℕ → Option ℕ}

theorem withCubes_outside (val : Fin extra → ℕ → F) (W : ℕ → F) {z : ℕ}
    (outside : ∀ t i, cell t i ≠ some z) : withCubes cell val W z = W z := by
  classical
  exact dite_eq_right fun h => outside h.choose.1 h.choose.2 h.choose_spec

theorem withCubes_cell (val : Fin extra → ℕ → F) (W : ℕ → F)
    (apart : ∀ t i t' i' c, cell t i = some c → cell t' i' = some c → t = t' ∧ i = i')
    {t : Fin extra} {i c : ℕ} (held : cell t i = some c) :
    withCubes cell val W c = val t i ^ 3 := by
  classical
  have chosen : ∃ p : Fin extra × ℕ, cell p.1 p.2 = some c := ⟨(t, i), held⟩
  obtain ⟨first, second⟩ := apart _ _ t i c chosen.choose_spec held
  change (if h : ∃ p : Fin extra × ℕ, cell p.1 p.2 = some c then
    val h.choose.1 h.choose.2 ^ 3 else W c) = _
  rw [dite_eq_left chosen, first, second]

end Table

section Sums

variable {F E : Type} [Field F] [Field E] [Algebra F E] {extra : ℕ}
  {cell : Fin extra → ℕ → Option ℕ}

/-- **At a row with a cell, the table against the row's weights is the cube.** -/
theorem cubeSum_withCubes_cell (w : ℕ) (val : Fin extra → ℕ → F) (W : ℕ → F)
    (apart : ∀ t i t' i' c, cell t i = some c → cell t' i' = some c → t = t' ∧ i = i')
    {t : Fin extra} {i c : ℕ} (held : cell t i = some c) (inside : c < 2 ^ w) :
    (cubeSum w fun z => algebraMap F E (withCubes cell val W z) * cubeAt cell t i z) =
      algebraMap F E (val t i) ^ 3 := by
  simp only [cubeAt, held]
  rw [cubeSum_cell w (fun z => algebraMap F E (withCubes cell val W z)) inside,
    withCubes_cell val W apart held, map_pow]

/-- **At a row with no cell, the table against the row's weights is zero.** -/
theorem cubeSum_withCubes_none (w : ℕ) (T : ℕ → E) {t : Fin extra} {i : ℕ}
    (absent : cell t i = none) : (cubeSum w fun z => T z * cubeAt cell t i z) = 0 := by
  simp only [cubeAt, absent]
  exact cubeSum_no_cell w T

end Sums

/-- **The weights `cubeAt` in the first value of each cube lane are `cellWeights`**, the
weights of `Extension.ofCubes_table`. -/
theorem cellWeights_cubeAt {E : Type} [Field E] {extra eqs : ℕ}
    (cell : Fin extra → ℕ → Option ℕ) (y : Fin eqs) :
    cellWeights (E := E) cell y = fun t e i z => if e = y then cubeAt cell t i z else 0 := by
  funext t e i z
  unfold cellWeights cubeAt
  by_cases first : e = y
  · simp [first]
  · simp [first]

end ProtogaLattice.Exec.IVC.DirectFresh
