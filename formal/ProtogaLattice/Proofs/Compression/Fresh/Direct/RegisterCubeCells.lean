import ProtogaLattice.Proofs.Compression.Fresh.Direct.CubedRegister
import ProtogaLattice.Proofs.Compression.Fresh.Direct.CubeLayout

/-!
# The cube cells of the register's batch

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 10. The
register's batch has three members with a seventh power: the two kinds' shared step lanes and
the lane of rows. Here each gets cube cells by the sparse layout `slotCell`: a slot of a kind
has one cell for each row of the kind's CCS whose fourth matrix has a cell, and the lane of
rows has one cell a row up to a bound on its rows.

* `SharedLane.RowUsed`, `SharedLane.sevenths`: **the rows of a CCS with a seventh power**, and
  their number.
* `SharedLane.column_idle`: a shared lane's column is zero at a row that is not used, and on a
  slot the lane does not have.
* `SharedLane.weights_unread`: a shared lane's weights are zero on a cell that no slot reads.
* `Lin.coeff_of_dependsBelow`, `RowLane.weights_past`: a lane of rows whose forms depend on the
  columns below `n` has zero weights on the cells from `n` on.
* `RowLane.column_past`: a lane's columns are zero past its last row.
* `Register.cubeCell`, `Register.cubeCount`: **the layout** and the number of its cells.
* `Register.cubeCell_range`, `Register.cubeCell_apart`: the cells are `cubeCount` cells from
  `base`, and no two rows or cubes share one.
* `Register.column_idle`: **value `3` of a member is zero at a row with no cell.**
* `Register.weights_free`: the batch's weights are zero on a cell that no slot reads and that
  is past the columns of the lane of rows.
* `Register.baseColumn`, `Register.baseColumn_map`: **the columns over a table of base-field
  cells are base-field values.**
* `DirectBatch.columns_congr`: tables that differ on unread cells alone have the same columns.
* `Register.cubes_table`: **`Extension.ofCubes_table` for the register's batch and this
  layout**, with its four hypotheses on the cells discharged.
* `Register.cubeTable`, `Register.cubeTable_outside`, `Register.cubeTable_columns`,
  `Register.cubeTable_cleared`, `Register.cubeTable_cubes`: **the table with the cubes
  written, in base-field cells**: it has the columns of the table it is written on, it clears
  what that table clears, and it holds the cubes against `cubeAt`.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset MvPolynomial ProtogaLattice.Math ProtogaLattice.Exec ProtogaLattice.Exec.Circuit
  ProtogaLattice.Compression.Lib ProtogaLattice.Protocols.TwoSlot

/-- **Tables that differ on unread cells alone have the same columns.** -/
theorem DirectBatch.columns_congr {E : Type} [Field E] {k eqs : ℕ}
    (B : DirectBatch E k eqs) (w : ℕ) (W W' : ℕ → E) (A : Fin k → Fin eqs → ℕ → ℕ → E)
    (unread : ∀ x, W x ≠ W' x → ∀ j e i, A j e i x = 0) :
    B.columns w W A = B.columns w W' A := by
  classical
  funext p i
  obtain ⟨j, o⟩ := p
  cases o with
  | none => rfl
  | some e =>
    refine congrArg (B.known (j, some e) i + ·) (congrArg (cubeSum w) (funext fun x => ?_))
    by_cases same : W x = W' x
    · rw [same]
    · rw [unread x same, mul_zero, mul_zero]

namespace SharedLane

variable {q : ℕ} [NeZero q] {E : Type} [Field E] [Algebra (ZMod q) E] {n M s : ℕ}

/-- **Row `r` of matrix `l` has a cell.** For the matrix of the seventh power these are the
rows with a seventh power. -/
def RowUsed (C : FqCCS q (2 ^ n) M s) (l : Fin s) (r : ℕ) : Prop :=
  ∃ a ∈ C.mats l, a.row.val = r

instance (C : FqCCS q (2 ^ n) M s) (l : Fin s) : DecidablePred (RowUsed C l) := fun r =>
  inferInstanceAs (Decidable (∃ a ∈ C.mats l, a.row.val = r))

/-- **The number of rows of a CCS with a seventh power**: the rows of its fourth matrix that
have a cell. -/
def sevenths (C : FqCCS q (2 ^ n) M 4) : ℕ :=
  Nat.count (RowUsed C 3) (2 ^ n)

omit [NeZero q] in
theorem entry_unused (C : FqCCS q (2 ^ n) M s) (l : Fin s) {r : ℕ} (unused : ¬RowUsed C l r)
    (c : Fin M) : entry (E := E) C l r c = 0 := by
  unfold entry
  rw [List.filter_eq_nil_iff.mpr fun a member held =>
    unused ⟨a, member, (of_decide_eq_true held).1⟩]
  rfl

omit [NeZero q] in
/-- **A shared lane's column is zero at a row that is not used, and on a slot that the lane
does not have.** -/
theorem column_idle (C : FqCCS q (2 ^ n) M s) (count : ℕ) (read : ℕ → Fin M → Option ℕ)
    (l : Fin s) {i : ℕ} (idle : ¬(i / 2 ^ n < count ∧ RowUsed C l (i % 2 ^ n))) (w : ℕ)
    (T : ℕ → E) :
    known C count read l i + cubeSum w (fun x => T x * weights C count read l i x) = 0 := by
  have entries : i / 2 ^ n < count → ∀ c, entry (E := E) C l (i % 2 ^ n) c = 0 :=
    fun slot c => entry_unused C l (fun used => idle ⟨slot, used⟩) c
  have none : known (E := E) C count read l i = 0 := by
    unfold known
    by_cases slot : i / 2 ^ n < count
    · rw [ite_eq_left slot]
      exact sum_eq_zero fun c _ => by rw [entries slot c, ite_self]
    · exact ite_eq_right slot
  have nothing : ∀ x, weights (E := E) C count read l i x = 0 := fun x => by
    unfold weights
    by_cases slot : i / 2 ^ n < count
    · rw [ite_eq_left slot]
      exact sum_eq_zero fun c _ => by rw [entries slot c, ite_self]
    · exact ite_eq_right slot
  simp only [none, nothing, mul_zero, cubeSum_zero, add_zero]

omit [NeZero q] in
/-- **A shared lane's weights are zero on a cell that no slot reads.** -/
theorem weights_unread (C : FqCCS q (2 ^ n) M s) (count : ℕ) (read : ℕ → Fin M → Option ℕ)
    (l : Fin s) (i : ℕ) {x : ℕ} (unread : ∀ t < count, ∀ c, read t c ≠ some x) :
    weights (E := E) C count read l i x = 0 := by
  unfold weights
  by_cases slot : i / 2 ^ n < count
  · rw [ite_eq_left slot]
    exact sum_eq_zero fun c _ => ite_eq_right (unread _ slot c)
  · exact ite_eq_right slot

variable [Fact q.Prime]

omit [NeZero q] in
theorem entry_base (C : FqCCS q (2 ^ n) M s) (l : Fin s) (r : ℕ) (c : Fin M) :
    algebraMap (ZMod q) E (entry (E := ZMod q) C l r c) = entry (E := E) C l r c := by
  unfold entry
  rw [map_list_sum, List.map_map]
  rfl

omit [NeZero q] in
theorem known_base (C : FqCCS q (2 ^ n) M s) (count : ℕ) (read : ℕ → Fin M → Option ℕ)
    (l : Fin s) (i : ℕ) :
    algebraMap (ZMod q) E (known (E := ZMod q) C count read l i) =
      known (E := E) C count read l i := by
  unfold known
  split_ifs
  · rw [map_sum]
    exact sum_congr rfl fun c _ => by
      split_ifs
      · exact entry_base C l _ c
      · exact map_zero _
  · exact map_zero _

omit [NeZero q] in
theorem weights_base (C : FqCCS q (2 ^ n) M s) (count : ℕ) (read : ℕ → Fin M → Option ℕ)
    (l : Fin s) (i x : ℕ) :
    algebraMap (ZMod q) E (weights (E := ZMod q) C count read l i x) =
      weights (E := E) C count read l i x := by
  unfold weights
  split_ifs
  · rw [map_sum]
    exact sum_congr rfl fun c _ => by
      split_ifs
      · exact entry_base C l _ c
      · exact map_zero _
  · exact map_zero _

end SharedLane

end ProtogaLattice.Exec.IVC.DirectFresh

namespace ProtogaLattice.Exec.Circuit

open Fin.CommRing ProtogaLattice.Math ProtogaLattice.Exec ProtogaLattice.Compression.Lib

variable {q : ℕ} [NeZero q]

/-- **A form that depends on the columns below `n` has coefficients that sum to zero on each
column from `n` on.** -/
theorem Lin.coeff_of_dependsBelow {f : Lin q} {n x : ℕ} (depends : f.DependsBelow n)
    (past : n ≤ x) : (f.terms.map fun t => if t.1 = x then t.2 else 0).sum = 0 := by
  have same := depends (fun c => if c = x then 1 else 0) (fun _ => 0) fun i low =>
    ite_eq_right (Nat.ne_of_lt (Nat.lt_of_lt_of_le low past))
  unfold Lin.eval at same
  have left : (f.terms.map fun t : ℕ × Fin q => t.2 * if t.1 = x then (1 : Fin q) else 0) =
      f.terms.map fun t => if t.1 = x then t.2 else 0 :=
    List.map_congr_left fun t _ => by
      split_ifs
      · exact mul_one _
      · exact mul_zero _
  have right : (f.terms.map fun t : ℕ × Fin q => t.2 * (0 : Fin q)).sum = 0 := by
    simp only [mul_zero, List.map_const', List.sum_replicate, smul_zero]
  rw [left, right, add_zero] at same
  exact add_left_cancel (a := f.const) (same.trans (add_zero _).symm)

namespace RowLane

variable (L : RowLane q) {E : Type} [Field E] [Algebra (ZMod q) E]

attribute [local semireducible] Row.DependsBelow in
/-- A form of a lane whose rows depend on the columns below `n` depends on them. -/
theorem form_dependsBelow {n : ℕ} (depends : ∀ r ∈ L.rows, r.DependsBelow n) (e : Fin 4)
    (i : ℕ) : (L.form e i).DependsBelow n := by
  by_cases row : i < L.rows.length
  · rw [L.form_of_lt e row]
    obtain ⟨a, b, c, s⟩ := depends _ (List.getElem_mem row)
    fin_cases e
    · exact a
    · exact b
    · exact c
    · exact s
  · rw [L.form_of_le e (Nat.le_of_not_lt row)]
    exact Lin.dependsBelow_zero n

/-- **A lane whose rows depend on the columns below `n`, column `c` at the cell `c`, has zero
weights on the cells from `n` on.** -/
theorem weights_past {n : ℕ} (addr : ∀ c, L.addr c = c)
    (depends : ∀ r ∈ L.rows, r.DependsBelow n) (e : Fin 4) (i : ℕ) {x : ℕ} (past : n ≤ x) :
    L.weights (E := E) e i x = 0 := by
  have zero := Lin.coeff_of_dependsBelow (L.form_dependsBelow depends e i) past
  unfold weights
  have each : ((L.form e i).terms.map fun t : ℕ × Fin q =>
        if L.addr t.1 = x then algebraMap (ZMod q) E (toZ t.2) else 0) =
      ((L.form e i).terms.map fun t : ℕ × Fin q => if t.1 = x then t.2 else 0).map
        fun a => algebraMap (ZMod q) E (toZ a) := by
    rw [List.map_map]
    refine List.map_congr_left fun t _ => ?_
    rw [Function.comp_apply, addr]
    split_ifs
    · rfl
    · rw [toZ_zero, map_zero]
  rw [each]
  calc ((((L.form e i).terms.map fun t : ℕ × Fin q => if t.1 = x then t.2 else 0).map
          fun a => algebraMap (ZMod q) E (toZ a)).sum)
      = ((((L.form e i).terms.map fun t : ℕ × Fin q => if t.1 = x then t.2 else 0).map
          toZ).map (algebraMap (ZMod q) E)).sum := by
        simp only [List.map_map, Function.comp_def]
    _ = algebraMap (ZMod q) E
          (((L.form e i).terms.map fun t : ℕ × Fin q => if t.1 = x then t.2 else 0).map
            toZ).sum := (map_list_sum _ _).symm
    _ = 0 := by rw [← toZ_list_sum, zero, toZ_zero, map_zero]

/-- **A lane's columns are zero past its last row.** -/
theorem column_past (w : ℕ) (T : ℕ → E) (e : Fin 4) {i : ℕ} (past : L.rows.length ≤ i) :
    L.column w T e i = 0 := by
  unfold column known weights
  rw [L.form_of_le e past]
  change algebraMap (ZMod q) E (toZ 0) + cubeSum w (fun x => T x * 0) = 0
  rw [toZ_zero, map_zero, zero_add]
  simp only [mul_zero, cubeSum_zero]

end RowLane

end ProtogaLattice.Exec.Circuit

namespace ProtogaLattice.Exec.IVC.DirectFresh.Register

open Finset MvPolynomial ProtogaLattice.Math ProtogaLattice.Exec ProtogaLattice.Exec.Circuit
  ProtogaLattice.Compression.Lib ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Exec.IVC.DirectFresh.SharedLane

variable {q : ℕ} [NeZero q] {E : Type} [Field E] [Algebra (ZMod q) E] {n M : ℕ}
  (C : CircuitKind → FqCCS q (2 ^ n) M 4) (count : CircuitKind → ℕ)
  (read : CircuitKind → ℕ → Fin M → Option ℕ) (L : RowLane q)

/-- **The number of cube cells of the register's batch**, for a lane of at most `rows` rows:
one for each row with a seventh power of each slot of each kind, and one a row of the lane. -/
def cubeCount (rows : ℕ) : ℕ :=
  count .light * sevenths (C .light) + count .refresh * sevenths (C .refresh) + rows

/-- **The cube cells of the register's batch**, from the cell `base`: the light kind's slots,
then the refresh kind's, then the lane of rows, one cell a row below `rows`. -/
def cubeCell (rows base : ℕ) : Fin 3 → ℕ → Option ℕ :=
  ![slotCell (RowUsed (C .light) 3) n (count .light) base,
    slotCell (RowUsed (C .refresh) 3) n (count .refresh)
      (base + count .light * sevenths (C .light)),
    fun i => if i < rows then
      some (base + count .light * sevenths (C .light) +
        count .refresh * sevenths (C .refresh) + i)
    else none]

omit [NeZero q] in
/-- **The cube cells are `cubeCount` cells from `base`**, and each member's cells are one
block of them. -/
theorem cubeCell_block {rows base : ℕ} {t : Fin 3} {i c : ℕ}
    (held : cubeCell C count rows base t i = some c) :
    (![base, base + count .light * sevenths (C .light),
        base + count .light * sevenths (C .light) + count .refresh * sevenths (C .refresh)] :
      Fin 3 → ℕ) t ≤ c ∧
    c < (![base + count .light * sevenths (C .light),
        base + count .light * sevenths (C .light) + count .refresh * sevenths (C .refresh),
        base + cubeCount C count rows] : Fin 3 → ℕ) t := by
  fin_cases t
  · exact slotCell_range held
  · exact slotCell_range held
  · change (if i < rows then some _ else none) = some c at held
    by_cases row : i < rows
    · rw [ite_eq_left row] at held
      obtain rfl := Option.some.inj held
      exact ⟨Nat.le_add_right _ _, by
        change _ + i < base + (_ + _ + rows)
        omega⟩
    · rw [ite_eq_right row] at held
      cases held

omit [NeZero q] in
theorem cubeCell_range {rows base : ℕ} {t : Fin 3} {i c : ℕ}
    (held : cubeCell C count rows base t i = some c) :
    base ≤ c ∧ c < base + cubeCount C count rows := by
  have block := cubeCell_block C count held
  fin_cases t
  · change base ≤ c ∧ c < base + _ at block
    unfold cubeCount
    omega
  · change base + _ ≤ c ∧ c < base + _ + _ at block
    unfold cubeCount
    omega
  · change base + _ + _ ≤ c ∧ c < base + _ at block
    omega

omit [NeZero q] in
/-- **No two rows or cubes share a cell.** -/
theorem cubeCell_apart {rows base : ℕ} {t t' : Fin 3} {i i' c : ℕ}
    (held : cubeCell C count rows base t i = some c)
    (held' : cubeCell C count rows base t' i' = some c) : t = t' ∧ i = i' := by
  have block := cubeCell_block C count held
  have block' := cubeCell_block C count held'
  fin_cases t <;> fin_cases t'
  · exact ⟨rfl, slotCell_apart held held'⟩
  · change _ ≤ c ∧ c < base + _ at block
    change base + _ ≤ c ∧ _ at block'
    omega
  · change _ ≤ c ∧ c < base + _ at block
    change base + _ + _ ≤ c ∧ _ at block'
    omega
  · change base + _ ≤ c ∧ _ at block
    change _ ≤ c ∧ c < base + _ at block'
    omega
  · exact ⟨rfl, slotCell_apart held held'⟩
  · change _ ≤ c ∧ c < base + _ + _ at block
    change base + _ + _ ≤ c ∧ _ at block'
    omega
  · change base + _ + _ ≤ c ∧ _ at block
    change _ ≤ c ∧ c < base + _ at block'
    omega
  · change base + _ + _ ≤ c ∧ _ at block
    change _ ≤ c ∧ c < base + _ + _ at block'
    omega
  · refine ⟨rfl, ?_⟩
    change (if i < rows then some _ else none) = some c at held
    change (if i' < rows then some _ else none) = some c at held'
    by_cases row : i < rows
    · by_cases row' : i' < rows
      · rw [ite_eq_left row] at held
        rw [ite_eq_left row'] at held'
        have same := (Option.some.inj held).trans (Option.some.inj held').symm
        omega
      · rw [ite_eq_right row'] at held'
        cases held'
    · rw [ite_eq_right row] at held
      cases held

variable [Fact q.Prime] (index : ℕ) (clear : Prop) [Decidable clear]

/-- **Value `3` of a member is zero at a row with no cell**, for a lane of at most `rows`
rows. -/
theorem column_idle {rows base : ℕ} (short : L.rows.length ≤ rows) (w : ℕ) (T : ℕ → E)
    {t : Fin 3} {i : ℕ} (absent : cubeCell C count rows base t i = none) :
    (batch (E := E) C count read L index clear).columns w T (weights C count read L)
      (t, some 3) i = 0 := by
  fin_cases t
  · refine SharedLane.column_idle (C .light) (count .light) (read .light) 3 (fun marked => ?_)
      w T
    have cell : slotCell (RowUsed (C .light) 3) n (count .light) base i = none := absent
    unfold slotCell at cell
    rw [ite_eq_left marked] at cell
    cases cell
  · refine SharedLane.column_idle (C .refresh) (count .refresh) (read .refresh) 3
      (fun marked => ?_) w T
    have cell : slotCell (RowUsed (C .refresh) 3) n (count .refresh)
      (base + count .light * sevenths (C .light)) i = none := absent
    unfold slotCell at cell
    rw [ite_eq_left marked] at cell
    cases cell
  · refine L.column_past w T 3 (Nat.le_trans short (Nat.le_of_not_lt fun row => ?_))
    have cell : (if i < rows then some (base + count .light * sevenths (C .light) +
      count .refresh * sevenths (C .refresh) + i) else none) = none := absent
    rw [ite_eq_left row] at cell
    cases cell

omit [Fact q.Prime] in
/-- **The batch's weights are zero on a cell that no slot reads** and that is past the columns
that the lane of rows depends on. -/
theorem weights_free {m x : ℕ} (addr : ∀ c, L.addr c = c)
    (depends : ∀ r ∈ L.rows, r.DependsBelow m) (past : m ≤ x)
    (unread : ∀ kind, ∀ t < count kind, ∀ c, read kind t c ≠ some x) (j : Fin 3) (e : Fin 4)
    (i : ℕ) : weights (E := E) C count read L j e i x = 0 := by
  fin_cases j
  · exact SharedLane.weights_unread (C .light) (count .light) (read .light) e i (unread .light)
  · exact SharedLane.weights_unread (C .refresh) (count .refresh) (read .refresh) e i
      (unread .refresh)
  · exact L.weights_past addr depends e i past

/-- **A column of the batch over a table of base-field cells**, as a base-field value. -/
noncomputable def baseColumn (w : ℕ) (W : ℕ → ZMod q) (p : Fin 3 × Option (Fin 4)) (i : ℕ) :
    ZMod q :=
  (batch (E := ZMod q) C count read L index clear).columns w W (weights C count read L) p i

omit [NeZero q] in
theorem map_cubeSum (w : ℕ) (W A : ℕ → ZMod q) (A' : ℕ → E)
    (same : ∀ x, algebraMap (ZMod q) E (A x) = A' x) :
    algebraMap (ZMod q) E (cubeSum w fun x => W x * A x) =
      cubeSum w fun x => algebraMap (ZMod q) E (W x) * A' x := by
  rw [cubeSum_eq_sum_range, cubeSum_eq_sum_range, map_sum]
  exact sum_congr rfl fun x _ => by rw [map_mul, same]

/-- **The columns over a table of base-field cells are base-field values.** -/
theorem baseColumn_map (w : ℕ) (W : ℕ → ZMod q) (p : Fin 3 × Option (Fin 4)) (i : ℕ) :
    algebraMap (ZMod q) E (baseColumn C count read L index clear w W p i) =
      (batch (E := E) C count read L index clear).columns w
        (fun x => algebraMap (ZMod q) E (W x)) (weights C count read L) p i := by
  obtain ⟨j, o⟩ := p
  cases o with
  | none =>
    change algebraMap (ZMod q) E (0 + 0) = 0 + 0
    rw [add_zero, map_zero, add_zero]
  | some e =>
    unfold baseColumn DirectBatch.columns
    rw [map_add]
    fin_cases j
    · exact congrArg₂ (· + ·) (SharedLane.known_base (C .light) _ _ e i)
        (map_cubeSum w W _ _ fun x => SharedLane.weights_base (C .light) _ _ e i x)
    · exact congrArg₂ (· + ·) (SharedLane.known_base (C .refresh) _ _ e i)
        (map_cubeSum w W _ _ fun x => SharedLane.weights_base (C .refresh) _ _ e i x)
    · refine congrArg₂ (· + ·) rfl (map_cubeSum w W _ _ fun x => ?_)
      change algebraMap (ZMod q) E (L.weights (E := ZMod q) e i x) = L.weights (E := E) e i x
      unfold RowLane.weights
      rw [map_list_sum, List.map_map]
      refine congrArg List.sum (List.map_congr_left fun t _ => ?_)
      rw [Function.comp_apply]
      split_ifs
      · rfl
      · exact map_zero _

/-- **`Extension.ofCubes_table` for the register's batch and its cube cells.** Take a lane of
at most `rows` rows, column `c` at the cell `c`, whose rows depend on the columns below `m`,
and cube cells from `base` that are past `m`, that no slot reads, and that end inside the
table. Then a table `W` that clears the batch agrees outside the cube cells with a table that
clears the batch extended by the three cube members, with the weights of the layout. -/
theorem cubes_table {rows base m : ℕ} (short : L.rows.length ≤ rows) (addr : ∀ c, L.addr c = c)
    (depends : ∀ r ∈ L.rows, r.DependsBelow m) (past : m ≤ base) (d w : ℕ)
    (inside : base + cubeCount C count rows ≤ 2 ^ w)
    (unread : ∀ kind, ∀ t < count kind, ∀ c x, read kind t c = some x →
      x < base ∨ base + cubeCount C count rows ≤ x)
    (W : ℕ → E)
    (cleared : ∀ j,
      (∀ i < 2 ^ (batch (E := E) C count read L index clear).n,
        (batch (E := E) C count read L index clear).residual
          ((batch (E := E) C count read L index clear).lane j)
          ((batch (E := E) C count read L index clear).columns w W
            (weights C count read L)) i = 0) ∧
      ∀ i < 2 ^ (batch (E := E) C count read L index clear).n,
        (batch (E := E) C count read L index clear).residual
          ((batch (E := E) C count read L index clear).ccs j)
          ((batch (E := E) C count read L index clear).columns w W
            (weights C count read L)) i = 0) :
    ∃ W' : ℕ → E, (∀ z, (∀ t i, cubeCell C count rows base t i ≠ some z) → W' z = W z) ∧
      ∀ j, (∀ i < 2 ^ ((cubes (E := E) C count read L index clear).extended d).n,
          ((cubes (E := E) C count read L index clear).extended d).residual
            (((cubes (E := E) C count read L index clear).extended d).lane j)
            (((cubes (E := E) C count read L index clear).extended d).columns w W'
              ((cubes (E := E) C count read L index clear).weights (weights C count read L)
                (cellWeights (cubeCell C count rows base) 0))) i = 0) ∧
        ∀ i < 2 ^ ((cubes (E := E) C count read L index clear).extended d).n,
          ((cubes (E := E) C count read L index clear).extended d).residual
            (((cubes (E := E) C count read L index clear).extended d).ccs j)
            (((cubes (E := E) C count read L index clear).extended d).columns w W'
              ((cubes (E := E) C count read L index clear).weights (weights C count read L)
                (cellWeights (cubeCell C count rows base) 0))) i = 0 := by
  unfold cubes
  refine Extension.ofCubes_table (batch (E := E) C count read L index clear)
    (id : Fin 3 → Fin 3) 0 3 (cubedRows C) _ d w W (weights C count read L)
    (cubeCell C count rows base) ?_ ?_ ?_ ?_ cleared
  · intro t i c held
    exact Nat.lt_of_lt_of_le (cubeCell_range C count held).2 inside
  · intro t i t' i' c held held'
    exact cubeCell_apart C count held held'
  · intro j e i' t i c held
    have range := cubeCell_range C count held
    refine weights_free C count read L addr depends (Nat.le_trans past range.1)
      (fun kind s real col reads => ?_) j e i'
    have place := unread kind s real col c reads
    omega
  · intro t i _ absent
    exact column_idle C count read L index clear short w W absent

/-- **The table with the register's cubes written**: the cell of member `t` at row `i` holds
the cube of value `3` of member `t` at row `i` over the table `W`, and every other cell is
`W`'s. -/
noncomputable def cubeTable (rows base w : ℕ) (W : ℕ → ZMod q) : ℕ → ZMod q :=
  withCubes (cubeCell C count rows base)
    (fun t i => baseColumn C count read L index clear w W (t, some 3) i) W

theorem cubeTable_outside (rows base w : ℕ) (W : ℕ → ZMod q) {z : ℕ}
    (outside : z < base ∨ base + cubeCount C count rows ≤ z) :
    cubeTable C count read L index clear rows base w W z = W z :=
  withCubes_outside _ W fun t i held => by
    have range := cubeCell_range C count held
    omega

/-- **Writing the cubes changes no column**: the cube cells are cells that no slot reads, past
the columns of the lane of rows. -/
theorem cubeTable_columns {rows base m : ℕ} (addr : ∀ c, L.addr c = c)
    (depends : ∀ r ∈ L.rows, r.DependsBelow m) (past : m ≤ base) (w : ℕ)
    (unread : ∀ kind, ∀ t < count kind, ∀ c x, read kind t c = some x →
      x < base ∨ base + cubeCount C count rows ≤ x)
    (W : ℕ → ZMod q) :
    (batch (E := E) C count read L index clear).columns w
        (fun x => algebraMap (ZMod q) E (cubeTable C count read L index clear rows base w W x))
        (weights C count read L) =
      (batch (E := E) C count read L index clear).columns w
        (fun x => algebraMap (ZMod q) E (W x)) (weights C count read L) := by
  refine DirectBatch.columns_congr _ w _ _ _ fun x differs j e i => ?_
  have inside : base ≤ x ∧ x < base + cubeCount C count rows := by
    by_contra out
    exact differs (congrArg _ (cubeTable_outside C count read L index clear rows base w W
      (by omega)))
  refine weights_free C count read L addr depends (Nat.le_trans past inside.1)
    (fun kind s real col reads => ?_) j e i
  have place := unread kind s real col x reads
  omega

/-- **A table that clears the batch clears it with the cubes written.** -/
theorem cubeTable_cleared {rows base m : ℕ} (addr : ∀ c, L.addr c = c)
    (depends : ∀ r ∈ L.rows, r.DependsBelow m) (past : m ≤ base) (w : ℕ)
    (unread : ∀ kind, ∀ t < count kind, ∀ c x, read kind t c = some x →
      x < base ∨ base + cubeCount C count rows ≤ x)
    (W : ℕ → ZMod q)
    (cleared : ∀ j,
      (∀ i < 2 ^ (batch (E := E) C count read L index clear).n,
        (batch (E := E) C count read L index clear).residual
          ((batch (E := E) C count read L index clear).lane j)
          ((batch (E := E) C count read L index clear).columns w
            (fun x => algebraMap (ZMod q) E (W x)) (weights C count read L)) i = 0) ∧
      ∀ i < 2 ^ (batch (E := E) C count read L index clear).n,
        (batch (E := E) C count read L index clear).residual
          ((batch (E := E) C count read L index clear).ccs j)
          ((batch (E := E) C count read L index clear).columns w
            (fun x => algebraMap (ZMod q) E (W x)) (weights C count read L)) i = 0) :
    ∀ j,
      (∀ i < 2 ^ (batch (E := E) C count read L index clear).n,
        (batch (E := E) C count read L index clear).residual
          ((batch (E := E) C count read L index clear).lane j)
          ((batch (E := E) C count read L index clear).columns w
            (fun x => algebraMap (ZMod q) E
              (cubeTable C count read L index clear rows base w W x))
            (weights C count read L)) i = 0) ∧
      ∀ i < 2 ^ (batch (E := E) C count read L index clear).n,
        (batch (E := E) C count read L index clear).residual
          ((batch (E := E) C count read L index clear).ccs j)
          ((batch (E := E) C count read L index clear).columns w
            (fun x => algebraMap (ZMod q) E
              (cubeTable C count read L index clear rows base w W x))
            (weights C count read L)) i = 0 := by
  rw [cubeTable_columns C count read L index clear addr depends past w unread W]
  exact cleared

/-- **The table with the cubes written holds the cubes**: at every row, the table against the
layout's weights `cubeAt` is the cube of value `3` of the member over that table. -/
theorem cubeTable_cubes {rows base m : ℕ} (short : L.rows.length ≤ rows)
    (addr : ∀ c, L.addr c = c) (depends : ∀ r ∈ L.rows, r.DependsBelow m) (past : m ≤ base)
    (w : ℕ) (inside : base + cubeCount C count rows ≤ 2 ^ w)
    (unread : ∀ kind, ∀ t < count kind, ∀ c x, read kind t c = some x →
      x < base ∨ base + cubeCount C count rows ≤ x)
    (W : ℕ → ZMod q) (t : Fin 3) (i : ℕ) :
    (cubeSum w fun z =>
        algebraMap (ZMod q) E (cubeTable C count read L index clear rows base w W z) *
          cubeAt (cubeCell C count rows base) t i z) =
      (batch (E := E) C count read L index clear).columns w
        (fun x => algebraMap (ZMod q) E (cubeTable C count read L index clear rows base w W x))
        (weights C count read L) (t, some 3) i ^ 3 := by
  rw [cubeTable_columns C count read L index clear addr depends past w unread W]
  rcases held : cubeCell C count rows base t i with _ | c
  · rw [cubeSum_withCubes_none w _ held,
      column_idle C count read L index clear short w _ held, zero_pow (by norm_num)]
  · exact (cubeSum_withCubes_cell w _ W
      (fun _ _ _ _ _ first second => cubeCell_apart C count first second) held
      (Nat.lt_of_lt_of_le (cubeCell_range C count held).2 inside)).trans
      (congrArg (· ^ 3) (baseColumn_map (E := E) C count read L index clear w W (t, some 3) i))

end ProtogaLattice.Exec.IVC.DirectFresh.Register
