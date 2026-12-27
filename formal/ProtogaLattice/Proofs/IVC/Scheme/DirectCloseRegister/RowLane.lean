import ProtogaLattice.Proofs.Compression.Fresh.Direct.Composition
import ProtogaLattice.Implementation.Circuits.Gadgets.Field

/-!
# A circuit's rows as a lane of a direct batch

Decision records: `paper/decisions/DR-034-fresh-direct-assignment.md` and
`paper/decisions/DR-045-direct-close-compression.md`, section 9. A direct batch
(`DirectFresh.DirectBatch`) reads each of a member's columns as a known part plus a linear form
of the packed table, and asks that the member's polynomial vanish on every row. Here a list of
rows `a · b + s⁷ = c` over linear forms is such a member with four columns, one for each of
`a`, `b`, `c` and `s`, and the polynomial `X₀ X₁ − X₂ + X₃⁷` of degree 7.

A lane's column `c` is the cell `addr c` of the packed table. Two lanes share a value by giving
one cell to a column each. A form's constant is the known part of its column, so a public input
is a constant of the forms and no cell.

* `RowLane`, `RowLane.env`: rows with the cell of each column, and **the assignment that a
  packed table holds**.
* `RowLane.form`, `known`, `weights`, `column`, `column_eq`: the four forms of row `i`, and
  **the column's value is the form's value at the table's assignment**.
* `rowGate`, `rowGate_totalDegree`: **the row polynomial, of degree at most 7.**
* `RowLane.gate_eq_zero_iff`, `RowLane.cleared_iff`: **the polynomial vanishes on every row
  exactly when the rows hold of the table's assignment.**
* `rowGateAt`, `RowLane.residual_eq`, `RowLane.member_cleared_iff`: the same for a member of a
  direct batch whose polynomial, known parts and weights are the lane's.
* `RowLane.batch`, `RowLane.batch_degree`, `RowLane.batch_cleared_iff`: **the lane as a batch
  of one member, of degree 8 with the batch's equality factor.**
* `rowLane_honest_table`: **completeness.** From a table whose cells make a formal circuit's
  precondition hold, the table with the prover's assignment written on the circuit's own cells
  makes the rows hold and changes no other cell.
-/

namespace ProtogaLattice.Exec.Circuit

open Fin.CommRing ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Compression.Lib

variable {q : ℕ} [NeZero q]

/-- **Rows with the cell of each column**: column `c` of the rows' assignment is the cell
`addr c` of the packed table. -/
structure RowLane (q : ℕ) where
  rows : List (Row q)
  addr : ℕ → ℕ

/-- The four forms of a row: `a`, `b`, `c`, `s`. -/
def Row.form (r : Row q) : Fin 4 → Lin q :=
  ![r.a, r.b, r.c, r.s]

namespace RowLane

variable (L : RowLane q)

/-- **The assignment that a packed table of `2^w` cells holds**: column `c` at the cell
`addr c`, and `0` for a cell past the table. -/
def env (w : ℕ) (W : ℕ → ZMod q) : Env q :=
  fun c => if L.addr c < 2 ^ w then ofZ (W (L.addr c)) else 0

/-- Form `e` of row `i`, the zero form past the last row. -/
def form (e : Fin 4) (i : ℕ) : Lin q :=
  (L.rows[i]?.map fun r => r.form e).getD 0

theorem form_of_lt (e : Fin 4) {i : ℕ} (h : i < L.rows.length) :
    L.form e i = (L.rows[i]).form e := by
  rw [form, List.getElem?_eq_getElem h, Option.map_some, Option.getD_some]

theorem form_of_le (e : Fin 4) {i : ℕ} (h : L.rows.length ≤ i) : L.form e i = 0 := by
  rw [form, List.getElem?_eq_none h, Option.map_none, Option.getD_none]

variable {E : Type} [Field E] [Algebra (ZMod q) E]

/-- The known part of column `e` on row `i`: the form's constant. -/
def known (e : Fin 4) (i : ℕ) : E :=
  algebraMap (ZMod q) E (toZ (L.form e i).const)

/-- The weight of the cell `x` in column `e` on row `i`: the coefficients of the form's terms
on the columns of that cell. -/
def weights (e : Fin 4) (i x : ℕ) : E :=
  ((L.form e i).terms.map fun t =>
    if L.addr t.1 = x then algebraMap (ZMod q) E (toZ t.2) else 0).sum

/-- Column `e` on row `i` over a packed table of `2^w` cells. -/
noncomputable def column (w : ℕ) (W : ℕ → E) (e : Fin 4) (i : ℕ) : E :=
  L.known e i + cubeSum w fun x => W x * L.weights e i x

omit [NeZero q] in
theorem sum_terms (w : ℕ) (W : ℕ → E) (terms : List (ℕ × Fin q)) :
    (∑ x ∈ Finset.range (2 ^ w), W x * (terms.map fun t =>
        if L.addr t.1 = x then algebraMap (ZMod q) E (toZ t.2) else 0).sum) =
      (terms.map fun t => if L.addr t.1 < 2 ^ w then
        algebraMap (ZMod q) E (toZ t.2) * W (L.addr t.1) else 0).sum := by
  induction terms with
  | nil => simp
  | cons t terms ih =>
    simp only [List.map_cons, List.sum_cons, mul_add, Finset.sum_add_distrib, ih]
    congr 1
    simp only [mul_ite, mul_zero, Finset.sum_ite_eq, Finset.mem_range]
    split_ifs
    · exact mul_comm _ _
    · rfl

/-- **A column's value is its form's value at the table's assignment.** -/
theorem column_eq (w : ℕ) (W : ℕ → ZMod q) (e : Fin 4) (i : ℕ) :
    L.column w (fun x => algebraMap (ZMod q) E (W x)) e i =
      algebraMap (ZMod q) E (toZ ((L.form e i).eval (L.env w W))) := by
  unfold column known weights
  rw [cubeSum_eq_sum_range, sum_terms, Lin.eval, toZ_add, map_add,
    toZ_list_sum, map_list_sum, List.map_map, List.map_map]
  congr 2
  refine List.map_congr_left fun t _ => ?_
  simp only [Function.comp_apply, env, toZ_mul]
  split_ifs
  · rw [toZ_ofZ, map_mul]
  · rw [toZ_zero, mul_zero, map_zero]

end RowLane

section Gate

variable (E : Type) [Field E]

/-- **The row polynomial** `X₀ X₁ − X₂ + X₃⁷` on the columns `a`, `b`, `c`, `s`. -/
noncomputable def rowGate : MvPolynomial (Fin 4) E :=
  MvPolynomial.X 0 * MvPolynomial.X 1 - MvPolynomial.X 2 + MvPolynomial.X 3 ^ 7

/-- **The row polynomial has degree at most 7**, the degree of Poseidon2's S-box. -/
theorem rowGate_totalDegree : (rowGate E).totalDegree ≤ 7 := by
  unfold rowGate
  refine (MvPolynomial.totalDegree_add _ _).trans (max_le ?_ ?_)
  · refine (MvPolynomial.totalDegree_sub _ _).trans (max_le ?_ ?_)
    · refine (MvPolynomial.totalDegree_mul _ _).trans ?_
      rw [MvPolynomial.totalDegree_X, MvPolynomial.totalDegree_X]
      norm_num
    · rw [MvPolynomial.totalDegree_X]
      norm_num
  · refine (MvPolynomial.totalDegree_pow _ _).trans ?_
    rw [MvPolynomial.totalDegree_X]

variable {E}

theorem eval_rowGate (v : Fin 4 → E) :
    MvPolynomial.eval v (rowGate E) = v 0 * v 1 - v 2 + v 3 ^ 7 := by
  simp [rowGate]

end Gate

namespace RowLane

variable (L : RowLane q) {E : Type} [Field E] [Algebra (ZMod q) E]

/-- The row polynomial at the columns of row `i` is the row's defect at the table's
assignment. -/
theorem gate_eq (w : ℕ) (W : ℕ → ZMod q) (i : ℕ) :
    MvPolynomial.eval (fun e => L.column w (fun x => algebraMap (ZMod q) E (W x)) e i)
        (rowGate E) =
      algebraMap (ZMod q) E (toZ ((L.form 0 i).eval (L.env w W) * (L.form 1 i).eval (L.env w W) -
        (L.form 2 i).eval (L.env w W) + (L.form 3 i).eval (L.env w W) ^ 7)) := by
  rw [eval_rowGate]
  simp only [column_eq, toZ_add, toZ_sub, toZ_mul, toZ_pow, map_add, map_sub, map_mul, map_pow]

variable [Fact q.Prime]

/-- **The row polynomial vanishes on row `i` exactly when the row holds**, and on every row
past the last. -/
theorem gate_eq_zero_iff (w : ℕ) (W : ℕ → ZMod q) (i : ℕ) :
    MvPolynomial.eval (fun e => L.column w (fun x => algebraMap (ZMod q) E (W x)) e i)
        (rowGate E) = 0 ↔
      ∀ h : i < L.rows.length, (L.rows[i]).Holds (L.env w W) := by
  rw [gate_eq, map_eq_zero_iff _ (algebraMap (ZMod q) E).injective, ← toZ_zero,
    toZ_injective.eq_iff]
  by_cases h : i < L.rows.length
  · simp only [L.form_of_lt _ h, h, forall_true_left, Row.Holds]
    change (L.rows[i]).a.eval _ * (L.rows[i]).b.eval _ - (L.rows[i]).c.eval _ +
      (L.rows[i]).s.eval _ ^ 7 = 0 ↔ _
    rw [sub_add_eq_add_sub, sub_eq_zero]
  · have past := Nat.le_of_not_lt h
    simp only [L.form_of_le _ past, Lin.eval_zero, h, IsEmpty.forall_iff, iff_true]
    rw [mul_zero, sub_zero, zero_add]
    exact zero_pow (by norm_num)

/-- **The row polynomial vanishes on the first `2^n` rows exactly when the rows hold** of the
table's assignment, for at most `2^n` rows. -/
theorem cleared_iff {n : ℕ} (rows : L.rows.length ≤ 2 ^ n) (w : ℕ) (W : ℕ → ZMod q) :
    (∀ i < 2 ^ n, MvPolynomial.eval
        (fun e => L.column w (fun x => algebraMap (ZMod q) E (W x)) e i) (rowGate E) = 0) ↔
      RowsHold (L.env w W) L.rows := by
  constructor
  · intro clear r hr
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hr
    exact (L.gate_eq_zero_iff (E := E) w W i).mp (clear i (lt_of_lt_of_le hi rows)) hi
  · intro hold i _
    exact (L.gate_eq_zero_iff w W i).mpr fun hi => hold _ (List.getElem_mem hi)

end RowLane

/-! ## The lane as a member of a direct batch -/

section Member

variable {E : Type} [Field E] {k eqs : ℕ}

/-- **The row polynomial of the member `j`**, with the columns `a`, `b`, `c`, `s` in the
values `slot`. -/
noncomputable def rowGateAt {members : ℕ} (j : Fin members) (slot : Fin 4 → Fin eqs) :
    MvPolynomial (Fin members × Option (Fin eqs)) E :=
  MvPolynomial.rename (fun e => (j, some (slot e))) (rowGate E)

theorem rowGateAt_totalDegree {members : ℕ} (j : Fin members) (slot : Fin 4 → Fin eqs) :
    (rowGateAt (E := E) j slot).totalDegree ≤ 7 :=
  (MvPolynomial.totalDegree_rename_le _ _).trans (rowGate_totalDegree E)

variable [Algebra (ZMod q) E] (L : RowLane q)

/-- **A member's residual is the row polynomial at the lane's columns**, for a member of a
direct batch whose polynomial is the row polynomial and whose known parts and weights are the
lane's. -/
theorem RowLane.residual_eq (B : DirectBatch E k eqs) (A : Fin k → Fin eqs → ℕ → ℕ → E)
    (j : Fin B.members) (slot : Fin 4 → Fin eqs) (ccs : B.ccs j = rowGateAt j slot)
    (known : ∀ e i, B.known (j, some (slot e)) i = L.known e i)
    (weights : ∀ e i x, A (B.run j) (slot e) i x = L.weights e i x) (w : ℕ) (W : ℕ → E)
    (i : ℕ) :
    B.residual (B.ccs j) (B.columns w W A) i =
      MvPolynomial.eval (fun e => L.column w W e i) (rowGate E) := by
  rw [DirectBatch.residual, ccs, rowGateAt, MvPolynomial.eval_rename]
  refine congrArg (fun v => MvPolynomial.eval v (rowGate E)) (funext fun e => ?_)
  simp only [Function.comp_apply, DirectBatch.columns, known, weights, RowLane.column]

/-- **A member's residuals vanish on the batch's rows exactly when the lane's rows hold** of
the table's assignment, for a lane of at most `2^n` rows. -/
theorem RowLane.member_cleared_iff [Fact q.Prime] (B : DirectBatch E k eqs)
    (A : Fin k → Fin eqs → ℕ → ℕ → E) (j : Fin B.members) (slot : Fin 4 → Fin eqs)
    (ccs : B.ccs j = rowGateAt j slot)
    (known : ∀ e i, B.known (j, some (slot e)) i = L.known e i)
    (weights : ∀ e i x, A (B.run j) (slot e) i x = L.weights e i x)
    (rows : L.rows.length ≤ 2 ^ B.n) (w : ℕ) (W : ℕ → ZMod q) :
    (∀ i < 2 ^ B.n, B.residual (B.ccs j)
        (B.columns w (fun x => algebraMap (ZMod q) E (W x)) A) i = 0) ↔
      RowsHold (L.env w W) L.rows := by
  rw [← L.cleared_iff (E := E) rows w W]
  exact forall₂_congr fun i _ => by rw [L.residual_eq B A j slot ccs known weights]

/-- **The lane as a batch of one member** on `n` row variables: the four columns of the rows,
the row polynomial, and no ternary column. Its degree `8` is the row polynomial's with the
batch's equality factor. -/
noncomputable def RowLane.batch (n : ℕ) : DirectBatch E 1 4 where
  n := n
  d := 8
  members := 1
  run _ := 0
  known p i := p.2.elim 0 fun e => L.known e i
  lane _ := 0
  ccs j := rowGateAt j id

/-- The weights of the batch of one member. -/
noncomputable def RowLane.batchWeights (_ : Fin 1) (e : Fin 4) (i x : ℕ) : E :=
  L.weights e i x

/-- **The batch of one member has degree at most 8.** -/
theorem RowLane.batch_degree [Fintype E] [DecidableEq E] (n : ℕ) :
    (L.batch (E := E) n).Degree := by
  intro γ β
  unfold DirectBatch.combination
  refine (MvPolynomial.totalDegree_mul _ _).trans ?_
  rw [MvPolynomial.totalDegree_X]
  refine Nat.le_trans (Nat.add_le_add_left
    (MvPolynomial.totalDegree_finsetSum_le (d := 7) fun j _ => ?_) 1) (Nat.le_refl 8)
  refine (MvPolynomial.totalDegree_mul _ _).trans ?_
  rw [MvPolynomial.totalDegree_C, zero_add]
  refine (MvPolynomial.totalDegree_add _ _).trans (max_le ?_ ?_)
  · refine (MvPolynomial.totalDegree_rename_le _ _).trans ?_
    have zero : (L.batch (E := E) n).lane j = 0 := rfl
    rw [zero, MvPolynomial.totalDegree_zero]
    exact Nat.zero_le _
  · refine (MvPolynomial.totalDegree_mul _ _).trans ?_
    rw [MvPolynomial.totalDegree_C, zero_add]
    exact (MvPolynomial.totalDegree_rename_le _ _).trans (rowGateAt_totalDegree _ _)

/-- **Every residual of the batch of one member vanishes exactly when the lane's rows hold** of
the table's assignment. -/
theorem RowLane.batch_cleared_iff [Fact q.Prime] {n : ℕ} (rows : L.rows.length ≤ 2 ^ n) (w : ℕ)
    (W : ℕ → ZMod q) :
    (∀ j, (∀ i < 2 ^ (L.batch (E := E) n).n, (L.batch n).residual ((L.batch n).lane j)
          ((L.batch n).columns w (fun x => algebraMap (ZMod q) E (W x)) L.batchWeights) i = 0) ∧
        ∀ i < 2 ^ (L.batch (E := E) n).n, (L.batch n).residual ((L.batch n).ccs j)
          ((L.batch n).columns w (fun x => algebraMap (ZMod q) E (W x)) L.batchWeights) i = 0) ↔
      RowsHold (L.env w W) L.rows := by
  have member := L.member_cleared_iff (L.batch (E := E) n) L.batchWeights (0 : Fin 1) id rfl
    (fun _ _ => rfl) (fun _ _ _ => rfl) rows w W
  constructor
  · exact fun clear => member.mp (clear (0 : Fin 1)).2
  · intro hold (j : Fin 1)
    obtain rfl : j = (0 : Fin 1) := Subsingleton.elim _ _
    refine ⟨fun i _ => ?_, member.mpr hold⟩
    show MvPolynomial.eval _ (0 : MvPolynomial (Fin 1 × Option (Fin 4)) E) = 0
    exact map_zero _

end Member

/-! ## Completeness -/

/-- **The honest table.** A formal circuit starts at column `n`, the cells of the columns below
its end are distinct and inside the table, and the table's assignment has the circuit's
precondition. Then some table makes the circuit's rows hold, agrees with the first on every
cell that is not one of the circuit's own columns', and holds the same values on the columns
below `n`. -/
theorem rowLane_honest_table {α : Type} (c : FormalCircuit q α) (n : ℕ)
    (assume : c.Assumptions n) (addr : ℕ → ℕ) {w : ℕ}
    (distinct : ∀ a < n + width (c.main.ops n), ∀ b < n + width (c.main.ops n),
      addr a = addr b → a = b)
    (inside : ∀ a < n + width (c.main.ops n), addr a < 2 ^ w) (W : ℕ → ZMod q)
    (pre : c.Pre n ((⟨rows (c.main.ops n), addr⟩ : RowLane q).env w W)) :
    ∃ W' : ℕ → ZMod q,
      (∀ x, (∀ a, n ≤ a → a < n + width (c.main.ops n) → addr a ≠ x) → W' x = W x) ∧
      (∀ a < n, (⟨rows (c.main.ops n), addr⟩ : RowLane q).env w W' a =
        (⟨rows (c.main.ops n), addr⟩ : RowLane q).env w W a) ∧
      RowsHold ((⟨rows (c.main.ops n), addr⟩ : RowLane q).env w W') (rows (c.main.ops n)) := by
  classical
  set L : RowLane q := ⟨rows (c.main.ops n), addr⟩ with hL
  obtain ⟨outside, hold⟩ := c.complete n (L.env w W) assume pre
  set filled := fill (c.main.ops n) (L.env w W) with hfilled
  let own (x : ℕ) : Prop := ∃ a, n ≤ a ∧ a < n + width (c.main.ops n) ∧ addr a = x
  let W' : ℕ → ZMod q := fun x => if h : own x then toZ (filled h.choose) else W x
  have agree : ∀ a < n + width (c.main.ops n), L.env w W' a = filled a := by
    intro a ha
    show (if addr a < 2 ^ w then ofZ (W' (addr a)) else 0) = filled a
    rw [ite_eq_left (inside a ha)]
    by_cases h : own (addr a)
    · have same : h.choose = a :=
        distinct _ h.choose_spec.2.1 a ha h.choose_spec.2.2
      show ofZ (if h : own (addr a) then toZ (filled h.choose) else W (addr a)) = filled a
      rw [dite_eq_left h, same, ofZ_toZ]
    · show ofZ (if h : own (addr a) then toZ (filled h.choose) else W (addr a)) = filled a
      rw [dite_eq_right h]
      have below : a < n := by
        by_contra hge
        exact h ⟨a, Nat.le_of_not_lt hge, ha, rfl⟩
      rw [outside a (Or.inl below)]
      show ofZ (W (addr a)) = if addr a < 2 ^ w then ofZ (W (addr a)) else 0
      rw [ite_eq_left (inside a ha)]
  refine ⟨W', fun x hx => ?_, fun a ha => ?_, ?_⟩
  · show (if h : own x then toZ (filled h.choose) else W x) = W x
    rw [dite_eq_right]
    rintro ⟨a, h₁, h₂, rfl⟩
    exact hx a h₁ h₂ rfl
  · rw [agree a (by omega), outside a (Or.inl ha)]
  · exact (c.local_rows n assume _ _ agree).mpr hold

end ProtogaLattice.Exec.Circuit
