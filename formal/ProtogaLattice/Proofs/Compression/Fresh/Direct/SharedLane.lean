import ProtogaLattice.Proofs.Compression.Fresh.Direct.Composition
import ProtogaLattice.Proofs.Accumulation.Hash.BundleRounds
import ProtogaLattice.Proofs.Accumulation.Hash.EquationSystem

/-!
# A shared lane: every slot of one CCS as one lane of the direct fresh game

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 9, "Shared
lanes". DR-034's direct game has one lane a circuit run. Here the runs of one CCS `C` on `2^n`
rows are one lane: row `r + 2^n · t` of the lane is row `r` of `C` on slot `t`. The slot number
is the high part of the row number, so the lane's rows are the row variables of `C` and then the
index variables.

A slot does not hold its columns in one block. Slot `t` reads column `c` of `C` at the cell
`place t c` of the packed table, and the constant column from no cell. So a column of a slot may
be a cell that another lane constrains: `placeAt` reads the public columns at the cells `cell`
that hold the slot's public input and the others at the cells `block`. The lane then shows the
CCS at the public input that those cells hold, and no claim ties two copies of a public input.

Only the slots below `count` are read. A row of a later slot has zero weights and no known
part, so its columns are zero and the row vanishes when no term of `C` is empty. No padding
assignment is committed, and a slot at or past `count` is not constrained and shows nothing.

* `entry`, `aeval_linPoly`: the dense entries of a matrix, and a row's linear form as their sum.
* `slotPub`, `slotWit`, `aeval_colVar`: the public input and the witness that slot `t` holds.
* `known`, `weights`, `poly`, `Hosts`: **the lane**: the known part of a column, its weights on
  the packed table, the CCS's combination in a batch's variables, and what it is for a member
  of a batch to be this lane.
* `column_slot`, `residual_slot`, `residual_pad`: a column of the lane at a row of slot `t` is
  that row's linear form on the slot, the row's residual is the system's row, and a row of a
  slot at or past `count` vanishes.
* `sat_of_cleared`: **soundness of sharing.** If the lane's residuals vanish on the batch's
  rows, every slot below `count` satisfies the CCS's system at the public input it reads.
* `cleared_of_sat`: **completeness of sharing.** If every slot below `count` satisfies the
  system, every residual of the lane vanishes.
* `sat_base`: the same over the base field, for a table of base-field cells.
* `placeAt`, `slotPub_placeAt`, `sat_routed`, `steps_sat`: **the routing of the public
  inputs**, and the conclusion in the form of a list of steps.
* `poly_degree`, `degree_of_members`: the lane's rows have the degree of `C`'s longest term,
  whatever the number of slots, and a batch of such members has one more.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh.SharedLane

open Finset MvPolynomial ProtogaLattice.Math ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.RoK ProtogaLattice.Exec ProtogaLattice.Compression.Lib

variable {q : ℕ} [NeZero q] {E : Type} [Field E] [Algebra (ZMod q) E] {n M s : ℕ}

/-- **The entry of matrix `l` at row `r` and column `c`**, in `E`: the sum of the matrix's cells
there. It is zero for a row past the last. -/
noncomputable def entry (C : FqCCS q (2 ^ n) M s) (l : Fin s) (r : ℕ) (c : Fin M) : E :=
  (((C.mats l).filter fun a => a.row.val = r ∧ a.col = c).map fun a =>
    algebraMap (ZMod q) E (toZ a.val)).sum

omit [NeZero q] in
/-- **A row's linear form is the sum of its entries times what the row reads at each column.** -/
theorem aeval_linPoly (C : FqCCS q (2 ^ n) M s) (v : Fin (C.w + C.w) ⊕ Fin M → E) (l : Fin s)
    (i : Fin (2 ^ n)) :
    aeval v (C.linPoly l i) = ∑ c : Fin M, entry C l i.val c * aeval v (C.colVar c) := by
  unfold FqCCS.linPoly entry
  induction C.mats l with
  | nil => simp
  | cons a L ih =>
    by_cases hr : a.row = i
    · have split : ∀ c : Fin M,
          (((a :: L).filter fun a' => a'.row.val = i.val ∧ a'.col = c).map fun a' =>
            algebraMap (ZMod q) E (toZ a'.val)).sum =
          (if c = a.col then algebraMap (ZMod q) E (toZ a.val) else 0) +
            ((L.filter fun a' => a'.row.val = i.val ∧ a'.col = c).map fun a' =>
              algebraMap (ZMod q) E (toZ a'.val)).sum := fun c => by
        rw [List.filter_cons]
        by_cases hc : c = a.col
        · rw [ite_eq_left (by simp [hr, hc]), List.map_cons, List.sum_cons, ite_eq_left hc]
        · rw [ite_eq_right (by simp [hr, Ne.symm hc]), ite_eq_right hc, zero_add]
      rw [List.filter_cons_of_pos (by simpa using hr), List.foldr_cons, map_add, map_mul,
        aeval_C, ih]
      simp only [split, add_mul, sum_add_distrib, ite_mul, zero_mul, sum_ite_eq', mem_univ,
        ite_true]
    · have drop : ∀ c : Fin M,
          ((a :: L).filter fun a' => a'.row.val = i.val ∧ a'.col = c) =
            L.filter fun a' => a'.row.val = i.val ∧ a'.col = c := fun c =>
        List.filter_cons_of_neg (by simp [Fin.val_inj, hr])
      rw [List.filter_cons_of_neg (by simpa using hr), ih]
      simp only [drop]

section Cells

variable {R : Type}

/-- **The public input that slot `t` holds**: the cells of its public columns. -/
def slotPub (C : FqCCS q (2 ^ n) M s) (wide : C.w + C.w < M) (W : ℕ → R)
    (place : ℕ → Fin M → ℕ) (t : ℕ) : Fin (C.w + C.w) → R :=
  fun a => W (place t ⟨a.val + 1, by omega⟩)

/-- **The witness that slot `t` holds**: the cell of each column. -/
def slotWit (W : ℕ → R) (place : ℕ → Fin M → ℕ) (t : ℕ) : Fin M → R :=
  fun c => W (place t c)

end Cells

omit [NeZero q] in
/-- What a row reads at a column, on slot `t`: `1` at the constant column and the column's cell
at any other. -/
theorem aeval_colVar (C : FqCCS q (2 ^ n) M s) (wide : C.w + C.w < M) (W : ℕ → E)
    (place : ℕ → Fin M → ℕ) (t : ℕ) (c : Fin M) :
    aeval (Sum.elim (slotPub C wide W place t) (slotWit W place t)) (C.colVar c) =
      if c.val = 0 then 1 else W (place t c) := by
  unfold FqCCS.colVar
  by_cases h0 : c.val = 0
  · rw [ite_eq_left h0, ite_eq_left h0, map_one]
  · rw [ite_eq_right h0, ite_eq_right h0]
    by_cases hp : 0 < c.val ∧ c.val ≤ C.w + C.w
    · rw [dite_eq_left hp, aeval_X, Sum.elim_inl]
      unfold slotPub
      congr 2
      exact Fin.ext (by simp only; omega)
    · rw [dite_eq_right hp, aeval_X, Sum.elim_inr]
      rfl

/-- **The known part of column `l` of the lane at row `i`**: the entry at the constant column,
on a slot below `count`. -/
noncomputable def known (C : FqCCS q (2 ^ n) M s) (count : ℕ) (l : Fin s) (i : ℕ) : E :=
  if i / 2 ^ n < count then ∑ c : Fin M, if c.val = 0 then entry C l (i % 2 ^ n) c else 0
  else 0

/-- **The weights of column `l` of the lane at row `i` on the packed table**: at the cell `x`,
the entries of the row at the columns that the row's slot reads there. They are zero on a slot
at or past `count`. -/
noncomputable def weights (C : FqCCS q (2 ^ n) M s) (count : ℕ) (place : ℕ → Fin M → ℕ)
    (l : Fin s) (i x : ℕ) : E :=
  if i / 2 ^ n < count then
    ∑ c : Fin M, if c.val ≠ 0 ∧ place (i / 2 ^ n) c = x then entry C l (i % 2 ^ n) c else 0
  else 0

variable [Fact q.Prime]

/-- **The lane's row polynomial** as member `j` of a batch: the CCS's combination in the
member's columns. -/
noncomputable def poly (C : FqCCS q (2 ^ n) M s) {members : ℕ} (j : Fin members) :
    MvPolynomial (Fin members × Option (Fin s)) E :=
  rename (fun l => (j, some l)) (C.termComb (K := E))

theorem div_slot (t : ℕ) (r : Fin (2 ^ n)) : (r.val + 2 ^ n * t) / 2 ^ n = t := by
  rw [Nat.add_mul_div_left _ _ (by positivity), Nat.div_eq_of_lt r.isLt, zero_add]

theorem mod_slot (t : ℕ) (r : Fin (2 ^ n)) : (r.val + 2 ^ n * t) % 2 ^ n = r.val := by
  rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt r.isLt]

omit [Fact (Nat.Prime q)] in
omit [NeZero q] in
/-- **A column of the lane at a row of slot `t` is that row's linear form on the slot.** -/
theorem column_slot (C : FqCCS q (2 ^ n) M s) (wide : C.w + C.w < M) {count w : ℕ}
    {place : ℕ → Fin M → ℕ}
    (fits : ∀ t < count, ∀ c : Fin M, c.val ≠ 0 → place t c < 2 ^ w) (W : ℕ → E) (l : Fin s)
    {t : ℕ} (real : t < count) (r : Fin (2 ^ n)) :
    known C count l (r.val + 2 ^ n * t) +
        cubeSum w (fun x => W x * weights C count place l (r.val + 2 ^ n * t) x) =
      aeval (Sum.elim (slotPub C wide W place t) (slotWit W place t)) (C.linPoly l r) := by
  rw [aeval_linPoly]
  simp only [aeval_colVar, known, weights, div_slot, mod_slot, ite_eq_left real,
    cubeSum_eq_sum_range, mul_sum]
  rw [sum_comm, ← sum_add_distrib]
  refine sum_congr rfl fun c _ => ?_
  by_cases h0 : c.val = 0
  · rw [ite_eq_left h0, ite_eq_left h0, mul_one, sum_eq_zero fun x _ => by
      rw [ite_eq_right fun both => both.1 h0, mul_zero], add_zero]
  · rw [ite_eq_right h0, ite_eq_right h0, zero_add, sum_eq_single (place t c)]
    · rw [ite_eq_left ⟨h0, rfl⟩, mul_comm]
    · intro x _ other
      rw [ite_eq_right fun both => other both.2.symm, mul_zero]
    · intro absent
      exact (absent (mem_range.mpr (fits t real c h0))).elim

section Batch

variable [Fintype E] [DecidableEq E] {k : ℕ}

/-- **Member `j` of a batch is the shared lane** of `C` with `count` slots placed by `place`:
its known parts and its weights are the lane's, its row polynomial is the CCS's combination, and
it has no range polynomial. -/
structure Hosts (B : DirectBatch E k s) (A : Fin k → Fin s → ℕ → ℕ → E) (j : Fin B.members)
    (C : FqCCS q (2 ^ n) M s) (count : ℕ) (place : ℕ → Fin M → ℕ) : Prop where
  known : ∀ l i, B.known (j, some l) i = known C count l i
  weights : ∀ l i x, A (B.run j) l i x = weights C count place l i x
  ccs : B.ccs j = poly C j
  lane : B.lane j = 0

variable {B : DirectBatch E k s} {A : Fin k → Fin s → ℕ → ℕ → E} {j : Fin B.members}
  {C : FqCCS q (2 ^ n) M s} {count : ℕ} {place : ℕ → Fin M → ℕ}

omit [NeZero q] [Fintype E] [DecidableEq E] in
/-- The lane has no range polynomial, so that residual is zero on every row. -/
theorem lane_residual (host : Hosts B A j C count place) (T : Fin B.members × Option (Fin s) →
    ℕ → E) (i : ℕ) : B.residual (B.lane j) T i = 0 := by
  rw [host.lane]
  exact map_zero _

omit [Fintype E] [DecidableEq E] in
omit [NeZero q] in
/-- **The residual of the lane at a row of slot `t` is the system's row on the slot**, for a
slot below `count`. -/
theorem residual_slot (host : Hosts B A j C count place) (wide : C.w + C.w < M) {w : ℕ}
    (fits : ∀ t < count, ∀ c : Fin M, c.val ≠ 0 → place t c < 2 ^ w) (W : ℕ → E) {t : ℕ}
    (real : t < count) (r : Fin (2 ^ n)) :
    B.residual (B.ccs j) (B.columns w W A) (r.val + 2 ^ n * t) =
      C.toSystem.rowVal (slotPub C wide W place t) (slotWit W place t) ((binEquiv n).symm r) := by
  unfold DirectBatch.residual
  rw [host.ccs, poly, eval_rename, C.rowVal_toSystem, Equiv.apply_symm_apply]
  refine congrArg (fun v => eval v (C.termComb (K := E))) (funext fun l => ?_)
  change B.known (j, some l) _ + cubeSum w (fun x => W x * A (B.run j) l _ x) = _
  rw [host.known]
  simp only [host.weights]
  exact column_slot C wide fits W l real r

omit [NeZero q] [Fintype E] [DecidableEq E] in
/-- A CCS with no empty term vanishes where every matrix's value is zero. -/
theorem eval_termComb_zero (C : FqCCS q (2 ^ n) M s) (terms : ∀ T ∈ C.terms, T.2 ≠ [])
    (v : Fin s → E) (zero : ∀ l, v l = 0) : eval v (C.termComb (K := E)) = 0 := by
  unfold FqCCS.termComb
  rw [map_list_sum, List.map_map]
  refine List.sum_eq_zero fun y hy => ?_
  obtain ⟨T, hT, rfl⟩ := List.mem_map.mp hy
  simp only [Function.comp_apply, map_mul, eval_C, map_list_prod, List.map_map]
  rcases hl : T.2 with _ | ⟨l, ls⟩
  · exact (terms T hT hl).elim
  · simp [zero]

omit [NeZero q] [Fintype E] [DecidableEq E] in
/-- **A row of a slot at or past `count` vanishes**, when no term of the CCS is empty: its
columns are zero. -/
theorem residual_pad (host : Hosts B A j C count place) (terms : ∀ T ∈ C.terms, T.2 ≠ [])
    (w : ℕ) (W : ℕ → E) {i : ℕ} (pad : ¬ i / 2 ^ n < count) :
    B.residual (B.ccs j) (B.columns w W A) i = 0 := by
  unfold DirectBatch.residual
  rw [host.ccs, poly, eval_rename]
  refine eval_termComb_zero C terms _ fun l => ?_
  change B.known (j, some l) i + cubeSum w (fun x => W x * A (B.run j) l i x) = 0
  rw [host.known]
  simp only [host.weights, known, weights, ite_eq_right pad, mul_zero, Compression.Lib.cubeSum_zero, add_zero]

omit [Fintype E] [DecidableEq E] in
omit [NeZero q] in
/-- **Soundness of sharing.** If the residuals of the lane vanish on the batch's rows, and the
slots below `count` are rows of the batch, then every slot below `count` satisfies the CCS's
system at the public input and the witness that it reads. -/
theorem sat_of_cleared (host : Hosts B A j C count place) (wide : C.w + C.w < M) {w : ℕ}
    (fits : ∀ t < count, ∀ c : Fin M, c.val ≠ 0 → place t c < 2 ^ w) (W : ℕ → E)
    (rows : count * 2 ^ n ≤ 2 ^ B.n)
    (cleared : ∀ i < 2 ^ B.n, B.residual (B.ccs j) (B.columns w W A) i = 0) :
    ∀ t < count, C.toSystem.Sat (slotPub C wide W place t) (slotWit W place t) := by
  intro t real i
  have inside : (binEquiv n i).val + 2 ^ n * t < 2 ^ B.n := by
    have row := (binEquiv n i).isLt
    calc (binEquiv n i).val + 2 ^ n * t < 2 ^ n * (t + 1) := by rw [mul_add, mul_one]; omega
      _ ≤ 2 ^ n * count := Nat.mul_le_mul_left _ real
      _ ≤ 2 ^ B.n := by rw [mul_comm]; exact rows
  have row := residual_slot host wide fits W real (binEquiv n i)
  rw [cleared _ inside, Equiv.symm_apply_apply] at row
  exact row.symm

omit [Fintype E] [DecidableEq E] in
omit [NeZero q] in
/-- **Completeness of sharing.** If every slot below `count` satisfies the CCS's system at what
it reads, and no term of the CCS is empty, then every residual of the lane vanishes, on every
row. -/
theorem cleared_of_sat (host : Hosts B A j C count place) (wide : C.w + C.w < M) {w : ℕ}
    (fits : ∀ t < count, ∀ c : Fin M, c.val ≠ 0 → place t c < 2 ^ w) (W : ℕ → E)
    (terms : ∀ T ∈ C.terms, T.2 ≠ [])
    (sat : ∀ t < count, C.toSystem.Sat (slotPub C wide W place t) (slotWit W place t)) (i : ℕ) :
    B.residual (B.lane j) (B.columns w W A) i = 0 ∧
      B.residual (B.ccs j) (B.columns w W A) i = 0 := by
  refine ⟨lane_residual host _ i, ?_⟩
  by_cases real : i / 2 ^ n < count
  · have row := residual_slot host wide fits W real
      ⟨i % 2 ^ n, Nat.mod_lt _ (by positivity)⟩
    rw [Nat.mod_add_div] at row
    rw [row]
    exact sat _ real _
  · exact residual_pad host terms w W real

end Batch

omit [NeZero q] in
/-- **Over the base field.** A slot of a table of base-field cells satisfies the system over `E`
exactly when its cells satisfy it over the base field. -/
theorem sat_base (C : FqCCS q (2 ^ n) M s) (wide : C.w + C.w < M) (W : ℕ → ZMod q)
    (place : ℕ → Fin M → ℕ) (t : ℕ) :
    C.toSystem.Sat (slotPub C wide (fun x => algebraMap (ZMod q) E (W x)) place t)
        (slotWit (fun x => algebraMap (ZMod q) E (W x)) place t) ↔
      C.toSystem.Sat (slotPub C wide W place t) (slotWit W place t) :=
  EquationSystem.sat_algebraMap_iff (K := E) C.toSystem _ _

/-! ## The routing of the public inputs -/

/-- **The placement that routes the public inputs**: slot `t` reads its public column `a + 1`
at the cell `cell t a`, and every other column at the cell `block t c`. -/
def placeAt (pub : ℕ) (block : ℕ → Fin M → ℕ) (cell : ℕ → Fin pub → ℕ) (t : ℕ) (c : Fin M) : ℕ :=
  if h : 0 < c.val ∧ c.val ≤ pub then cell t ⟨c.val - 1, by omega⟩ else block t c

section Routing

variable {R : Type}

omit [NeZero q] [Fact (Nat.Prime q)] in
/-- **The public input that a slot holds is the content of its public-input cells.** -/
theorem slotPub_placeAt (C : FqCCS q (2 ^ n) M s) (wide : C.w + C.w < M) (W : ℕ → R)
    (block : ℕ → Fin M → ℕ) (cell : ℕ → Fin (C.w + C.w) → ℕ) (t : ℕ) :
    slotPub C wide W (placeAt (C.w + C.w) block cell) t = fun a => W (cell t a) := by
  funext a
  unfold slotPub placeAt
  rw [dite_eq_left ⟨by simp, by simp only; omega⟩]
  rfl

/-- The placement stays inside a table that holds the blocks and the public-input cells. -/
theorem placeAt_fits {pub count w : ℕ} {block : ℕ → Fin M → ℕ} {cell : ℕ → Fin pub → ℕ}
    (blocks : ∀ t < count, ∀ c : Fin M, block t c < 2 ^ w)
    (cells : ∀ t < count, ∀ a, cell t a < 2 ^ w) :
    ∀ t < count, ∀ c : Fin M, c.val ≠ 0 → placeAt pub block cell t c < 2 ^ w := by
  intro t real c _
  unfold placeAt
  split_ifs
  · exact cells t real _
  · exact blocks t real c

end Routing

section Routed

variable [Fintype E] [DecidableEq E] {k : ℕ} {B : DirectBatch E k s}
  {A : Fin k → Fin s → ℕ → ℕ → E} {j : Fin B.members} {C : FqCCS q (2 ^ n) M s} {count : ℕ}
  {block : ℕ → Fin M → ℕ} {cell : ℕ → Fin (C.w + C.w) → ℕ}

omit [Fintype E] [DecidableEq E] in
omit [NeZero q] in
/-- **Soundness of sharing with routed public inputs, over the base field.** For a table of
base-field cells: if the residuals of the lane vanish on the batch's rows, every slot below
`count` satisfies the CCS's system at the public input that the cells `cell` hold, with the
witness that its cells hold. No claim is added for the public inputs: the lane reads them where
they are. -/
theorem sat_routed (host : Hosts B A j C count (placeAt (C.w + C.w) block cell))
    (wide : C.w + C.w < M) {w : ℕ} (blocks : ∀ t < count, ∀ c : Fin M, block t c < 2 ^ w)
    (cells : ∀ t < count, ∀ a, cell t a < 2 ^ w) (W : ℕ → ZMod q)
    (rows : count * 2 ^ n ≤ 2 ^ B.n)
    (cleared : ∀ i < 2 ^ B.n, B.residual (B.ccs j)
      (B.columns w (fun x => algebraMap (ZMod q) E (W x)) A) i = 0) :
    ∀ t < count, C.toSystem.Sat (fun a => W (cell t a))
      (slotWit W (placeAt (C.w + C.w) block cell) t) := by
  intro t real
  have over := sat_of_cleared host wide (placeAt_fits blocks cells) _ rows cleared t real
  rw [sat_base, slotPub_placeAt] at over
  exact over

omit [Fintype E] [DecidableEq E] in
omit [NeZero q] in
/-- **The conclusion as a list of steps.** Steps whose public inputs and witnesses are those of
the first slots, in order, each satisfy the CCS's system: what the clear verifier checks of each
uncertified step of a kind. -/
theorem steps_sat (host : Hosts B A j C count (placeAt (C.w + C.w) block cell))
    (wide : C.w + C.w < M) {w : ℕ} (blocks : ∀ t < count, ∀ c : Fin M, block t c < 2 ^ w)
    (cells : ∀ t < count, ∀ a, cell t a < 2 ^ w) (W : ℕ → ZMod q)
    (rows : count * 2 ^ n ≤ 2 ^ B.n)
    (cleared : ∀ i < 2 ^ B.n, B.residual (B.ccs j)
      (B.columns w (fun x => algebraMap (ZMod q) E (W x)) A) i = 0)
    (steps : List ((Fin (C.w + C.w) → ZMod q) × (Fin M → ZMod q))) (short : steps.length ≤ count)
    (held : ∀ t (h : t < steps.length), steps[t] =
      (fun a => W (cell t a), slotWit W (placeAt (C.w + C.w) block cell) t)) :
    ∀ e ∈ steps, C.toSystem.Sat e.1 e.2 := by
  intro e inside
  obtain ⟨t, h, rfl⟩ := List.getElem_of_mem inside
  rw [held t h]
  exact sat_routed host wide blocks cells W rows cleared t (h.trans_le short)

end Routed

/-! ## The degree -/

omit [NeZero q] in
/-- **The lane's rows have the degree of the CCS's longest term**, whatever the number of
slots: the index variables add nothing to it. -/
theorem poly_degree (C : FqCCS q (2 ^ n) M s) {members : ℕ} (j : Fin members) :
    (poly (E := E) C j).totalDegree ≤ C.longest :=
  (totalDegree_rename_le _ _).trans (C.termComb_degree _ C.length_le_longest)

section Degree

variable [Fintype E] [DecidableEq E] {k eqs : ℕ}

omit [Fintype E] [DecidableEq E] in
/-- **A batch whose members' polynomials have degree at most `d` has degree `d + 1`**: the
factor `eq(α, ·)` adds one. -/
theorem degree_of_members (B : DirectBatch E k eqs) {d : ℕ} (size : B.d = d + 1)
    (members : ∀ j, (B.lane j).totalDegree ≤ d ∧ (B.ccs j).totalDegree ≤ d) : B.Degree := by
  intro γ β
  unfold DirectBatch.combination
  rw [size]
  refine (totalDegree_mul _ _).trans ?_
  rw [totalDegree_X, add_comm]
  refine Nat.add_le_add_right (totalDegree_finsetSum_le fun i _ => ?_) 1
  refine (totalDegree_mul _ _).trans ?_
  rw [totalDegree_C, zero_add]
  refine (totalDegree_add _ _).trans (max_le ?_ ?_)
  · exact (totalDegree_rename_le _ _).trans (members i).1
  · refine (totalDegree_mul _ _).trans ?_
    rw [totalDegree_C, zero_add]
    exact (totalDegree_rename_le _ _).trans (members i).2

end Degree

end ProtogaLattice.Exec.IVC.DirectFresh.SharedLane
