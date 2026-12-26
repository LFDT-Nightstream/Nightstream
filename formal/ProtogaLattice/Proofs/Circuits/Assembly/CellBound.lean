import ProtogaLattice.Implementation.Circuits.Rows.Cells
import ProtogaLattice.Implementation.Circuits.Assembly.Block
import ProtogaLattice.Foundations.Ring.Rq.Setup

/-!
# A compiled CCS's words from the terms of its rows

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R). The
parameter digest absorbs a constraint system as words (`ccsWords`), three for each nonzero cell
of its four matrices. A form puts at most one cell on column `0` and one on each column of its
terms (`Lin.cells`), so the words of a compiled CCS are bounded by the terms that its rows are
written with, whatever the number of columns.

* `Lin.cellBound`, `Row.cellBound`, `cellBound`: a form's terms and one for its constant, a
  row's four forms, and a list of rows.
* `Lin.length_cells_le`, `length_linRows_le`: a form's cells and a matrix's.
* `length_ccsWords_compile_le`: **the words of `compile n M w rows` are at most
  `26 + 3 * cellBound rows`**.
* `cellBound_linkRows`, `cellBound_map_shift`, `length_ccsWords_linkedCCS_le`: with the link
  rows, at most `26 + 3 * (6 * (w + w) + cellBound rows)`.
* `cellBound_assemble_le`: a block placed after a circuit's rows adds at most its own bound.
-/

namespace ProtogaLattice.Exec.Circuit

open Poseidon2 (formRows)

variable {q : ℕ} [NeZero q]

/-- A bound on the cells of a row that holds `f`: its terms, and one for its constant. -/
def Lin.cellBound (f : Lin q) : ℕ :=
  f.terms.length + 1

/-- A bound on the cells that `r` puts in the four matrices. -/
def Row.cellBound (r : Row q) : ℕ :=
  r.a.cellBound + r.b.cellBound + r.c.cellBound + r.s.cellBound

/-- A bound on the cells that `rows` put in the four matrices. -/
def cellBound (rows : List (Row q)) : ℕ :=
  (rows.map Row.cellBound).sum

omit [NeZero q] in
theorem Lin.length_cols_le (M : ℕ) (f : Lin q) : (f.cols M).length ≤ f.cellBound := by
  refine (List.length_filterMap_le _ _).trans ?_
  rw [List.length_mergeSort]
  refine (List.dedup_sublist _).length_le.trans ?_
  rw [List.length_cons, List.length_map, Lin.cellBound]

theorem Lin.length_cells_le {n M : ℕ} (j : Fin n) (f : Lin q) :
    (f.cells (M := M) j).length ≤ f.cellBound :=
  (List.length_filterMap_le _ _).trans (f.length_cols_le M)

theorem length_linRows_le {n M : ℕ} (k : ℕ) (L : List (Lin q)) :
    (linRows k L : List (FqCell q n M)).length ≤ (L.map Lin.cellBound).sum := by
  induction L generalizing k with
  | nil => simp [linRows]
  | cons f L ih =>
    have h := ih (k + 1)
    simp only [linRows, List.zipIdx_cons, List.flatMap_cons, List.length_append, List.map_cons,
      List.sum_cons] at h ⊢
    refine Nat.add_le_add ?_ h
    split_ifs
    · exact f.length_cells_le _
    · exact Nat.zero_le _

omit [NeZero q] in
theorem sum_cellBound_forms (rows : List (Row q)) :
    ((rows.map (·.a)).map Lin.cellBound).sum + ((rows.map (·.b)).map Lin.cellBound).sum +
      ((rows.map (·.c)).map Lin.cellBound).sum + ((rows.map (·.s)).map Lin.cellBound).sum =
      cellBound rows := by
  induction rows with
  | nil => rfl
  | cons r rows ih =>
    simp only [cellBound, List.map_cons, List.sum_cons, Row.cellBound] at ih ⊢
    omega

/-- **The words of a compiled CCS are at most 26 and three for each term of its rows, with one
term for each form's constant.** -/
theorem length_ccsWords_compile_le (n M w : ℕ) (rows : List (Row q)) :
    (ccsWords (compile n M w rows)).length ≤ 26 + 3 * cellBound rows := by
  have ha := length_linRows_le (n := n) (M := M) 0 (rows.map (·.a))
  have hb := length_linRows_le (n := n) (M := M) 0 (rows.map (·.b))
  have hc := length_linRows_le (n := n) (M := M) 0 (rows.map (·.c))
  have hs := length_linRows_le (n := n) (M := M) 0 (rows.map (·.s))
  have hsum := sum_cellBound_forms rows
  have hcell : ∀ L : List (FqCell q n M),
      (L.flatMap fun c => [c.row.val, c.col.val, c.val.val]).length = 3 * L.length := fun L => by
    induction L with
    | nil => rfl
    | cons c L ih => rw [List.flatMap_cons, List.length_append, ih, List.length_cons]; simp; omega
  rw [compile_eq]
  by_cases hw : w = 0 <;>
    simp only [ccsWords, compileCells, List.length_append, List.length_cons, List.length_nil,
      List.flatMap_cons, List.flatMap_nil, List.finRange_succ, List.finRange_zero,
      List.map_cons, List.map_nil, hcell, Matrix.cons_val_zero, Matrix.cons_val_succ, hw,
      ↓reduceIte] <;>
    omega

/-! ## The link rows and a block -/

omit [NeZero q] in
theorem cellBound_append (a b : List (Row q)) : cellBound (a ++ b) = cellBound a + cellBound b := by
  rw [cellBound, List.map_append, List.sum_append]
  rfl

theorem cellBound_linkRows (w : ℕ) : cellBound (linkRows w : List (Row q)) = 6 * (w + w) := by
  have h : ∀ j, (Row.equal (Lin.var (1 + j)) (Lin.var (1 + w + w + j)) : Row q).cellBound = 6 :=
    fun _ => rfl
  rw [cellBound, linkRows, List.map_map]
  simp only [Function.comp_def, h, List.map_const', List.sum_replicate, List.length_range,
    smul_eq_mul]
  omega

omit [NeZero q] in
theorem Row.cellBound_shift (off : ℕ) (r : Row q) : (r.shift off).cellBound = r.cellBound := by
  simp only [Row.cellBound, Row.shift, Lin.cellBound, Lin.shift, List.length_map]

omit [NeZero q] in
theorem cellBound_map_shift (off : ℕ) (rows : List (Row q)) :
    cellBound (rows.map (Row.shift off)) = cellBound rows := by
  rw [cellBound, List.map_map]
  exact congrArg List.sum (List.map_congr_left fun r _ => Row.cellBound_shift off r)

/-- **The words of a linked CCS are at most 26 and three for each term of its `2w` link rows and
of `rows`.** -/
theorem length_ccsWords_linkedCCS_le (n w : ℕ) (rows : List (Row q)) (M : ℕ) :
    (ccsWords (linkedCCS n w rows M)).length ≤ 26 + 3 * (6 * (w + w) + cellBound rows) := by
  have h := length_ccsWords_compile_le n M w (linkRows w ++ rows.map (Row.shift (1 + w + w)))
  rwa [cellBound_append, cellBound_linkRows, cellBound_map_shift] at h

theorem Lin.cellBound_place_le (n : ℕ) (col : ℕ → ℕ) (f : Lin q) :
    (f.place n col).cellBound ≤ f.cellBound := by
  simp only [Lin.cellBound, Lin.place, List.length_map]
  exact Nat.add_le_add_right (List.length_filter_le _ _) 1

theorem Row.cellBound_place_le (n : ℕ) (col : ℕ → ℕ) (r : Row q) :
    (r.place n col).cellBound ≤ r.cellBound :=
  Nat.add_le_add (Nat.add_le_add (Nat.add_le_add (r.a.cellBound_place_le n col)
    (r.b.cellBound_place_le n col)) (r.c.cellBound_place_le n col)) (r.s.cellBound_place_le n col)

/-- A block placed after a circuit's rows adds at most the bound of its own rows. -/
theorem cellBound_assemble_le {zw : ℕ} (fRows : List (Row q)) (zc ac : ℕ) (B : Block q zw) :
    cellBound (assemble fRows zc ac B) ≤ cellBound fRows + cellBound B.rows := by
  rw [assemble, cellBound_append]
  refine Nat.add_le_add_left ?_ _
  rw [cellBound, cellBound, List.map_map]
  exact List.sum_le_sum fun r _ => r.cellBound_place_le _ _

end ProtogaLattice.Exec.Circuit
