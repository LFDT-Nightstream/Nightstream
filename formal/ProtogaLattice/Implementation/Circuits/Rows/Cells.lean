import ProtogaLattice.Proofs.Circuits.Assembly.Bridge

/-!
# A compiled CCS's cells from the forms' own terms

Decision record: `paper/decisions/DR-018-recursive-verifier.md`, Phase 6b. `compile` writes each form
over `M` columns as a dense vector (`Lin.toForm`) and reads its nonzero coefficients off all `M`
columns (`formCells`). At `F'`'s `M = 2^18` that is 262,144 coefficients for each of about 570,000
forms, so the CCS, its `ccsWords` and `pp` cannot be computed that way. The cells depend only on the
form's own terms.

* `Lin.cols`: the columns where a form over `M` columns can be nonzero, column `0` and its terms'
  columns below `M`, in increasing order and without repeats.
* `Lin.coeffAt`: the form's coefficient on a column, its constant on column `0` plus its terms
  there (`coeff_toForm`).
* `Lin.cells`: the cells of a row holding the form, read off `Lin.cols` alone, the same as
  `formCells` on the dense form (`formCells_toForm`).
* `compileCells`: `compile` with every matrix from `Lin.cells`, the same CCS (`compile_eq`).
* `FqCCS.padCols`: a CCS on more columns, its rows, cells, terms and state width unchanged, the
  widening Rust's assembly applies to a package. Rows that depend only on the columns below `M`
  compile over more columns to that widening of their CCS over `M` (`compileCells_padCols`): a form
  has no coefficient past the columns it depends on (`Lin.coeffAt_eq_zero_of_dependsBelow`).
-/

namespace ProtogaLattice.Exec.Circuit

open Poseidon2 (Form formRows formCells)

variable {q : ℕ} [NeZero q]

namespace Lin

/-- The columns where `f` over `M` columns can be nonzero: `0` and its terms' columns below `M`,
in increasing order and without repeats. -/
def cols (M : ℕ) (f : Lin q) : List (Fin M) :=
  ((0 :: f.terms.map Prod.fst).dedup.mergeSort).filterMap fun c =>
    if h : c < M then some ⟨c, h⟩ else none

/-- `f`'s coefficient on column `c`: its constant on column `0`, plus its terms on `c`. -/
def coeffAt (f : Lin q) (c : ℕ) : Fin q :=
  (if c = 0 then f.const else 0) + ((f.terms.filter fun t => t.1 = c).map Prod.snd).sum

/-- The cells of row `j` holding `f` over `M` columns: its nonzero coefficients on `cols`. -/
def cells {n M : ℕ} (j : Fin n) (f : Lin q) : List (FqCell q n M) :=
  (f.cols M).filterMap fun c : Fin M =>
    if f.coeffAt c.val = 0 then none else some ⟨j, c, f.coeffAt c.val⟩

theorem sum_map_mul_ite (L : List (ℕ × Fin q)) (c : ℕ) :
    (L.map fun t => t.2 * if c = t.1 then 1 else 0).sum =
      ((L.filter fun t => t.1 = c).map Prod.snd).sum := by
  induction L with
  | nil => rfl
  | cons t L ih =>
    rw [List.map_cons, List.sum_cons, ih, List.filter_cons]
    by_cases h : t.1 = c
    · simp [h]
    · simp [h, Ne.symm h]

/-- The dense form's coefficient on column `c` is `coeffAt`. -/
theorem coeff_toForm {M : ℕ} (f : Lin q) (c : Fin M) :
    (f.toForm M).coeffs[c] = f.coeffAt c := by
  rw [toForm, Poseidon2.Form.coeff_add, Poseidon2.Form.const, Poseidon2.Form.coeff_smul,
    Poseidon2.Form.coeff_unit, Poseidon2.Form.coeff_sum, List.map_map, coeffAt, ← sum_map_mul_ite]
  congr 1
  · split_ifs <;> simp
  · congr 1
    refine List.map_congr_left fun t _ => ?_
    simp only [Function.comp_apply, Poseidon2.Form.coeff_smul, Poseidon2.Form.coeff_unit]

/-- Off `cols`, the coefficient is `0`. -/
theorem coeffAt_eq_zero {M : ℕ} (f : Lin q) (c : Fin M) (hc : c ∉ f.cols M) : f.coeffAt c.val = 0 := by
  have hmem : ∀ x (hM : x < M), x = 0 ∨ x ∈ f.terms.map Prod.fst → (⟨x, hM⟩ : Fin M) ∈ f.cols M :=
    fun x hM hx => by
      refine List.mem_filterMap.mpr ⟨x, ?_, by simp [hM]⟩
      rw [List.mem_mergeSort, List.mem_dedup, List.mem_cons]
      exact hx
  have h0 : c.val ≠ 0 := fun h => hc (by
    have := hmem c.val c.isLt (Or.inl h)
    simpa using this)
  have hterm : f.terms.filter (fun t => t.1 = c.val) = [] := by
    refine List.filter_eq_nil_iff.mpr fun t ht h => hc ?_
    have := hmem c.val c.isLt (Or.inr (List.mem_map.mpr ⟨t, ht, by simpa using h⟩))
    simpa using this
  simp [coeffAt, h0, hterm]

omit [NeZero q] in
theorem cols_sorted {M : ℕ} (f : Lin q) : (f.cols M).Pairwise (· ≤ ·) := by
  have hs := List.pairwise_mergeSort (le := fun a b : ℕ => decide (a ≤ b))
    (fun a b c hab hbc => by simp only [decide_eq_true_eq] at *; omega)
    (fun a b => by simp only [Bool.or_eq_true, decide_eq_true_eq]; omega)
    (0 :: f.terms.map Prod.fst).dedup
  refine List.Pairwise.filterMap _ (fun a b hab x hx y hy => ?_) hs
  simp only [decide_eq_true_eq] at hab
  split_ifs at hx hy with ha hb
  simp_all
  rw [← hx, ← hy]
  exact hab

omit [NeZero q] in
theorem cols_nodup {M : ℕ} (f : Lin q) : (f.cols M).Nodup := by
  have hn : ((0 :: f.terms.map Prod.fst).dedup.mergeSort).Nodup :=
    (List.mergeSort_perm _ _).nodup_iff.mpr (List.nodup_dedup _)
  refine hn.filterMap fun a a' b ha ha' => ?_
  split_ifs at ha ha' <;> simp_all
  rw [← ha] at ha'
  exact (congrArg Fin.val ha').symm

omit [NeZero q] in
theorem filter_finRange_cols {M : ℕ} (f : Lin q) :
    (List.finRange M).filter (· ∈ f.cols M) = f.cols M := by
  refine List.Perm.eq_of_pairwise' (((List.sortedLT_finRange M).pairwise.imp le_of_lt).filter _)
    (cols_sorted f) ?_
  refine (List.perm_ext_iff_of_nodup ((List.nodup_finRange M).filter _) (cols_nodup f)).mpr
    fun c => ?_
  simp [List.mem_filter, List.mem_finRange]

/-- A form that depends only on the columns below `M` has no coefficient on a column from `M` on,
but column `0`. -/
theorem coeffAt_eq_zero_of_dependsBelow {f : Lin q} {M c : ℕ} (hf : f.DependsBelow M) (hc : M ≤ c)
    (h0 : c ≠ 0) : f.coeffAt c = 0 := by
  have h := hf (fun i => if c = i then 1 else 0) (fun _ => 0) fun i hi => by
    rw [ite_eq_right (by omega)]
  simp only [eval, mul_zero, List.sum_map_zero, add_zero, sum_map_mul_ite, add_eq_left] at h
  rw [coeffAt, ite_eq_right h0, zero_add, h]

/-- Over `M' ≥ M` columns, a form that depends only on the columns below `M` has the same cells. -/
theorem cells_castLE {n M M' : ℕ} (h : M ≤ M') (hM : 0 < M) (j : Fin n) (f : Lin q)
    (hf : f.DependsBelow M) :
    f.cells (M := M') j = (f.cells (M := M) j).map fun c => ⟨c.row, Fin.castLE h c.col, c.val⟩ := by
  simp only [cells, cols, List.filterMap_filterMap, List.map_filterMap]
  refine List.filterMap_congr fun c _ => ?_
  by_cases hc : c < M
  · simp only [dite_eq_left (lt_of_lt_of_le hc h), dite_eq_left hc, Option.bind_some]
    split_ifs <;> rfl
  · rw [dite_eq_right hc, Option.bind_none, Option.map_none]
    split_ifs with hc'
    · have hz : f.coeffAt c = 0 :=
        coeffAt_eq_zero_of_dependsBelow hf (Nat.le_of_not_lt hc) (by omega)
      rw [Option.bind_some, ite_eq_left hz]
    · rfl

/-- The cells off `cols` are the dense form's cells. -/
theorem formCells_toForm {n M : ℕ} (j : Fin n) (f : Lin q) :
    formCells j (f.toForm M) = f.cells j := by
  have hg : ∀ c : Fin M, (if (f.toForm M).coeffs[c] = 0 then none
      else some (⟨j, c, (f.toForm M).coeffs[c]⟩ : FqCell q n M)) =
        if f.coeffAt c = 0 then none else some ⟨j, c, f.coeffAt c⟩ := fun c => by
    rw [coeff_toForm]
  rw [formCells, List.filterMap_congr fun c _ => hg c, cells, ← filter_finRange_cols f,
    List.filterMap_filter]
  refine List.filterMap_congr fun c _ => ?_
  by_cases hc : c ∈ f.cols M
  · simp [hc]
  · simp [hc, coeffAt_eq_zero f c hc]

end Lin

/-- The cells of the forms `L` on rows `k, k + 1, …`, from their own terms. -/
def linRows {n M : ℕ} (k : ℕ) (L : List (Lin q)) : List (FqCell q n M) :=
  (L.zipIdx k).flatMap fun (f, j) => if h : j < n then f.cells ⟨j, h⟩ else []

theorem linRows_castLE {n M M' : ℕ} (h : M ≤ M') (hM : 0 < M) (k : ℕ) (L : List (Lin q))
    (hL : ∀ f ∈ L, f.DependsBelow M) :
    (linRows k L : List (FqCell q n M')) =
      (linRows k L : List (FqCell q n M)).map fun c => ⟨c.row, Fin.castLE h c.col, c.val⟩ := by
  simp only [linRows, List.map_flatMap]
  refine List.flatMap_congr fun p hp => ?_
  split_ifs
  · exact Lin.cells_castLE h hM _ _ (hL p.1 (List.fst_mem_of_mem_zipIdx hp))
  · rfl

theorem formRows_toForm {n M : ℕ} (k : ℕ) (L : List (Lin q)) :
    (formRows k (L.map (·.toForm M)) : List (FqCell q n M)) = linRows k L := by
  induction L generalizing k with
  | nil => rfl
  | cons f L ih =>
    simp only [formRows, linRows, List.map_cons, List.zipIdx_cons, List.flatMap_cons] at ih ⊢
    rw [ih (k + 1)]
    congr 1
    split_ifs <;> simp [Lin.formCells_toForm]

/-- `compile` with every matrix read off the forms' own terms. -/
def compileCells (n M w : ℕ) (rows : List (Row q)) : FqCCS q n M 4 where
  mats := ![linRows 0 (rows.map (·.a)), linRows 0 (rows.map (·.b)), linRows 0 (rows.map (·.c)),
    linRows 0 (rows.map (·.s))]
  terms := [(1, [0, 1]), (-1, [2]), (1, [3, 3, 3, 3, 3, 3, 3])]
  w := w

/-- `compileCells` is `compile`. -/
theorem compile_eq (n M w : ℕ) (rows : List (Row q)) : compile n M w rows = compileCells n M w rows := by
  simp only [compile, compileCells, FqCCS.mk.injEq, and_true]
  funext l
  fin_cases l <;> simp [← formRows_toForm, List.map_map, Function.comp_def]

/-! ## More columns -/

/-- `cs` on `M' ≥ M` columns: the same rows, the same cells `(row, column, value)` in each matrix,
in order, the same terms and state width. Rust's assembly widens a package's CCS so. -/
def _root_.ProtogaLattice.Exec.FqCCS.padCols {n M s : ℕ} (cs : FqCCS q n M s) {M' : ℕ}
    (h : M ≤ M') : FqCCS q n M' s :=
  { cs with mats := fun l => (cs.mats l).map fun c => ⟨c.row, Fin.castLE h c.col, c.val⟩ }

attribute [local semireducible] Row.DependsBelow in
/-- Rows that depend only on the columns below `M` compile over `M' ≥ M` columns to their CCS over
`M` with its columns widened. -/
theorem compileCells_padCols {n M M' : ℕ} (h : M ≤ M') (hM : 0 < M) (w : ℕ) (rows : List (Row q))
    (hr : ∀ r ∈ rows, r.DependsBelow M) :
    compileCells n M' w rows = (compileCells n M w rows).padCols h := by
  have hsel : ∀ sel : Row q → Lin q, (∀ r ∈ rows, (sel r).DependsBelow M) →
      (linRows 0 (rows.map sel) : List (FqCell q n M')) =
        (linRows 0 (rows.map sel) : List (FqCell q n M)).map
          fun c => ⟨c.row, Fin.castLE h c.col, c.val⟩ := fun sel hs =>
    linRows_castLE h hM 0 _ fun f hf => by
      obtain ⟨r, hr', rfl⟩ := List.mem_map.mp hf
      exact hs r hr'
  simp only [compileCells, FqCCS.padCols, FqCCS.mk.injEq, and_true]
  funext l
  fin_cases l
  · exact hsel Row.a fun r h' => (hr r h').1
  · exact hsel Row.b fun r h' => (hr r h').2.1
  · exact hsel Row.c fun r h' => (hr r h').2.2.1
  · exact hsel Row.s fun r h' => (hr r h').2.2.2

end ProtogaLattice.Exec.Circuit
