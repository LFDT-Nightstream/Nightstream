import ProtogaLattice.Implementation.Circuits.Rows.Rows
import ProtogaLattice.Implementation.CCS.Computation.Poseidon2

/-!
# The bridge from a program's rows to v1's CCS

Decision records: `paper/decisions/DR-018-recursive-verifier.md`, item 3 and Phase 2, and
`paper/decisions/DR-032-superneo-gate.md`. A program's rows `a · b + s⁷ = c` become a CCS over
`ℤ_q` with four matrices and the terms `[(1, [0, 1]), (−1, [2]), (1, [3, 3, 3, 3, 3, 3, 3])]`,
SuperNeo's gate `a · b − c + s⁷` (`GatePolynomial.termData` at `2e4818e`), as Rust's `Row` row
kind has them.

* `Lin.toForm M f`: the form over `M` columns, with its constant on column `0` and each term on its
  column, a term past the last column dropping as `Form.unit` drops it. Through `Form` the cells come
  sorted by column with no zero coefficient, in `formCells`' order, as Rust's builder writes them
  and the pp digest hashes them (`crates/DESIGN.md`, "The data").
* `compile n M w rows`: row `j`'s `a`, `b`, `c` and `s` on row `j` of matrices `0`, `1`, `2` and
  `3` (`formRows`), and the state width `w`.
* `satC_compile_iff`: with `1` in column `0` and at most `n` rows, `z` satisfies the compiled CCS
  exactly when every row holds at `z` read as an assignment (`zAt z`, `0` past the last column).
* `linkedCCS n w rows` (DR-018, Phase 4c-iii): `2w` link rows, public column `1 + j` equal to column
  `1 + 2w + j`, then `rows` with every column moved up by `1 + 2w` (`Row.shift`). Its public
  columns' cells are the link rows' alone (`filter_formRows_eq_nil`), whatever `rows` is. The link
  rows read the columns below `1 + 4w` (`linkRows_dependsBelow`), and a row moved up by `off`
  reads `off` columns further (`Row.DependsBelow.shift`).
-/

namespace ProtogaLattice.Exec.Circuit

open Poseidon2 (Form formRows formCells zAt rowSum rowSum_formRows)

variable {q : ℕ} [NeZero q]

/-- The form over `M` columns: the constant on column `0`, each term on its column. -/
def Lin.toForm (M : ℕ) (f : Lin q) : Form q M :=
  Form.const M f.const + (f.terms.map fun t => Form.smul t.2 (Form.unit M t.1)).sum

variable {M : ℕ} (z : Fin M → Fin q)

theorem eval_sum_forms (L : List (Form q M)) : L.sum.eval z = (L.map (·.eval z)).sum := by
  induction L with
  | nil => exact Poseidon2.Form.eval_zero z
  | cons f L ih => rw [List.sum_cons, Poseidon2.Form.eval_add, ih, List.map_cons, List.sum_cons]

/-- With `1` in column `0`, the form over `M` columns has the value of `f` at `z` read as an
assignment. -/
theorem Lin.eval_toForm (hz : zAt z 0 = 1) (f : Lin q) : (f.toForm M).eval z = f.eval (zAt z) := by
  rw [Lin.toForm, Poseidon2.Form.eval_add, Poseidon2.Form.eval_const, hz, mul_one, eval_sum_forms,
    List.map_map, Lin.eval]
  congr 2
  exact List.map_congr_left fun t _ => by
    rw [Function.comp_apply, Poseidon2.Form.eval_smul, Poseidon2.Form.eval_unit]

/-- The CCS of the rows, with `n` rows, `M` columns and state width `w`: row `j`'s `a`, `b`, `c`
and `s` on row `j` of matrices `0`, `1`, `2` and `3`. -/
def compile (n M w : ℕ) (rows : List (Row q)) : FqCCS q n M 4 where
  mats := ![formRows 0 (rows.map fun r => r.a.toForm M), formRows 0 (rows.map fun r => r.b.toForm M),
    formRows 0 (rows.map fun r => r.c.toForm M), formRows 0 (rows.map fun r => r.s.toForm M)]
  terms := [(1, [0, 1]), (-1, [2]), (1, [3, 3, 3, 3, 3, 3, 3])]
  w := w

variable {n : ℕ} (w : ℕ) (rows : List (Row q))

open Fin.CommRing in
/-- Row `i` of the compiled CCS is `A_i(z) B_i(z) − C_i(z) + S_i(z)⁷`, with the forms of row `i`,
or `0` past the last row. -/
theorem rowValC_compile (i : Fin n) :
    (compile n M w rows).rowValC z i =
      ((rows.map fun (r : Row q) => r.a.toForm M).getD i.val 0).eval z *
          ((rows.map fun (r : Row q) => r.b.toForm M).getD i.val 0).eval z -
        ((rows.map fun (r : Row q) => r.c.toForm M).getD i.val 0).eval z +
      ((rows.map fun (r : Row q) => r.s.toForm M).getD i.val 0).eval z ^ 7 := by
  have h : ∀ l : Fin 4, (compile n M w rows).mulVecC l z i =
      rowSum z i ((compile n M w rows).mats l) := fun _ => rfl
  have hterms : (compile n M w rows).terms =
      [(1, [0, 1]), (-1, [2]), (1, [3, 3, 3, 3, 3, 3, 3])] := rfl
  have hmats : (compile n M w rows).mats = ![formRows 0 (rows.map fun r => r.a.toForm M),
      formRows 0 (rows.map fun r => r.b.toForm M), formRows 0 (rows.map fun r => r.c.toForm M),
      formRows 0 (rows.map fun r => r.s.toForm M)] := rfl
  rw [FqCCS.rowValC, hterms]
  simp only [List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, List.sum_cons,
    List.sum_nil, one_mul, mul_one, add_zero, neg_one_mul, h, hmats, Matrix.cons_val_zero,
    Matrix.cons_val_one, Matrix.cons_val_two, Matrix.cons_val_three, rowSum_formRows,
    Matrix.head_cons, Matrix.tail_cons, Nat.zero_le, ite_true, Nat.sub_zero]
  ring

open Fin.CommRing in
/-- The bridge: with `1` in column `0` and at most `n` rows, `z` satisfies the compiled CCS exactly
when every row holds at `z` read as an assignment. -/
theorem satC_compile_iff (hz : zAt z 0 = 1) (hn : rows.length ≤ n) :
    (compile n M w rows).satC z = true ↔ RowsHold (zAt z) rows := by
  have hrow : ∀ i : Fin n, (compile n M w rows).rowValC z i = 0 ↔
      ∀ h : i.val < rows.length, (rows[i.val]'h).Holds (zAt z) := by
    intro i
    rw [rowValC_compile]
    by_cases hi : i.val < rows.length
    · have hg : ∀ sel : Row q → Lin q,
          ((rows.map fun r => (sel r).toForm M).getD i.val 0).eval z = (sel rows[i.val]).eval (zAt z) :=
        fun sel => by rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_eq_getElem hi,
          Option.map_some, Option.getD_some, Lin.eval_toForm z hz]
      rw [hg Row.a, hg Row.b, hg Row.c, hg Row.s, sub_add_eq_add_sub, sub_eq_zero, ← Row.Holds]
      exact ⟨fun h _ => h, fun h => h hi⟩
    · have hg : ∀ sel : Row q → Lin q, ((rows.map fun r => (sel r).toForm M).getD i.val 0).eval z = 0 :=
        fun sel => by rw [List.getD_eq_getElem?_getD, List.getElem?_map,
          List.getElem?_eq_none (by omega), Option.map_none, Option.getD_none,
          Poseidon2.Form.eval_zero]
      rw [hg Row.a, hg Row.b, hg Row.c, hg Row.s, mul_zero, sub_zero,
        zero_pow (by norm_num), add_zero]
      exact ⟨fun _ h => absurd h hi, fun _ => rfl⟩
  simp only [FqCCS.satC, List.all_eq_true, List.mem_finRange, true_implies, decide_eq_true_eq, hrow]
  constructor
  · intro h r hr
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hr
    exact h ⟨i, lt_of_lt_of_le hi hn⟩ hi
  · intro h i hi
    exact h _ (List.getElem_mem hi)

/-! ## Rows past the public columns -/

/-- `f` with every column moved up by `off`. -/
def Lin.shift (off : ℕ) (f : Lin q) : Lin q :=
  ⟨f.const, f.terms.map fun t => (t.1 + off, t.2)⟩

theorem Lin.eval_shift (off : ℕ) (f : Lin q) (env : Env q) :
    (f.shift off).eval env = f.eval fun c => env (c + off) := by
  simp only [Lin.shift, Lin.eval, List.map_map]
  rfl

/-- `r` with every column moved up by `off`. -/
def Row.shift (off : ℕ) (r : Row q) : Row q :=
  ⟨r.a.shift off, r.b.shift off, r.c.shift off, r.s.shift off⟩

theorem rowsHold_shift (off : ℕ) (env : Env q) (rows : List (Row q)) :
    RowsHold env (rows.map (Row.shift off)) ↔ RowsHold (fun c => env (c + off)) rows := by
  simp only [RowsHold, List.mem_map, forall_exists_index, and_imp, forall_apply_eq_imp_iff₂]
  exact forall₂_congr fun r _ => Row.holds_congr (Lin.eval_shift ..) (Lin.eval_shift ..)
    (Lin.eval_shift ..) (Lin.eval_shift ..)

attribute [local semireducible] Row.DependsBelow in
theorem Row.DependsBelow.shift {r : Row q} {n : ℕ} (off : ℕ) (hr : r.DependsBelow n) :
    (r.shift off).DependsBelow (n + off) := by
  have hl : ∀ f : Lin q, f.DependsBelow n → (f.shift off).DependsBelow (n + off) :=
    fun f hf env env' h => by
      rw [Lin.eval_shift, Lin.eval_shift]
      exact hf _ _ fun i hi => h (i + off) (by omega)
  exact ⟨hl _ hr.1, hl _ hr.2.1, hl _ hr.2.2.1, hl _ hr.2.2.2⟩

/-- Public column `1 + j` equals column `1 + 2w + j`, for `j < 2w`. -/
def linkRows (w : ℕ) : List (Row q) :=
  (List.range (w + w)).map fun j => Row.equal (Lin.var (1 + j)) (Lin.var (1 + w + w + j))

/-- The link rows, then `rows` on the columns from `1 + 2w` on, on `n` rows and `M` columns, `n`
of them unless given. -/
def linkedCCS (n w : ℕ) (rows : List (Row q)) (M : ℕ := n) : FqCCS q n M 4 :=
  compile n M w (linkRows w ++ rows.map (Row.shift (1 + w + w)))

theorem rowsHold_linkRows (env : Env q) (w : ℕ) :
    RowsHold env (linkRows w) ↔ ∀ j < w + w, env (1 + j) = env (1 + w + w + j) := by
  simp only [RowsHold, linkRows, List.mem_map, List.mem_range, forall_exists_index, and_imp,
    forall_apply_eq_imp_iff₂, Row.equal_holds, Lin.eval_var]

theorem linkRows_dependsBelow (w : ℕ) :
    ∀ r ∈ (linkRows w : List (Row q)), r.DependsBelow (1 + w + w + w + w) := by
  intro r hr
  simp only [linkRows, List.mem_map, List.mem_range] at hr
  obtain ⟨j, hj, rfl⟩ := hr
  exact Row.equal_dependsBelow (Lin.dependsBelow_var (by omega)) (Lin.dependsBelow_var (by omega))

/-- With `1` in column `0` and at most `n` rows, `z` satisfies the linked CCS exactly when the
public columns equal their links and `rows` hold on the columns from `1 + 2w`. -/
theorem satC_linkedCCS_iff {n M : ℕ} (z : Fin M → Fin q) (hz : zAt z 0 = 1) (w : ℕ)
    (rows : List (Row q)) (hn : w + w + rows.length ≤ n) :
    (linkedCCS n w rows M).satC z = true ↔ (∀ j < w + w, zAt z (1 + j) = zAt z (1 + w + w + j)) ∧
      RowsHold (fun c => zAt z (c + (1 + w + w))) rows := by
  rw [linkedCCS, satC_compile_iff z w _ hz (by simp [linkRows]; omega), rowsHold_append,
    rowsHold_linkRows, rowsHold_shift]

omit [NeZero q] in
theorem _root_.ProtogaLattice.Exec.Poseidon2.Form.coeff_add {M : ℕ} (f g : Form q M) (c : Fin M) :
    (f + g).coeffs[c] = f.coeffs[c] + g.coeffs[c] :=
  Vector.getElem_zipWith ..

omit [NeZero q] in
theorem _root_.ProtogaLattice.Exec.Poseidon2.Form.coeff_smul {M : ℕ} (a : Fin q) (f : Form q M)
    (c : Fin M) : (Form.smul a f).coeffs[c] = a * f.coeffs[c] :=
  Vector.getElem_map ..

theorem _root_.ProtogaLattice.Exec.Poseidon2.Form.coeff_unit {M : ℕ} (d : ℕ) (c : Fin M) :
    (Form.unit M d : Form q M).coeffs[c] = if c.val = d then 1 else 0 :=
  Vector.getElem_ofFn ..

theorem _root_.ProtogaLattice.Exec.Poseidon2.Form.coeff_zero {M : ℕ} (c : Fin M) :
    (0 : Form q M).coeffs[c] = 0 :=
  Vector.getElem_replicate ..

theorem _root_.ProtogaLattice.Exec.Poseidon2.Form.coeff_sum {M : ℕ} (L : List (Form q M))
    (c : Fin M) : L.sum.coeffs[c] = (L.map fun f => f.coeffs[c]).sum := by
  induction L with
  | nil => exact Poseidon2.Form.coeff_zero c
  | cons f L ih => rw [List.sum_cons, Poseidon2.Form.coeff_add, ih, List.map_cons, List.sum_cons]

/-- A form moved past column `off` has no coefficient on the columns `1, …, off − 1`. -/
theorem coeff_toForm_shift (M off : ℕ) (f : Lin q) (c : Fin M) (h0 : c.val ≠ 0) (hc : c.val < off) :
    ((f.shift off).toForm M).coeffs[c] = 0 := by
  rw [Lin.toForm, Poseidon2.Form.coeff_add, Form.const, Poseidon2.Form.coeff_smul,
    Poseidon2.Form.coeff_unit, ite_eq_right h0, mul_zero, zero_add, Poseidon2.Form.coeff_sum,
    List.map_map]
  refine List.sum_eq_zero fun x hx => ?_
  obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hx
  simp only [Lin.shift, List.mem_map] at ht
  obtain ⟨t', _, rfl⟩ := ht
  simp only [Function.comp_apply, Poseidon2.Form.coeff_smul, Poseidon2.Form.coeff_unit]
  rw [ite_eq_right (by omega), mul_zero]

theorem formRows_append {n M : ℕ} (k : ℕ) (A B : List (Form q M)) :
    (formRows k (A ++ B) : List (FqCell q n M)) = formRows k A ++ formRows (k + A.length) B := by
  simp only [formRows, List.zipIdx_append, List.flatMap_append]

/-- No cell of `f` lies on a column where its coefficient is `0`. -/
theorem filter_formCells_eq_nil {n M : ℕ} (j : Fin n) (f : Form q M) (P : Fin M → Bool)
    (h : ∀ c, P c = true → f.coeffs[c] = 0) : (formCells j f).filter (fun x => P x.col) = [] := by
  refine List.filter_eq_nil_iff.mpr fun x hx => ?_
  simp only [Poseidon2.formCells, List.mem_filterMap, List.mem_finRange, true_and] at hx
  obtain ⟨c, hc⟩ := hx
  by_cases h0 : f.coeffs[c] = 0
  · rw [ite_eq_left h0] at hc
    exact absurd hc (by simp)
  · rw [ite_eq_right h0, Option.some.injEq] at hc
    subst hc
    intro hP
    exact h0 (h c hP)

theorem filter_formRows_eq_nil {n M : ℕ} (k : ℕ) (L : List (Form q M)) (P : Fin M → Bool)
    (h : ∀ f ∈ L, ∀ c, P c = true → f.coeffs[c] = 0) :
    (formRows k L : List (FqCell q n M)).filter (fun x => P x.col) = [] := by
  simp only [formRows, List.filter_flatMap]
  refine List.flatMap_eq_nil_iff.mpr fun p hp => ?_
  split
  · exact filter_formCells_eq_nil _ _ _ (h p.1 (List.fst_mem_of_mem_zipIdx hp))
  · rfl

end ProtogaLattice.Exec.Circuit
