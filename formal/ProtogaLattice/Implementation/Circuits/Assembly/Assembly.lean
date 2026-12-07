import ProtogaLattice.Implementation.Circuits.Assembly.Block
import ProtogaLattice.Implementation.Circuits.Rows.Cells

/-!
# Rust's assembly on cells

Decision record: `paper/decisions/DR-018-recursive-verifier.md`, Phase 9b. Rust's assembler takes
`F'` alone's CCS (`ccs.bin`) and an application's block as a `StepBuilder` CCS of rows `a · b + s⁷ = c`, and appends the
block's cells to each of `F'`'s matrices. This module defines that assembly on cells and proves it
is Lean's `assemble`, compiled, for every block whose cells meet the assembler's invariants and fit.

* `CellBlock`: a block as Rust's assembler takes it: its own column count `k`, its used rows, and
  each matrix's cells `(row, column, value)` on the block's local columns.
* `CellBlock.WellFormed`: the invariants Rust's assembler checks. In each matrix every cell comes
  before the next, by row and then by column, and every cell has a nonzero value, a column below
  `1 + 2zw + k` and a row below the used rows.
* `Block.ofCells`: the block of rows the cells define, one row per used row. Its rows hold exactly
  when the cells do (`Block.valid_ofCells`).
* `cellColumn`, `assembleCells`: where the assembly puts a block's local column among the CCS's
  columns, and the assembly: each matrix's cells, then the block's in order, cell `(r, c, v)` on
  row `fr + r` and column `cellColumn c` with value `v`.
* `assembleCells_linkedCCS`: for cells that meet the invariants and fit, the assembly of the
  linked CCS of `F'`'s rows is the linked CCS of `assemble` with the block the cells define.
-/

namespace ProtogaLattice.Exec.Circuit

variable {q : ℕ}

/-- A block as Rust's assembler takes it, from a `StepBuilder` CCS of rows `a · b + s⁷ = c`: its own column count `k`,
its used rows, and each matrix's cells `(row, column, value)` on the block's local columns. -/
structure CellBlock (q : ℕ) where
  k : ℕ
  used : ℕ
  mats : Fin 4 → List (ℕ × ℕ × Fin q)

namespace CellBlock

/-- Cell `a` comes before cell `b`: on an earlier row, or on the same row at an earlier column. -/
def Before (a b : ℕ × ℕ × Fin q) : Prop :=
  a.1 < b.1 ∨ a.1 = b.1 ∧ a.2.1 < b.2.1

instance : Trans (@Before q) (@Before q) (@Before q) :=
  ⟨fun hab hbc => by unfold Before at *; omega⟩

variable [NeZero q] (C : CellBlock q)

/-- The invariants Rust's assembler checks, for a state of `zw`: in each matrix every cell comes
before the next, so the cells are in row order with columns strictly increasing within a row, and
every cell has a nonzero value, a column below `1 + 2zw + k` and a row below the used rows. -/
def WellFormed (zw : ℕ) : Prop :=
  ∀ l, (C.mats l).IsChain Before ∧
    ∀ t ∈ C.mats l, t.2.2 ≠ 0 ∧ t.2.1 < 1 + zw + zw + C.k ∧ t.1 < C.used

/-- Matrix `l` on row `r` at `E`: the sum of `v · E c` over its cells `(r, c, v)`. -/
def rowValue (l : Fin 4) (r : ℕ) (E : Env q) : Fin q :=
  (((C.mats l).filter fun t => t.1 = r).map fun t => t.2.2 * E t.2.1).sum

/-- The cells hold at `E`: on every used row, matrix 0's value times matrix 1's, plus matrix 3's to
the seventh, is matrix 2's. -/
def Holds (E : Env q) : Prop :=
  ∀ r < C.used, C.rowValue 0 r E * C.rowValue 1 r E + C.rowValue 3 r E ^ 7 = C.rowValue 2 r E

/-- Matrix `l`'s form on row `r`: its cells there, as terms on the local columns. -/
def lin (l : Fin 4) (r : ℕ) : Lin q :=
  ⟨0, ((C.mats l).filter fun t => t.1 = r).map fun t => (t.2.1, t.2.2)⟩

theorem eval_lin (l : Fin 4) (r : ℕ) (E : Env q) : (C.lin l r).eval E = C.rowValue l r E := by
  simp only [lin, Lin.eval, rowValue, List.map_map, zero_add]
  rfl

end CellBlock

variable [NeZero q]

/-- The block of rows that the cells define: their `k` own columns, and on each used row `r` the row
of matrices 0, 1, 2 and 3's forms there. -/
def Block.ofCells {zw : ℕ} (C : CellBlock q) : Block q zw :=
  ⟨C.k, (List.range C.used).map fun r => ⟨C.lin 0 r, C.lin 1 r, C.lin 2 r, C.lin 3 r⟩⟩

/-- A witness is valid for the block the cells define exactly when the cells hold at the local
assignment `(1, z, ω)`. -/
theorem Block.valid_ofCells {zw : ℕ} (C : CellBlock q) (z : Fin zw → Fin q)
    (ω : Fin (zw + (Block.ofCells C : Block q zw).k) → Fin q) :
    (Block.ofCells C : Block q zw).valid z ω ↔ C.Holds ((Block.ofCells C : Block q zw).env z ω) := by
  have hrows : (Block.ofCells C : Block q zw).rows =
      (List.range C.used).map fun r => ⟨C.lin 0 r, C.lin 1 r, C.lin 2 r, C.lin 3 r⟩ := rfl
  simp only [Block.valid, RowsHold, hrows, CellBlock.Holds, List.mem_map, List.mem_range,
    forall_exists_index, and_imp, forall_apply_eq_imp_iff₂, Row.Holds, CellBlock.eval_lin]

/-- Where the assembly puts a block's local column `c` among the CCS's columns, for a state of
`zw`: `0` on the constant, `1, …, 2zw` from `zc` (`z_i`, then `z_{i+1}`), and the block's own
columns from `fc`. -/
def cellColumn (zw zc fc c : ℕ) : ℕ :=
  if c = 0 then 0 else if c ≤ zw + zw then zc + (c - 1) else fc + (c - (1 + zw + zw))

/-- A block's cell `(r, c, v)` on row `fr + r` and column `cellColumn c` of a CCS of `n` rows and
`M` columns, if both are inside it. -/
def placeCell {n M : ℕ} (zw zc fr fc : ℕ) (t : ℕ × ℕ × Fin q) : Option (FqCell q n M) :=
  if h : fr + t.1 < n ∧ cellColumn zw zc fc t.2.1 < M then some ⟨⟨_, h.1⟩, ⟨_, h.2⟩, t.2.2⟩
  else none

/-- Rust's assembly: in each matrix, `cs`'s cells, then the block's cells in order, each on row
`fr + r` and column `cellColumn c`; the size, the terms and the state width are `cs`'s. -/
def assembleCells {n M : ℕ} (zw zc fr fc : ℕ) (cs : FqCCS q n M 4) (C : CellBlock q) :
    FqCCS q n M 4 :=
  { cs with mats := fun l => cs.mats l ++ (C.mats l).filterMap (placeCell zw zc fr fc) }

/-! ## Sorted lists -/

/-- In a list ordered by `key`, whose keys are at least `s`, the elements of key `s` come first. -/
theorem filter_key_append {α : Type} (key : α → ℕ) (s : ℕ) :
    ∀ (L : List α), L.Pairwise (fun a b => key a ≤ key b) → (∀ a ∈ L, s ≤ key a) →
      L.filter (fun a => key a = s) ++ L.filter (fun a => key a ≠ s) = L
  | [], _, _ => rfl
  | a :: L, hp, hs => by
    rw [List.pairwise_cons] at hp
    have ih := filter_key_append key s L hp.2 fun b hb => hs b (List.mem_cons_of_mem a hb)
    by_cases ha : key a = s
    · simp only [List.filter_cons, ha, decide_true, ↓reduceIte, ne_eq, not_true_eq_false,
        decide_false, Bool.false_eq_true, List.cons_append, ih]
    · have hlt : s < key a := lt_of_le_of_ne (hs a (List.mem_cons_self ..)) (Ne.symm ha)
      have hnil : L.filter (fun b => key b = s) = [] :=
        List.filter_eq_nil_iff.mpr fun b hb => by have := hp.1 b hb; simp only [decide_eq_true_eq]; omega
      have hall : L.filter (fun b => key b ≠ s) = L :=
        List.filter_eq_self.mpr fun b hb => by have := hp.1 b hb; simp only [decide_eq_true_eq]; omega
      simp only [List.filter_cons, ha, decide_false, Bool.false_eq_true, ↓reduceIte, ne_eq,
        not_false_eq_true, decide_true, hnil, hall, List.nil_append]

/-- A list ordered by `key`, with keys in `[s, s + u)`, is its elements of key `s`, then `s + 1`,
and so on. -/
theorem flatMap_range'_filter {α : Type} (key : α → ℕ) :
    ∀ (u s : ℕ) (L : List α), L.Pairwise (fun a b => key a ≤ key b) →
      (∀ a ∈ L, s ≤ key a ∧ key a < s + u) →
      (List.range' s u).flatMap (fun r => L.filter fun a => key a = r) = L
  | 0, s, L, _, hk => by
    rw [List.range'_zero, List.flatMap_nil]
    exact (List.eq_nil_iff_forall_not_mem.mpr fun a ha => by have := hk a ha; omega).symm
  | u + 1, s, L, hp, hk => by
    rw [List.range'_succ, List.flatMap_cons]
    have hrest : (List.range' (s + 1) u).flatMap (fun r => L.filter fun a => key a = r) =
        (List.range' (s + 1) u).flatMap
          (fun r => (L.filter fun a => key a ≠ s).filter fun a => key a = r) := by
      refine List.flatMap_congr fun r hr => ?_
      rw [List.mem_range'_1] at hr
      rw [List.filter_filter]
      refine List.filter_congr fun a _ => ?_
      by_cases h : key a = r
      · have hrs : r ≠ s := by omega
        simp [h, hrs]
      · simp [h]
    rw [hrest, flatMap_range'_filter key u (s + 1) _ (hp.sublist (List.filter_sublist))
      fun a ha => by
        rw [List.mem_filter, decide_eq_true_eq] at ha
        have := hk a ha.1
        omega]
    exact filter_key_append key s L hp fun a ha => (hk a ha).1

/-! ## A form's cells -/

/-- `ts` has no two terms on one column, one of them on `t`'s: `t` is its only term there. -/
theorem filter_fst_eq {α : Type} :
    ∀ (ts : List (ℕ × α)), ts.Pairwise (fun s t => s.1 < t.1) → ∀ t ∈ ts,
      ts.filter (fun s => s.1 = t.1) = [t]
  | [], _, _, ht => absurd ht List.not_mem_nil
  | s :: ts, hp, t, ht => by
    rw [List.pairwise_cons] at hp
    rcases List.mem_cons.mp ht with rfl | ht
    · rw [List.filter_cons, ite_eq_left (decide_eq_true rfl), List.filter_eq_nil_iff.mpr fun b hb => by
        have := hp.1 b hb; simp only [decide_eq_true_eq]; omega]
    · have := hp.1 t ht
      rw [List.filter_cons, ite_eq_right (by simp only [decide_eq_true_eq]; omega),
        filter_fst_eq ts hp.2 t ht]

/-- The cells of a form whose terms are on increasing columns, from `1` on, with nonzero values:
its constant on column `0` if it is nonzero, then each term on its own column, inside `M`. -/
theorem Lin.cells_sorted {n M : ℕ} (j : Fin n) (a : Fin q) (ts : List (ℕ × Fin q)) (hM : 0 < M)
    (hs : ts.Pairwise fun s t => s.1 < t.1) (ht : ∀ t ∈ ts, 0 < t.1 ∧ t.2 ≠ 0) :
    (⟨a, ts⟩ : Lin q).cells j = (if a = 0 then [] else [⟨j, ⟨0, hM⟩, a⟩]) ++
      ts.filterMap fun t => if h : t.1 < M then some ⟨j, ⟨t.1, h⟩, t.2⟩ else none := by
  have hp : (0 :: ts.map Prod.fst).Pairwise (· < ·) := by
    refine List.pairwise_cons.mpr ⟨fun c hc => ?_, List.pairwise_map.mpr hs⟩
    obtain ⟨t, htm, rfl⟩ := List.mem_map.mp hc
    exact (ht t htm).1
  have hcols : (⟨a, ts⟩ : Lin q).cols M =
      ⟨0, hM⟩ :: (ts.map Prod.fst).filterMap fun c => if h : c < M then some ⟨c, h⟩ else none := by
    simp only [Lin.cols]
    rw [List.Nodup.dedup (hp.imp ne_of_lt),
      List.mergeSort_of_pairwise (hp.imp fun h => decide_eq_true h.le), List.filterMap_cons,
      dite_eq_left hM]
  have h0 : (⟨a, ts⟩ : Lin q).coeffAt 0 = a := by
    simp only [Lin.coeffAt, ite_true]
    rw [List.filter_eq_nil_iff.mpr fun t htm => by
      have := (ht t htm).1; simp only [decide_eq_true_eq]; omega]
    simp
  have hc : ∀ t ∈ ts, (⟨a, ts⟩ : Lin q).coeffAt t.1 = t.2 := fun t htm => by
    simp only [Lin.coeffAt, ite_eq_right (show t.1 ≠ 0 by have := (ht t htm).1; omega), zero_add]
    rw [filter_fst_eq ts hs t htm]
    simp
  have hrest : ((ts.map Prod.fst).filterMap fun c => if h : c < M then some ⟨c, h⟩ else none).filterMap
      (fun c : Fin M => if (⟨a, ts⟩ : Lin q).coeffAt c.val = 0 then none
        else some (⟨j, c, (⟨a, ts⟩ : Lin q).coeffAt c.val⟩ : FqCell q n M)) =
      ts.filterMap fun t => if h : t.1 < M then some ⟨j, ⟨t.1, h⟩, t.2⟩ else none := by
    rw [List.filterMap_map, List.filterMap_filterMap]
    refine List.filterMap_congr fun t htm => ?_
    by_cases h : t.1 < M
    · simp only [Function.comp_apply, dite_eq_left h, Option.bind_some, hc t htm,
        ite_eq_right (ht t htm).2]
    · simp only [Function.comp_apply, dite_eq_right h, Option.bind_none]
  rw [Lin.cells, hcols, List.filterMap_cons, h0, hrest]
  by_cases ha : a = 0 <;> simp [ha]

/-! ## The assembly on cells is `assemble` -/

theorem linRows_append {n M : ℕ} (k : ℕ) (A B : List (Lin q)) :
    (linRows k (A ++ B) : List (FqCell q n M)) = linRows k A ++ linRows (k + A.length) B := by
  simp only [linRows, List.zipIdx_append, List.flatMap_append]

theorem linRows_map_range {n M : ℕ} (k : ℕ) (g : ℕ → Lin q) :
    ∀ u, (linRows k ((List.range u).map g) : List (FqCell q n M)) =
      (List.range u).flatMap fun r => if h : k + r < n then (g r).cells ⟨k + r, h⟩ else []
  | 0 => rfl
  | u + 1 => by
    rw [List.range_succ, List.map_append, linRows_append, linRows_map_range k g u, List.flatMap_append,
      List.length_map, List.length_range]
    simp [linRows]

/-- `blockColumn` is increasing on the local columns from `1`, when `z_i` and `z_{i+1}` end before
the block's own columns. -/
theorem blockColumn_lt {zw zc ac c c' : ℕ} (hz : zc + zw + zw ≤ ac) (hc : 0 < c) (hcc : c < c') :
    blockColumn zw zc ac c < blockColumn zw zc ac c' := by
  unfold blockColumn
  split_ifs <;> omega

theorem cellColumn_eq {zw zc ac c : ℕ} (hc : c ≠ 0) :
    cellColumn zw (1 + 4 + 4 + zc) (1 + 4 + 4 + ac) c = blockColumn zw zc ac c + (1 + 4 + 4) := by
  unfold cellColumn blockColumn
  split_ifs <;> omega

section Assemble

variable {n M : ℕ} (fRows : List (Row q)) (zw zc ac : ℕ) (C : CellBlock q)

/-- A used row's cells in one matrix, through `assemble` and the link rows' shift, are its cells
placed by `placeCell`, when they meet the invariants and fit. -/
theorem cells_placedRow (hC : C.WellFormed zw) (hz : zc + zw + zw ≤ ac) (hK : 1 + 4 + 4 + ac + C.k ≤ M)
    (l : Fin 4) (r : ℕ) (j : Fin n) (hj : j.val = 4 + 4 + fRows.length + r) :
    (((C.lin l r).place (Block.ofCells C : Block q zw).width (blockColumn zw zc ac)).shift
        (1 + 4 + 4)).cells (M := M) j =
      ((C.mats l).filter fun t => t.1 = r).filterMap
        (placeCell zw (1 + 4 + 4 + zc) (4 + 4 + fRows.length) (1 + 4 + 4 + ac)) := by
  have hw : (Block.ofCells C : Block q zw).width = 1 + zw + zw + C.k := rfl
  obtain ⟨hchain, hcell⟩ := hC l
  have hpw := hchain.pairwise
  set R := (C.mats l).filter fun t => t.1 = r
  have hRsub : R.Sublist (C.mats l) := List.filter_sublist
  have hRrow : ∀ t ∈ R, t.1 = r := fun t ht => by
    simpa using (List.mem_filter.mp ht).2
  have hRcell : ∀ t ∈ R, t.2.2 ≠ 0 ∧ t.2.1 < 1 + zw + zw + C.k ∧ t.1 < C.used :=
    fun t ht => hcell t (hRsub.subset ht)
  have hRsort : R.Pairwise fun s t => s.2.1 < t.2.1 := by
    refine (hpw.sublist hRsub).imp_of_mem fun {s t} hs ht hst => ?_
    have := hRrow s hs
    have := hRrow t ht
    unfold CellBlock.Before at hst
    omega
  set Z := R.filter fun t => t.2.1 = 0
  set P := R.filter fun t => t.2.1 ≠ 0
  have hZP : Z ++ P = R :=
    filter_key_append (fun t => t.2.1) 0 R (hRsort.imp le_of_lt) fun _ _ => Nat.zero_le _
  have hZsort : Z.Pairwise fun s t => s.2.1 < t.2.1 := hRsort.sublist List.filter_sublist
  have hZ0 : ∀ t ∈ Z, t.2.1 = 0 := fun t ht => by simpa using (List.mem_filter.mp ht).2
  have hZ : Z = [] ∨ ∃ t, Z = [t] := by
    rcases hZl : Z with _ | ⟨t, _ | ⟨t', Z'⟩⟩
    · exact Or.inl rfl
    · exact Or.inr ⟨t, rfl⟩
    · rw [hZl] at hZsort hZ0
      have h1 := hZ0 t (by simp)
      have h2 := hZ0 t' (by simp)
      have := List.rel_of_pairwise_cons hZsort (List.mem_cons_self ..)
      omega
  have hn0 : 0 < M := by omega
  have hjn := j.isLt
  have hcell_eq : ∀ t ∈ R, ∀ (hrow : 4 + 4 + fRows.length + t.1 < n) (c : Fin M),
      (⟨j, c, t.2.2⟩ : FqCell q n M) = ⟨⟨_, hrow⟩, c, t.2.2⟩ := fun t htR hrow c => by
    simp only [FqCell.mk.injEq, Fin.ext_iff, and_true]
    rw [hj, hRrow t htR]
  have hmap : ∀ t ∈ P,
      (if h : blockColumn zw zc ac t.2.1 + (1 + 4 + 4) < M then
        some (⟨j, ⟨_, h⟩, t.2.2⟩ : FqCell q n M) else none) =
      placeCell zw (1 + 4 + 4 + zc) (4 + 4 + fRows.length) (1 + 4 + 4 + ac) t := fun t ht => by
    have htR := (List.mem_filter.mp ht).1
    have hc0 : t.2.1 ≠ 0 := by simpa using (List.mem_filter.mp ht).2
    obtain ⟨-, hcw, -⟩ := hRcell t htR
    have hcol : blockColumn zw zc ac t.2.1 + (1 + 4 + 4) < M := by
      unfold blockColumn
      split_ifs <;> omega
    have hrow : 4 + 4 + fRows.length + t.1 < n := by rw [hRrow t htR]; omega
    have hcc : cellColumn zw (1 + 4 + 4 + zc) (1 + 4 + 4 + ac) t.2.1 < M := by
      rw [cellColumn_eq hc0]
      exact hcol
    unfold placeCell
    rw [dite_eq_left hcol, dite_eq_left (show _ ∧ _ from ⟨hrow, hcc⟩), Option.some.injEq,
      hcell_eq t htR hrow]
    simp only [FqCell.mk.injEq, Fin.ext_iff, true_and, and_true]
    exact (cellColumn_eq hc0).symm
  have hP : (R.filter fun t => decide (t.2.1 ≠ 0 ∧ t.2.1 < 1 + zw + zw + C.k)) = P :=
    List.filter_congr fun t ht => by
      have := (hRcell t ht).2.1
      simp only [ne_eq, decide_eq_decide]
      omega
  have hform : ((C.lin l r).place (Block.ofCells C : Block q zw).width (blockColumn zw zc ac)).shift
      (1 + 4 + 4) = ⟨(Z.map fun t => t.2.2).sum,
        P.map fun t => (blockColumn zw zc ac t.2.1 + (1 + 4 + 4), t.2.2)⟩ := by
    have h : ((C.lin l r).place (Block.ofCells C : Block q zw).width (blockColumn zw zc ac)).shift
        (1 + 4 + 4) =
        ⟨0 + (((R.map fun t => (t.2.1, t.2.2)).filter fun t => t.1 = 0).map Prod.snd).sum,
          (((R.map fun t => (t.2.1, t.2.2)).filter fun t => t.1 ≠ 0 ∧ t.1 < 1 + zw + zw + C.k).map
            fun t => (blockColumn zw zc ac t.1, t.2)).map fun t => (t.1 + (1 + 4 + 4), t.2)⟩ := rfl
    rw [h, List.filter_map, List.filter_map, List.map_map, List.map_map, List.map_map, zero_add]
    rw [show ((fun t : ℕ × Fin q => decide (t.1 ≠ 0 ∧ t.1 < 1 + zw + zw + C.k)) ∘
        fun t : ℕ × ℕ × Fin q => (t.2.1, t.2.2)) =
        fun t => decide (t.2.1 ≠ 0 ∧ t.2.1 < 1 + zw + zw + C.k) from rfl, hP]
    rfl
  rw [hform, Lin.cells_sorted j _ _ hn0 ?sorted ?pos, ← hZP, List.filterMap_append, List.filterMap_map]
  case sorted =>
    refine List.pairwise_map.mpr ((hRsort.sublist List.filter_sublist).imp_of_mem
      fun {s t} hs ht hst => ?_)
    have := blockColumn_lt (zc := zc) (ac := ac) hz
      (Nat.pos_of_ne_zero (by simpa using (List.mem_filter.mp hs).2)) hst
    omega
  case pos =>
    intro t ht
    obtain ⟨s, hs, rfl⟩ := List.mem_map.mp ht
    exact ⟨by omega, (hRcell s (List.mem_filter.mp hs).1).1⟩
  congr 1
  swap
  · exact List.filterMap_congr fun t ht => hmap t ht
  rcases hZ with hZ | ⟨t, hZ⟩
  · rw [hZ]
    simp
  · have htZ : t ∈ Z := by rw [hZ]; exact List.mem_cons_self ..
    have htR := (List.mem_filter.mp htZ).1
    have hv := (hRcell t htR).1
    have hc0 := hZ0 t htZ
    have hrow : 4 + 4 + fRows.length + t.1 < n := by rw [hRrow t htR]; omega
    have hcc : cellColumn zw (1 + 4 + 4 + zc) (1 + 4 + 4 + ac) t.2.1 = 0 := by
      unfold cellColumn
      rw [ite_eq_left hc0]
    rw [hZ]
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero,
      ite_eq_right hv, List.filterMap_cons, List.filterMap_nil, placeCell]
    rw [dite_eq_left (show _ ∧ _ from ⟨hrow, by rw [hcc]; exact hn0⟩)]
    simp only [List.cons.injEq, FqCell.mk.injEq, Fin.ext_iff, and_true]
    exact ⟨by rw [hj, hRrow t htR], hcc.symm⟩

/-- For a block's cells that meet the assembler's invariants and fit, Rust's assembly of the linked
CCS of `F'`'s rows `fRows` is the linked CCS of `assemble`: `fRows`, then the block the cells
define, with `z_i` and `z_{i+1}` on the circuit's columns from `zc` and the block's own from `ac`,
in CCS columns from `9 + zc` and `9 + ac` and CCS rows from `8 + |fRows|`. -/
theorem assembleCells_linkedCCS (hC : C.WellFormed zw) (hz : zc + zw + zw ≤ ac)
    (hR : 4 + 4 + fRows.length + C.used ≤ n) (hK : 1 + 4 + 4 + ac + C.k ≤ M) :
    assembleCells zw (1 + 4 + 4 + zc) (4 + 4 + fRows.length) (1 + 4 + 4 + ac)
        (linkedCCS n 4 fRows M) C =
      linkedCCS n 4 (assemble fRows zc ac (Block.ofCells C : Block q zw)) M := by
  have key : ∀ (l : Fin 4) (sel : Row q → Lin q),
      (∀ r, sel ⟨C.lin 0 r, C.lin 1 r, C.lin 2 r, C.lin 3 r⟩ = C.lin l r) →
      (∀ m col r, sel (Row.place m col r) = (sel r).place m col) →
      (∀ off r, sel (Row.shift off r) = (sel r).shift off) →
      (linRows 0 ((linkRows 4 ++ fRows.map (Row.shift (1 + 4 + 4))).map sel) ++
          (C.mats l).filterMap (placeCell zw (1 + 4 + 4 + zc) (4 + 4 + fRows.length)
            (1 + 4 + 4 + ac)) : List (FqCell q n M)) =
        linRows 0 ((linkRows 4 ++ (assemble fRows zc ac (Block.ofCells C : Block q zw)).map
          (Row.shift (1 + 4 + 4))).map sel) := fun l sel hsel hplace hshift => by
    have hlen : ((linkRows (q := q) 4 ++ fRows.map (Row.shift (1 + 4 + 4))).map sel).length =
        4 + 4 + fRows.length := by
      simp [linkRows]
    have hsplit : (linkRows 4 ++ (assemble fRows zc ac (Block.ofCells C : Block q zw)).map
        (Row.shift (1 + 4 + 4))).map sel =
        (linkRows 4 ++ fRows.map (Row.shift (1 + 4 + 4))).map sel ++
          (((Block.ofCells C : Block q zw).rows.map
            (Row.place (Block.ofCells C : Block q zw).width (blockColumn zw zc ac))).map
              (Row.shift (1 + 4 + 4))).map sel := by
      simp only [assemble, List.map_append, List.append_assoc]
    rw [hsplit, linRows_append, hlen, zero_add]
    congr 1
    have hg : ((((Block.ofCells C : Block q zw).rows.map
        (Row.place (Block.ofCells C : Block q zw).width (blockColumn zw zc ac))).map
          (Row.shift (1 + 4 + 4))).map sel) =
        (List.range C.used).map fun r => ((C.lin l r).place (Block.ofCells C : Block q zw).width
          (blockColumn zw zc ac)).shift (1 + 4 + 4) := by
      simp only [Block.ofCells, List.map_map]
      refine List.map_congr_left fun r _ => ?_
      simp only [Function.comp_apply, hshift, hplace, hsel]
    rw [hg, linRows_map_range]
    have hrows : ∀ r ∈ List.range C.used,
        (if h : 4 + 4 + fRows.length + r < n then
          (((C.lin l r).place (Block.ofCells C : Block q zw).width (blockColumn zw zc ac)).shift
            (1 + 4 + 4)).cells (M := M) ⟨4 + 4 + fRows.length + r, h⟩ else []) =
          ((C.mats l).filter fun t => t.1 = r).filterMap
            (placeCell zw (1 + 4 + 4 + zc) (4 + 4 + fRows.length) (1 + 4 + 4 + ac)) :=
      fun r hr => by
        have hr' := List.mem_range.mp hr
        rw [dite_eq_left (by omega)]
        exact cells_placedRow fRows zw zc ac C hC hz hK l r _ rfl
    rw [List.flatMap_congr hrows, ← List.filterMap_flatMap, List.range_eq_range']
    congr 1
    obtain ⟨hchain, hcell⟩ := hC l
    refine (flatMap_range'_filter (fun t => t.1) C.used 0 (C.mats l)
      (hchain.pairwise.imp fun h => ?_) fun t ht => ⟨Nat.zero_le _, ?_⟩).symm
    · unfold CellBlock.Before at h
      omega
    · have := (hcell t ht).2.2
      omega
  simp only [assembleCells, linkedCCS, compile_eq, compileCells, FqCCS.mk.injEq, and_true]
  funext l
  fin_cases l
  · exact key 0 Row.a (fun _ => rfl) (fun _ _ _ => rfl) fun _ _ => rfl
  · exact key 1 Row.b (fun _ => rfl) (fun _ _ _ => rfl) fun _ _ => rfl
  · exact key 2 Row.c (fun _ => rfl) (fun _ _ _ => rfl) fun _ _ => rfl
  · exact key 3 Row.s (fun _ => rfl) (fun _ _ _ => rfl) fun _ _ => rfl

end Assemble

end ProtogaLattice.Exec.Circuit
