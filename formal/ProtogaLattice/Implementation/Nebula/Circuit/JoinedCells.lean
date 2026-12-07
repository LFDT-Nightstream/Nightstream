import ProtogaLattice.Implementation.Nebula.Circuit.Joined

/-!
# The cells Rust attaches: the memory block's and the joined block's

Decision records: `paper/decisions/DR-030-hybrid-encoding.md`, unit H7b2,
`paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 7. Rust attaches no rows, only cells
(`Circuit.CellBlock`). For the joined block it attaches one list: the memory block's cells of `n`
steps, read from the `ccs.bin` Lean emits, then `n` copies of an application's cells, copy `k` on
step `k`'s view, with their rows after the memory block's used rows. This module defines those
lists and proves that the blocks they define (`Block.ofCells`) are the memory block and the joined
block: the same own columns, used rows, valid witnesses and next state.

* `MemoryApp.cellTriple`, `MemoryApp.blockCells`: a CCS's cell as its row, column and value, and a
  block's cells, its rows compiled on its own rows and local columns (`compileCells`).
* `MemoryApp.blockCells_holds`, `MemoryApp.blockCells_block`: the cells hold where the rows hold
  on the local columns, and the block they define has the block's own columns, used rows, valid
  witnesses and next state.
* `MemoryApp.blockCells_wellFormed`: a block's cells meet Rust's assembler's invariants.
* `MemoryApp.memoryCells`, `MemoryApp.joinCells`: the memory block's cells, the ones `ccs.bin`
  holds, and the joined cells, the memory block's and then the `n` copies of `C`'s with their rows
  after the memory block's used rows.
* `MemoryApp.memoryCells_block`, `MemoryApp.joinCells_joined`: the blocks they define and the memory
  block and the joined block have the same own columns, used rows, valid witnesses and next state.
* `MemoryApp.joinCells_wellFormed`, `MemoryApp.joinCells_padCells`: the joined cells meet the
  invariants when `C`'s cells read the view and are in order and nonzero, since each copy's
  `cellPlace` increases on the columns they read (`cellPlace_lt`), as with no cells and with the
  pad's row.
* `MemoryApp.memoryCells_refines`, `MemoryApp.joinCells_refines`: the blocks the cells define
  refine the model and the joined model with `n` invocations a witness, in the form that
  `V1LaneMemory` takes.
-/

namespace ProtogaLattice.Exec.Memory

open ProtogaLattice.Protocols.Memory
open Circuit
open _root_.ProtogaLattice.Exec.Poseidon2 (zAt rowSum rowSum_formRows formRows)
open Fin.CommRing

local notation "Q" => fieldModulus

namespace MemoryApp

/-! ### A block's cells -/

/-- A CCS's cell as `ccs.bin` holds it and Rust reads it: its row, column and value. -/
def cellTriple {n M : ℕ} (c : FqCell Q n M) : ℕ × ℕ × Fin Q :=
  (c.row.val, c.col.val, c.val)

/-- A block's cells on its local columns: its rows compiled on its own rows and its local columns
(`compileCells`), each cell its row, column and value; the block's own columns and its rows. -/
def blockCells (B : Block Q 4) : CellBlock Q :=
  let cs := compileCells B.rows.length B.width 4 B.rows
  ⟨B.k, B.rows.length, fun l => (cs.mats l).map cellTriple⟩

/-- Matrix `l`'s form of a row: `a`, `b`, `c` or `s`. -/
def rowForm (l : Fin 4) (r : Row Q) : Lin Q :=
  ![r.a, r.b, r.c, r.s] l

theorem compile_mats (n M w : ℕ) (rows : List (Row Q)) (l : Fin 4) :
    (compile n M w rows).mats l = formRows 0 (rows.map fun r => (rowForm l r).toForm M) := by
  fin_cases l <;> rfl

theorem compileCells_mats (n M w : ℕ) (rows : List (Row Q)) (l : Fin 4) :
    (compileCells n M w rows).mats l = linRows 0 (rows.map (rowForm l)) := by
  fin_cases l <;> rfl

/-- Matrix `l` of a block's cells on its row `r`, at an assignment with `1` in column `0`, is
matrix `l`'s form of the block's row `r` on the block's local columns, `0` past them. -/
theorem blockCells_rowValue (B : Block Q 4) (l : Fin 4) {r : ℕ} (hr : r < B.rows.length)
    (E : Circuit.Env Q) (h0 : E 0 = 1) :
    (blockCells B).rowValue l r E = (rowForm l B.rows[r]).eval (zAt fun c : Fin B.width => E c.val) := by
  have hM : 0 < B.width := by unfold Block.width; omega
  have hz : zAt (fun c : Fin B.width => E c.val) 0 = 1 := by
    unfold zAt
    rw [dite_eq_left hM]
    exact h0
  have hrow : (blockCells B).rowValue l r E = rowSum (fun c : Fin B.width => E c.val) ⟨r, hr⟩
      ((compileCells B.rows.length B.width 4 B.rows).mats l) := by
    unfold CellBlock.rowValue rowSum
    show ((((compileCells B.rows.length B.width 4 B.rows).mats l).map cellTriple |>.filter
      fun t => decide (t.1 = r)).map fun t => t.2.2 * E t.2.1).sum = _
    rw [List.filter_map, List.map_map, List.sum_eq_foldr, List.foldr_map]
    have hf : ((compileCells B.rows.length B.width 4 B.rows).mats l).filter
        ((fun t : ℕ × ℕ × Fin Q => decide (t.1 = r)) ∘ cellTriple) =
        ((compileCells B.rows.length B.width 4 B.rows).mats l).filter fun c => c.row = ⟨r, hr⟩ :=
      List.filter_congr fun c _ => decide_eq_decide.mpr (by simp [cellTriple, Fin.ext_iff])
    rw [hf]
    rfl
  rw [hrow, ← compile_eq, compile_mats, rowSum_formRows, ite_eq_left (Nat.zero_le _), Nat.sub_zero,
    List.getD_eq_getElem _ _ (by simpa using hr), List.getElem_map, Lin.eval_toForm _ hz]

/-- A block's cells hold at an assignment with `1` in column `0` exactly when the block's rows hold
on its local columns, with `0` past them. -/
theorem blockCells_holds (B : Block Q 4) (E : Circuit.Env Q) (h0 : E 0 = 1) :
    (blockCells B).Holds E ↔ RowsHold (zAt fun c : Fin B.width => E c.val) B.rows := by
  constructor
  · intro h x hx
    obtain ⟨r, hr, rfl⟩ := List.getElem_of_mem hx
    have := h r hr
    rw [blockCells_rowValue B 0 hr E h0, blockCells_rowValue B 1 hr E h0,
      blockCells_rowValue B 2 hr E h0, blockCells_rowValue B 3 hr E h0] at this
    unfold Row.Holds
    exact this
  · intro h r hr
    have := h _ (List.getElem_mem hr)
    rw [blockCells_rowValue B 0 hr E h0, blockCells_rowValue B 1 hr E h0,
      blockCells_rowValue B 2 hr E h0, blockCells_rowValue B 3 hr E h0]
    unfold Row.Holds at this
    exact this

/-- A local assignment read on the block's local columns, `0` past them, is itself. -/
theorem zAt_env (B : Block Q 4) (z : Fin 4 → Fin Q) (ω : Fin (4 + B.k) → Fin Q) :
    (zAt fun c : Fin B.width => B.env z ω c.val) = B.env z ω := by
  funext c
  unfold zAt
  split
  · rfl
  · exact (B.env_past z ω (by omega)).symm

/-- The block a block's cells define has the block's own columns, used rows, valid witnesses and
next state. -/
theorem blockCells_block (B : Block Q 4) :
    (blockCells B).k = B.k ∧ (blockCells B).used = B.rows.length ∧
      ∀ z ω, ((Block.ofCells (blockCells B) : Block Q 4).valid z ω ↔ B.valid z ω) ∧
        (Block.ofCells (blockCells B) : Block Q 4).step z ω = B.step z ω := by
  refine ⟨rfl, rfl, fun z ω => ⟨?_, rfl⟩⟩
  rw [Block.valid_ofCells, blockCells_holds B _ (Block.env_zero _ z ω)]
  exact iff_of_eq (congrArg (RowsHold · B.rows) (zAt_env B z ω))

/-- The cells of the forms `L` on rows `k, k + 1, …` are in row order, by column within a row,
each on a row from `k` with a nonzero value. -/
theorem linRows_sorted {n M : ℕ} : ∀ (k : ℕ) (L : List (Lin Q)),
    ((linRows (n := n) (M := M) k L).map cellTriple).Pairwise CellBlock.Before ∧
      ∀ c ∈ (linRows (n := n) (M := M) k L), k ≤ c.row.val ∧ c.val ≠ 0
  | k, [] => by simp [linRows]
  | k, f :: L => by
    obtain ⟨ih, ihr⟩ := linRows_sorted (n := n) (M := M) (k + 1) L
    have e : linRows (n := n) (M := M) k (f :: L) =
        (if h : k < n then f.cells ⟨k, h⟩ else []) ++ linRows (k + 1) L := by
      simp only [linRows, List.zipIdx_cons, List.flatMap_cons]
    have hcell : ∀ c ∈ (if h : k < n then f.cells (M := M) ⟨k, h⟩ else []),
        c.row.val = k ∧ c.val ≠ 0 := by
      intro c hc
      split at hc
      · obtain ⟨a, -, ha⟩ := List.mem_filterMap.mp hc
        split at ha
        · cases ha
        · cases ha
          exact ⟨rfl, by assumption⟩
      · cases hc
    have hsort : ((if h : k < n then f.cells (M := M) ⟨k, h⟩ else []).map cellTriple).Pairwise
        CellBlock.Before := by
      split
      · refine List.pairwise_map.mpr (List.Pairwise.filterMap _ (R := fun a b : Fin M => a < b)
          (fun a a' hlt b hb b' hb' => ?_)
          (((Lin.cols_sorted f).and (Lin.cols_nodup f)).imp fun h => lt_of_le_of_ne h.1 h.2))
        split at hb
        · cases hb
        split at hb'
        · cases hb'
        cases hb
        cases hb'
        exact Or.inr ⟨rfl, hlt⟩
      · exact List.Pairwise.nil
    rw [e, List.map_append, List.pairwise_append]
    refine ⟨⟨hsort, ih, fun a ha b hb => ?_⟩, fun c hc => ?_⟩
    · obtain ⟨c, hc, rfl⟩ := List.mem_map.mp ha
      obtain ⟨d, hd, rfl⟩ := List.mem_map.mp hb
      have h1 := (hcell c hc).1
      have h2 := (ihr d hd).1
      exact Or.inl (show c.row.val < d.row.val by omega)
    · rcases List.mem_append.mp hc with hc | hc
      · exact ⟨(hcell c hc).1.ge, (hcell c hc).2⟩
      · exact ⟨by have := (ihr c hc).1; omega, (ihr c hc).2⟩

/-- A block's cells meet Rust's assembler's invariants: in each matrix they are in row order, by
column within a row, with nonzero values, on the block's local columns and its used rows. -/
theorem blockCells_wellFormed (B : Block Q 4) : (blockCells B).WellFormed 4 := by
  intro l
  have e : (blockCells B).mats l =
      (linRows (n := B.rows.length) (M := B.width) 0 (B.rows.map (rowForm l))).map cellTriple := by
    show ((compileCells B.rows.length B.width 4 B.rows).mats l).map cellTriple = _
    rw [compileCells_mats]
  obtain ⟨hs, hc⟩ := linRows_sorted (n := B.rows.length) (M := B.width) 0 (B.rows.map (rowForm l))
  rw [e]
  refine ⟨hs.isChain, fun t ht => ?_⟩
  obtain ⟨c, hcm, rfl⟩ := List.mem_map.mp ht
  have hcol := c.col.isLt
  have hk : (blockCells B).k = B.k := rfl
  simp only [Block.width] at hcol
  exact ⟨(hc c hcm).2, show c.col.val < 1 + 4 + 4 + (blockCells B).k by omega, c.row.isLt⟩

/-- Every cell of a block's cells lies on one of its used rows. -/
theorem blockCells_row (B : Block Q 4) (l : Fin 4) : ∀ t ∈ (blockCells B).mats l, t.1 < (blockCells B).used :=
  fun t ht => ((blockCells_wellFormed B l).2 t ht).2.2

/-! ### The memory block's cells and the joined cells -/

variable (p : Geometry) (app : PortApp p) (n : ℕ)

/-- The memory block's cells: the ones `ccs.bin` holds (`Export.MemoryPackage.ccs_memoryCells`),
and the first part of the joined cells. -/
def memoryCells : CellBlock Q :=
  blockCells (block p app n)

/-- The joined cells Rust attaches: the memory block's cells, then the `n` copies of the cells `C`
on the joined block's columns, their rows after the memory block's used rows. -/
def joinCells (C : CellBlock Q) : CellBlock Q :=
  joinOf (memoryCells p app n) (copies p app n C)

/-- The block the memory block's cells define and the memory block have the same own columns,
used rows, valid witnesses and next state. -/
theorem memoryCells_block :
    (memoryCells p app n).k = (block p app n).k ∧
      (memoryCells p app n).used = (block p app n).rows.length ∧
      ∀ z ω, ((Block.ofCells (memoryCells p app n) : Block Q 4).valid z ω ↔ (block p app n).valid z ω) ∧
        (Block.ofCells (memoryCells p app n) : Block Q 4).step z ω = (block p app n).step z ω :=
  blockCells_block (block p app n)

/-- The memory block's cells meet Rust's assembler's invariants. -/
theorem memoryCells_wellFormed : (memoryCells p app n).WellFormed 4 :=
  blockCells_wellFormed (block p app n)

/-- The block the joined cells define and the joined block have the same own columns, used rows,
valid witnesses and next state. -/
theorem joinCells_joined (C : CellBlock Q) :
    (joinCells p app n C).k = (joined p app n C).k ∧
      (joinCells p app n C).used = (joined p app n C).rows.length ∧
      ∀ z ω, ((Block.ofCells (joinCells p app n C) : Block Q 4).valid z ω ↔ (joined p app n C).valid z ω) ∧
        (Block.ofCells (joinCells p app n C) : Block Q 4).step z ω = (joined p app n C).step z ω := by
  refine ⟨rfl, ?_, fun z ω => ⟨?_, rfl⟩⟩
  · have h1 : (joinCells p app n C).used = (memoryCells p app n).used + (copies p app n C).used := rfl
    have h2 : (memoryCells p app n).used = (block p app n).rows.length := rfl
    have h3 : (joined p app n C).rows =
        (block p app n).rows ++ (Block.ofCells (copies p app n C) : Block Q 4).rows := rfl
    rw [h1, h2, h3, List.length_append]
    simp [Block.ofCells]
  -- The joined assignment on the memory block's local columns, `0` past them, is the memory
  -- block's on the witness's memory part.
  have hz : (zAt fun c : Fin (block p app n).width => (joined p app n C).env z ω c.val) =
      (block p app n).env z (memoryPart p app n C ω) := by
    funext c
    unfold zAt
    split
    · rename_i hc
      have hw : (block p app n).width = 1 + 4 + 4 + (block p app n).k := rfl
      have hjk : (joined p app n C).k = (block p app n).k + (copies p app n C).k := rfl
      simp only [Block.env]
      split_ifs <;> first | rfl | omega
    · exact ((block p app n).env_past z _ (by omega)).symm
  calc (Block.ofCells (joinCells p app n C) : Block Q 4).valid z ω
      ↔ (joinCells p app n C).Holds ((joined p app n C).env z ω) := Block.valid_ofCells _ z ω
    _ ↔ (memoryCells p app n).Holds ((joined p app n C).env z ω) ∧
          (copies p app n C).Holds ((joined p app n C).env z ω) :=
        joinOf_holds _ _ (blockCells_row _) _
    _ ↔ (block p app n).valid z (memoryPart p app n C ω) ∧
          (copies p app n C).Holds ((joined p app n C).env z ω) := by
        rw [memoryCells, blockCells_holds _ _ (Block.env_zero (joined p app n C) z ω), hz]
        rfl
    _ ↔ (joined p app n C).valid z ω := (joined_valid_iff p app n C z ω).symm

/-- Copy `k < n` of cells that read the view keeps their order: `cellPlace` increases on the
columns they read. -/
theorem cellPlace_lt (C : CellBlock Q) (reads : C.ReadsView p app) {k : ℕ} (hk : k < n) {l l' : Fin 4}
    {t t' : ℕ × ℕ × Fin Q} (ht : t ∈ C.mats l) (ht' : t' ∈ C.mats l') (lt : t.2.1 < t'.2.1) :
    cellPlace p app n C k t.2.1 < cellPlace p app n C k t'.2.1 := by
  have hwk : wordCount p app n ≤ (block p app n).k := Nat.le_add_right _ _
  have view : ∀ {c}, (viewVar p app (c - 9)).isSome → c - 9 < Words.count p app.toAppShape :=
    fun h => viewVar_lt p app h
  have hc : ∀ {c}, c - 9 < Words.count p app.toAppShape →
      Words.chained p app.toAppShape n k (c - 9) < wordCount p app n :=
    fun h => Words.chained_lt p app.toAppShape (by omega) h
  rcases (reads l t ht).2 with h0 | ⟨h9, hs⟩ | ⟨hlo, hhi⟩ <;>
    rcases (reads l' t' ht').2 with h0' | ⟨h9', hs'⟩ | ⟨hlo', hhi'⟩ <;> unfold cellPlace
  · omega
  · have := view hs'
    rw [ite_eq_left (show t.2.1 < 9 by omega), ite_eq_right (show ¬ t'.2.1 < 9 by omega),
      ite_eq_left (show t'.2.1 < 9 + Words.count p app.toAppShape by omega)]
    omega
  · rw [ite_eq_left (show t.2.1 < 9 by omega), ite_eq_right (show ¬ t'.2.1 < 9 by omega),
      ite_eq_right (show ¬ t'.2.1 < 9 + Words.count p app.toAppShape by omega)]
    omega
  · omega
  · have := view hs
    have := view hs'
    rw [ite_eq_right (show ¬ t.2.1 < 9 by omega), ite_eq_left (show t.2.1 < 9 + Words.count p app.toAppShape by omega),
      ite_eq_right (show ¬ t'.2.1 < 9 by omega),
      ite_eq_left (show t'.2.1 < 9 + Words.count p app.toAppShape by omega)]
    have := Words.chained_lt_chained p app.toAppShape (n := n) (k := k) (by omega)
      (show t.2.1 - 9 < t'.2.1 - 9 by omega)
    omega
  · have := view hs
    have := hc (view hs)
    rw [ite_eq_right (show ¬ t.2.1 < 9 by omega), ite_eq_left (show t.2.1 < 9 + Words.count p app.toAppShape by omega),
      ite_eq_right (show ¬ t'.2.1 < 9 by omega),
      ite_eq_right (show ¬ t'.2.1 < 9 + Words.count p app.toAppShape by omega)]
    omega
  · omega
  · have := view hs'
    omega
  · rw [ite_eq_right (show ¬ t.2.1 < 9 by omega),
      ite_eq_right (show ¬ t.2.1 < 9 + Words.count p app.toAppShape by omega),
      ite_eq_right (show ¬ t'.2.1 < 9 by omega),
      ite_eq_right (show ¬ t'.2.1 < 9 + Words.count p app.toAppShape by omega)]
    omega

/-- Copy `k < n` of cells that read the view lies on the joined block's local columns. -/
theorem cellPlace_col (C : CellBlock Q) (reads : C.ReadsView p app) {k : ℕ} (hk : k < n) {l : Fin 4}
    {t : ℕ × ℕ × Fin Q} (ht : t ∈ C.mats l) :
    cellPlace p app n C k t.2.1 < 1 + 4 + 4 + ((block p app n).k + n * C.k) := by
  have hwk : wordCount p app n ≤ (block p app n).k := Nat.le_add_right _ _
  have hkk : k * C.k + C.k ≤ n * C.k := by
    rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right _ hk
  unfold cellPlace
  rcases (reads l t ht).2 with h0 | ⟨h9, hs⟩ | ⟨hlo, hhi⟩
  · rw [ite_eq_left (show t.2.1 < 9 by omega)]
    omega
  · have hw := viewVar_lt p app hs
    have : Words.chained p app.toAppShape n k (t.2.1 - 9) < wordCount p app n :=
      Words.chained_lt p app.toAppShape (n := n) (k := k) (by omega) hw
    rw [ite_eq_right (show ¬ t.2.1 < 9 by omega), ite_eq_left (show t.2.1 < 9 + Words.count p app.toAppShape by omega)]
    omega
  · rw [ite_eq_right (show ¬ t.2.1 < 9 by omega),
      ite_eq_right (show ¬ t.2.1 < 9 + Words.count p app.toAppShape by omega)]
    omega

/-- Copies `0, …, m − 1 ≤ n − 1` of cells that read the view and are in order, with nonzero values,
are in order with nonzero values on the joined block's local columns. -/
theorem copiesUpTo_wellFormed (C : CellBlock Q) (reads : C.ReadsView p app)
    (hC : ∀ l, (C.mats l).IsChain CellBlock.Before ∧ ∀ t ∈ C.mats l, t.2.2 ≠ 0) :
    ∀ m ≤ n, ∀ l, ((copiesUpTo p app n C m).mats l).Pairwise CellBlock.Before ∧
      ∀ t ∈ (copiesUpTo p app n C m).mats l, t.2.2 ≠ 0 ∧
        t.2.1 < 1 + 4 + 4 + ((block p app n).k + n * C.k) ∧ t.1 < m * C.used
  | 0, _, l => ⟨by simp [copiesUpTo], fun t ht => by simp [copiesUpTo] at ht⟩
  | m + 1, hm, l => by
    obtain ⟨hp, ht⟩ := copiesUpTo_wellFormed C reads hC m (by omega) l
    have hu := (copiesUpTo_sizes p app n C m).2
    have chain : ((C.mats l).map fun t => (t.1 + m * C.used, cellPlace p app n C m t.2.1, t.2.2)).Pairwise
        CellBlock.Before :=
      List.pairwise_map.mpr ((hC l).1.pairwise.imp_of_mem fun {a b} ha hb h => by
        simp only [CellBlock.Before] at h ⊢
        rcases h with h | ⟨h1, h2⟩
        · exact Or.inl (by omega)
        · exact Or.inr ⟨by omega, cellPlace_lt p app n C reads (by omega) ha hb h2⟩)
    have e : (copiesUpTo p app n C (m + 1)).mats l = (copiesUpTo p app n C m).mats l ++
        (C.mats l).map fun t => (t.1 + m * C.used, cellPlace p app n C m t.2.1, t.2.2) := by
      show (copiesUpTo p app n C m).mats l ++ ((C.mats l).map _).map _ = _
      rw [List.map_map, hu]
      rfl
    rw [e, List.pairwise_append]
    refine ⟨⟨hp, chain, fun a ha b hb => ?_⟩, fun t ht' => ?_⟩
    · obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hb
      have := (ht a ha).2.2
      exact Or.inl (show a.1 < s.1 + m * C.used by omega)
    · rcases List.mem_append.mp ht' with ht' | ht'
      · obtain ⟨h1, h2, h3⟩ := ht t ht'
        refine ⟨h1, h2, ?_⟩
        rw [Nat.add_mul, Nat.one_mul]
        omega
      · obtain ⟨s, hs, rfl⟩ := List.mem_map.mp ht'
        refine ⟨(hC l).2 s hs, cellPlace_col p app n C reads (by omega) hs, ?_⟩
        have := (reads l s hs).1
        show s.1 + m * C.used < (m + 1) * C.used
        rw [Nat.add_mul, Nat.one_mul]
        omega

/-- The joined cells meet Rust's assembler's invariants when the cells `C` read the view and, in
each matrix, are in row order, by column within a row, with nonzero values. -/
theorem joinCells_wellFormed (C : CellBlock Q) (reads : C.ReadsView p app)
    (hC : ∀ l, (C.mats l).IsChain CellBlock.Before ∧ ∀ t ∈ C.mats l, t.2.2 ≠ 0) :
    (joinCells p app n C).WellFormed 4 := by
  intro l
  obtain ⟨hMc, hMt⟩ := memoryCells_wellFormed p app n l
  obtain ⟨hCc, hCt⟩ := copiesUpTo_wellFormed p app n C reads hC n le_rfl l
  obtain ⟨hck, hcu⟩ := copies_sizes p app n C
  have hk : (memoryCells p app n).k = (block p app n).k := rfl
  show ((memoryCells p app n).mats l ++ ((copies p app n C).mats l).map
      fun t => (t.1 + (memoryCells p app n).used, t.2)).IsChain CellBlock.Before ∧
    ∀ t ∈ (memoryCells p app n).mats l ++ ((copies p app n C).mats l).map
      fun t => (t.1 + (memoryCells p app n).used, t.2),
      t.2.2 ≠ 0 ∧ t.2.1 < 1 + 4 + 4 + ((memoryCells p app n).k + (copies p app n C).k) ∧
        t.1 < (memoryCells p app n).used + (copies p app n C).used
  rw [hck, hcu]
  refine ⟨List.Pairwise.isChain (List.pairwise_append.mpr ⟨hMc.pairwise,
    List.pairwise_map.mpr (hCc.imp fun h => ?_), fun a ha b hb => ?_⟩), fun t ht => ?_⟩
  · simp only [CellBlock.Before] at h ⊢
    omega
  · obtain ⟨s, -, rfl⟩ := List.mem_map.mp hb
    have := (hMt a ha).2.2
    exact Or.inl (show a.1 < s.1 + (memoryCells p app n).used by omega)
  · rcases List.mem_append.mp ht with ht | ht
    · obtain ⟨h1, h2, h3⟩ := hMt t ht
      exact ⟨h1, by omega, by omega⟩
    · obtain ⟨s, hs, rfl⟩ := List.mem_map.mp ht
      obtain ⟨h1, h2, h3⟩ := hCt s hs
      exact ⟨h1, h2, show s.1 + (memoryCells p app n).used < (memoryCells p app n).used + n * C.used by
        omega⟩

/-- With a slot, the joined cells of no cells and of the pad's row meet Rust's assembler's
invariants. -/
theorem joinCells_padCells (h : 0 < p.bOps) :
    (joinCells p app n noCells).WellFormed 4 ∧ (joinCells p app n (padCells p)).WellFormed 4 := by
  refine ⟨joinCells_wellFormed p app n _ (fun l t ht => by simp [noCells] at ht)
    (fun l => ⟨by simp [noCells], fun t ht => by simp [noCells] at ht⟩),
    joinCells_wellFormed p app n _ (padCells_valid p app n h).1 fun l => ?_⟩
  by_cases hl : l = 3
  · simp [padCells, hl]
  · have e : (padCells p).mats l = [(0, 9 + Words.op p 0 0, 1)] := by simp [padCells, hl]
    rw [e]
    refine ⟨List.isChain_singleton _, fun t ht => ?_⟩
    rw [List.mem_singleton] at ht
    subst ht
    exact show (1 : Fin Q) ≠ 0 by decide

/-! ### The run link's form -/

/-- The block the memory block's cells define refines the memory application from the reachable
carries with `n ≥ 1` invocations a witness, in the form that `V1LaneMemory` takes. -/
theorem memoryCells_refines (plan : Plan) (app : PortApp plan.toGeometry)
    (valid : plan.toGeometry.FieldValid) (hn : 0 < n) :
    Refines (context plan) app.model (blockBinding plan.toGeometry app) n
      (Block.ofCells (memoryCells plan.toGeometry app n) : Block Q 4).valid
      (Block.ofCells (memoryCells plan.toGeometry app n) : Block Q 4).step
      (blockRead plan.toGeometry app n) (Reach plan.toGeometry) :=
  have R := block_refines n plan app valid hn
  have h := (memoryCells_block plan.toGeometry app n).2.2
  ⟨R.start, fun z ω hv => R.opens z ω ((h z ω).1.mp hv),
    fun z ω hv reach => R.holds z ω ((h z ω).1.mp hv) reach⟩

/-- On cells that read the view, the block the joined cells define refines the joined application
from the reachable carries with `n ≥ 1` invocations a witness, in the form that `V1LaneMemory`
takes. -/
theorem joinCells_refines (plan : Plan) (app : PortApp plan.toGeometry) (C : CellBlock Q)
    (valid : plan.toGeometry.FieldValid) (reads : C.ReadsView plan.toGeometry app) (hn : 0 < n) :
    Refines (context plan) (joinedModel plan.toGeometry app C) (blockBinding plan.toGeometry app) n
      (Block.ofCells (joinCells plan.toGeometry app n C) : Block Q 4).valid
      (Block.ofCells (joinCells plan.toGeometry app n C) : Block Q 4).step
      (joinedRead plan.toGeometry app n C) (Reach plan.toGeometry) :=
  have R := joined_refines n plan app C valid reads hn
  have h := (joinCells_joined plan.toGeometry app n C).2.2
  ⟨R.start, fun z ω hv => R.opens z ω ((h z ω).1.mp hv),
    fun z ω hv reach => R.holds z ω ((h z ω).1.mp hv) reach⟩

end MemoryApp

end ProtogaLattice.Exec.Memory
