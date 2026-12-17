import ProtogaLattice.Implementation.Nebula.Circuit.CellJoin

/-!
# The cells of a block

Decision records: `paper/decisions/DR-030-hybrid-encoding.md`, unit H7b2,
`paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 7. Rust attaches no rows, only cells
(`Circuit.CellBlock`). This module compiles a block's rows into cells and proves that the block they
define (`Block.ofCells`) is the block: the same own columns, used rows, valid witnesses and next
state.

* `MemoryApp.cellTriple`, `MemoryApp.blockCells`: a CCS's cell as its row, column and value, and a
  block's cells, its rows compiled on its own rows and local columns (`compileCells`).
* `MemoryApp.blockCells_holds`, `MemoryApp.blockCells_block`: the cells hold where the rows hold
  on the local columns, and the block they define has the block's own columns, used rows, valid
  witnesses and next state.
* `MemoryApp.blockCells_wellFormed`: a block's cells meet Rust's assembler's invariants.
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

/-! ### The run link's form -/

end MemoryApp

end ProtogaLattice.Exec.Memory
