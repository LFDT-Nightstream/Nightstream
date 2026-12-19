import ProtogaLattice.Implementation.Nebula.Circuit.Joined
import ProtogaLattice.Implementation.Nebula.Circuit.BlockCells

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
  | 0, _, l => ⟨by simp [copiesUpTo, copiesBy], fun t ht => by simp [copiesUpTo, copiesBy] at ht⟩
  | m + 1, hm, l => by
    obtain ⟨hp, ht⟩ := copiesUpTo_wellFormed C reads hC m (by omega) l
    have hu := (copiesBy_sizes (cellPlace p app n C) C m).2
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
