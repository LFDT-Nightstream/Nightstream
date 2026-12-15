import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.Block
import ProtogaLattice.Implementation.Nebula.Circuit.BlockCells

/-!
# The whole-run block joined to `n` copies of an application's cells

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 1. The whole-run block
joined to copies of an application's cells (`CellJoin.lean`), and the cells Rust attaches
(`BlockCells.lean`). The cells read a full step's view (`CellBlock.ReadsView`), and copy `k` reads
each view word on step `k`'s word that holds it (`RunWords.pull`).

* `RunBlock.cellPlace`, `RunBlock.copies`, `RunBlock.joined`, `RunBlock.joinedRead`: copy `k` of
  the cells on step `k`'s words, the `n` copies (`MemoryApp.copiesBy`), the joined block and what
  its witness reads as, the whole-run block's.
* `RunBlock.joined_valid_iff`, `RunBlock.joined_refines`: the joined block's rows hold exactly when
  the whole-run block's and the copies' do, and on cells that read the view it refines the joined
  application (`MemoryApp.joinedModel`) with `n` calls a witness.
* `RunBlock.proposalOf_joinedRead`: the run's open reads the first joined witness's step `0`'s
  proposal words, as `RunBlock.proposalOf_blockRead` does for the whole-run block.
* `RunBlock.memoryCells`, `RunBlock.joinCells`: the whole-run block's cells and the joined cells
  Rust attaches; `RunBlock.joinCells_joined`, `RunBlock.joinCells_refines`: the block the joined
  cells define is the joined block, so it refines the joined application too.
* `RunBlock.joinCells_noCells`, `RunBlock.joinCells_padCells`: with no application cells, and with
  the one row `pad · pad = pad` on operation slot 0's pad, the joined cells meet Rust's assembler's
  invariants. `RunBlock.copies_padCells`: copy `k` of that row reads step `k`'s pad.
-/

namespace ProtogaLattice.Exec.Memory.WholeRun

open ProtogaLattice.Protocols.Memory
open ProtogaLattice.Protocols.Memory.WholeRun (Binding RunStep StepRefines)
open Circuit
open _root_.ProtogaLattice.Exec.Poseidon2 (zAt)
open Fin.CommRing

local notation "Q" => fieldModulus

namespace RunBlock

variable (p : Geometry) (app : PortApp p) (n : ℕ)

/-! ### The copies -/

/-- A full step's view word holds a word of the whole-run step. -/
theorem pull_viewVar {w m : ℕ} (h : MemoryApp.viewVar p app w = some m) :
    RunWords.pull p app.toAppShape w < RunWords.count p app.toAppShape := by
  have := RunWords.full_offsets p
  have := RunWords.run_offsets p
  have e : Words.count p app.toAppShape = Words.memoryCount p + 2 * app.width + app.aux := rfl
  have e' : RunWords.count p app.toAppShape = RunWords.memoryCount p + 2 * app.width + app.aux := rfl
  unfold MemoryApp.viewVar at h
  split_ifs at h with h1 h2
  · simp (disch := omega) only [RunWords.pull, ite_eq_left, ite_eq_right]
    omega
  · simp (disch := omega) only [RunWords.pull, ite_eq_left, ite_eq_right]
    omega

/-- Where copy `k` of the cells puts their column `c`: the constant on `0`, a full step's word
`w` on step `k`'s word that holds it, and own column `j` after the whole-run block's own columns and
the copies' before it. -/
def cellPlace (C : CellBlock Q) (k c : ℕ) : ℕ :=
  if c < 9 then c
  else if c < 9 + Words.count p app.toAppShape then
    9 + RunWords.chained p app.toAppShape n k (RunWords.pull p app.toAppShape (c - 9))
  else 9 + (block p app n).k + k * C.k + (c - (9 + Words.count p app.toAppShape))

/-- The `n` copies of the cells, copy `k` on step `k`'s view. -/
def copies (C : CellBlock Q) : CellBlock Q := MemoryApp.copiesBy (cellPlace p app n C) C n

/-! ### The joined block -/

/-- The whole-run block of `n` steps, then the `n` copies of the cells: its own columns, then
theirs, and its rows, then theirs. -/
def joined (C : CellBlock Q) : Block Q 4 :=
  ⟨(block p app n).k + (copies p app n C).k,
    (block p app n).rows ++ (Block.ofCells (copies p app n C) : Block Q 4).rows⟩

/-- The whole-run block's part of a joined witness: `z_{i+1}` and its own columns. -/
def memoryPart (C : CellBlock Q) (ω : Fin (4 + (joined p app n C).k) → F) :
    Fin (4 + (block p app n).k) → F :=
  fun i => ω ⟨i.val, by have := i.isLt; show i.val < 4 + ((block p app n).k + _); omega⟩

/-- What a joined witness reads as: its whole-run part's reading. -/
def joinedRead (C : CellBlock Q) (ω : Fin (4 + (joined p app n C).k) → F) :
    RunStep (Fin app.width → F) (Fin 23 → F) Digest :=
  blockRead p app n (memoryPart p app n C ω)

/-- The joined block's rows hold exactly when the whole-run block's hold on its part of the witness
and the copies hold. -/
theorem joined_valid_iff (C : CellBlock Q) (z : Fin 4 → F) (ω : Fin (4 + (joined p app n C).k) → F) :
    (joined p app n C).valid z ω ↔
      (block p app n).valid z (memoryPart p app n C ω) ∧
        (copies p app n C).Holds ((joined p app n C).env z ω) := by
  have agree : ∀ i < checksStart p app n + width ((program p app n).main.ops (checksStart p app n)),
      (joined p app n C).env z ω i = (block p app n).env z (memoryPart p app n C ω) i := by
    intro i hi
    have e : checksStart p app n + width ((program p app n).main.ops (checksStart p app n)) =
        9 + (block p app n).k := Nat.add_assoc 9 (wordCount p app n) _
    have hi' : i < 9 + (block p app n).k := by omega
    by_cases h0 : i = 0
    · rw [h0, Block.env_zero, Block.env_zero]
    by_cases h5 : i < 5
    · have e1 := (joined p app n C).env_state z ω ⟨i - 1, by omega⟩
      have e2 := (block p app n).env_state z (memoryPart p app n C ω) ⟨i - 1, by omega⟩
      rw [show 1 + (i - 1) = i by omega] at e1 e2
      exact e1.trans e2.symm
    · have e1 := (joined p app n C).env_witness z ω
        ⟨i - 5, by show i - 5 < 4 + ((block p app n).k + _); omega⟩
      have e2 := (block p app n).env_witness z (memoryPart p app n C ω) ⟨i - 5, by omega⟩
      rw [show 1 + 4 + (i - 5) = i by omega] at e1 e2
      exact e1.trans e2.symm
  unfold Block.valid
  rw [show (joined p app n C).rows =
    (block p app n).rows ++ (Block.ofCells (copies p app n C) : Block Q 4).rows from rfl,
    rowsHold_append]
  refine and_congr ((program p app n).local_rows _ (program_assumptions p app n) _ _ agree) ?_
  simp only [RowsHold, Block.ofCells, CellBlock.Holds, List.mem_map, List.mem_range,
    forall_exists_index, and_imp, forall_apply_eq_imp_iff₂, Row.Holds, CellBlock.eval_lin]

/-- Copy `k` of cells that read the view holds at the joined assignment exactly where the cells
hold at step `k`'s decoded view and the copy's own columns. -/
theorem copy_viewEnv (C : CellBlock Q) (reads : C.ReadsView p app) {k : ℕ} (hk : k ≤ n - 1)
    (z : Fin 4 → F) (ω : Fin (4 + (joined p app n C).k) → F)
    (h : C.Holds fun c => (joined p app n C).env z ω (cellPlace p app n C k c)) :
    C.Holds (MemoryApp.viewEnv p app
      (RunApp.decode p app (stepWords p app n (memoryPart p app n C ω) k)).view
      fun j => (joined p app n C).env z ω (9 + (block p app n).k + k * C.k + j)) := by
  refine MemoryApp.holds_congr C (fun l t ht => ?_) h
  have hwk : wordCount p app n ≤ (block p app n).k := Nat.le_add_right _ _
  rcases (reads l t ht).2 with h0 | ⟨h9, hsome⟩ | ⟨hlo, hhi⟩
  · rw [h0]
    show (joined p app n C).env z ω (cellPlace p app n C k 0) = 1
    rw [cellPlace, ite_eq_left (by omega), Block.env_zero]
  · obtain ⟨m, hm⟩ := Option.isSome_iff_exists.mp hsome
    obtain ⟨hw, hvar⟩ := MemoryApp.viewVar_spec p app hm
    have hpw := pull_viewVar p app hm
    have hg : RunWords.chained p app.toAppShape n k (RunWords.pull p app.toAppShape (t.2.1 - 9)) <
        wordCount p app n :=
      RunWords.chained_lt p app.toAppShape hk hpw
    rw [cellPlace, ite_eq_right (show ¬ t.2.1 < 9 by omega),
      ite_eq_left (show t.2.1 < 9 + Words.count p app.toAppShape by omega)]
    have e1 := (joined p app n C).env_witness z ω
      ⟨4 + RunWords.chained p app.toAppShape n k (RunWords.pull p app.toAppShape (t.2.1 - 9)), by
        show _ < 4 + ((block p app n).k + _); omega⟩
    rw [show 1 + 4 + (4 + RunWords.chained p app.toAppShape n k
        (RunWords.pull p app.toAppShape (t.2.1 - 9))) =
      9 + RunWords.chained p app.toAppShape n k (RunWords.pull p app.toAppShape (t.2.1 - 9))
        by omega] at e1
    rw [e1]
    unfold MemoryApp.viewEnv
    rw [ite_eq_right (show ¬ t.2.1 = 0 by omega),
      ite_eq_right (show ¬ 9 + Words.count p app.toAppShape ≤ t.2.1 by omega), ite_eq_left h9, hm]
    simp only
    rw [RunApp.decode, env_appVar _ fun i hi => view_past _ _ _ hi, Function.comp_apply, hvar]
    show _ = MemoryApp.wordOf _ (RunWords.pull p app.toAppShape (t.2.1 - 9))
    rw [wordOf_stepOf _ _ _ _ _ hpw, List.getD_eq_getElem _ _ (by rw [words_length]; exact hg)]
    simp only [words, List.getElem_ofFn]
    rfl
  · rw [cellPlace, ite_eq_right (show ¬ t.2.1 < 9 by omega),
      ite_eq_right (show ¬ t.2.1 < 9 + Words.count p app.toAppShape by omega)]
    unfold MemoryApp.viewEnv
    rw [ite_eq_right (show ¬ t.2.1 = 0 by omega), ite_eq_left hlo]

/-- On cells that read the view, the joined block of `n ≥ 1` steps refines the joined application
with `n` calls a witness: the whole-run block's refinement, with each copy of the cells holding on
its step's decoded view. -/
theorem joined_refines (plan : Plan) (app : PortApp plan.toGeometry) (C : CellBlock Q)
    (valid : plan.toGeometry.FieldValid) (reads : C.ReadsView plan.toGeometry app) (hn : 0 < n) :
    StepRefines (context plan) (MemoryApp.joinedModel plan.toGeometry app C)
      (blockBinding plan.toGeometry app) n (fieldModulus - 1)
      (joined plan.toGeometry app n C).valid (joined plan.toGeometry app n C).step
      (joinedRead plan.toGeometry app n C) (RunReach plan.toGeometry) where
  start := (RunApp.refines plan app valid).start
  opens z ω hv :=
    (block_refines n plan app valid hn).opens z _ ((joined_valid_iff _ app n C z ω).mp hv).1
  holds z ω hv reach budget := by
    obtain ⟨hb, hc⟩ := (joined_valid_iff _ app n C z ω).mp hv
    have copiesHold :=
      (MemoryApp.copiesBy_holds _ C (fun l t ht => (reads l t ht).1) _ n).1.mp hc
    obtain ⟨sound, step⟩ := block_sound _ app n z _ hb
    obtain ⟨h, r⟩ := blockRead_holds n (ctx := context plan)
      (model := MemoryApp.joinedModel plan.toGeometry app C) (Reach := RunReach plan.toGeometry)
      (b := blockBinding plan.toGeometry app) hn
      (f := fun k => RunApp.read plan.toGeometry app
        (stepWords plan.toGeometry app n (memoryPart _ app n C ω) k))
      (fun j hj r i => by
        obtain ⟨h, r'⟩ := (RunApp.refines plan app valid).holds _ _ (sound j hj) r i
        refine ⟨⟨rfl, h.count, h.invoke, ?_⟩, r'⟩
        have rows := (sound j hj).1
        show (MemoryApp.joinedModel _ app C).Step _ _ _ ∧ _ = _
        refine ⟨Or.inl ⟨(RunApp.decode _ app
            (stepWords _ app n (memoryPart _ app n C ω) j)).view, rfl, rfl,
          fun i => rows.toOpRows.wellFormed _ i,
          (RunApp.ports_ops _ (RunApp.decode _ app
            (stepWords _ app n (memoryPart _ app n C ω) j))).symm,
          h.application.1, _, copy_viewEnv _ app n C reads (by omega) z ω (copiesHold j hj)⟩, rfl⟩)
      (fun j => by
        have link := stepOf_link plan.toGeometry app n
          (words plan.toGeometry app n (memoryPart _ app n C ω)) j
        exact Prod.ext link.1 link.2) reach budget
    refine ⟨⟨?_, h.count, h.invoke, h.application⟩, r⟩
    have output := RunStep.chain_output (fun k => RunApp.read plan.toGeometry app
      (stepWords plan.toGeometry app n (memoryPart _ app n C ω) k)) (n - 1)
    funext j
    rw [show (joined plan.toGeometry app n C).step z ω j =
        (block plan.toGeometry app n).step z (memoryPart _ app n C ω) j from rfl, step j,
      RunApp.step_eq,
      show (joinedRead plan.toGeometry app n C ω).appOut = _ from congrArg Prod.fst output,
      show (joinedRead plan.toGeometry app n C ω).carryOut = _ from congrArg Prod.snd output]
    rfl

/-- The run's open reads the first joined witness's whole-run part's step `0`'s proposal words. -/
theorem proposalOf_joinedRead (C : CellBlock Q) (ω : Fin (4 + (joined p app n C).k) → F)
    (ws : List (Fin (4 + (joined p app n C).k) → F)) :
    Protocols.Memory.WholeRun.proposalOf (joinedRead p app n C) (ω :: ws) =
      some (RunApp.decode p app (stepWords p app n (memoryPart p app n C ω) 0)).proposals := by
  rw [← proposalOf_blockRead p app n _ (ws.map (memoryPart p app n C))]
  show _ = Protocols.Memory.WholeRun.proposalOf _ ((ω :: ws).map (memoryPart p app n C))
  simp only [Protocols.Memory.WholeRun.proposalOf, Protocols.Memory.WholeRun.callsOf,
    List.flatMap_map, joinedRead]

/-! ### The cells Rust attaches -/

/-- The whole-run block's cells. -/
def memoryCells : CellBlock Q :=
  MemoryApp.blockCells (block p app n)

/-- The joined cells Rust attaches: the whole-run block's cells, then the `n` copies of the cells
`C` on the joined block's columns, their rows after the whole-run block's used rows. -/
def joinCells (C : CellBlock Q) : CellBlock Q :=
  MemoryApp.joinOf (memoryCells p app n) (copies p app n C)

/-- The block the whole-run block's cells define and the whole-run block have the same own
columns, used rows, valid witnesses and next state. -/
theorem memoryCells_block :
    (memoryCells p app n).k = (block p app n).k ∧
      (memoryCells p app n).used = (block p app n).rows.length ∧
      ∀ z ω, ((Block.ofCells (memoryCells p app n) : Block Q 4).valid z ω ↔
          (block p app n).valid z ω) ∧
        (Block.ofCells (memoryCells p app n) : Block Q 4).step z ω = (block p app n).step z ω :=
  MemoryApp.blockCells_block (block p app n)

/-- The whole-run block's cells meet Rust's assembler's invariants. -/
theorem memoryCells_wellFormed : (memoryCells p app n).WellFormed 4 :=
  MemoryApp.blockCells_wellFormed (block p app n)

/-- The block the joined cells define and the joined block have the same own columns, used rows,
valid witnesses and next state. -/
theorem joinCells_joined (C : CellBlock Q) :
    (joinCells p app n C).k = (joined p app n C).k ∧
      (joinCells p app n C).used = (joined p app n C).rows.length ∧
      ∀ z ω, ((Block.ofCells (joinCells p app n C) : Block Q 4).valid z ω ↔
          (joined p app n C).valid z ω) ∧
        (Block.ofCells (joinCells p app n C) : Block Q 4).step z ω = (joined p app n C).step z ω := by
  refine ⟨rfl, ?_, fun z ω => ⟨?_, rfl⟩⟩
  · have h1 : (joinCells p app n C).used =
        (memoryCells p app n).used + (copies p app n C).used := rfl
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
        MemoryApp.joinOf_holds _ _ (MemoryApp.blockCells_row _) _
    _ ↔ (block p app n).valid z (memoryPart p app n C ω) ∧
          (copies p app n C).Holds ((joined p app n C).env z ω) := by
        rw [memoryCells, MemoryApp.blockCells_holds _ _ (Block.env_zero (joined p app n C) z ω), hz]
        rfl
    _ ↔ (joined p app n C).valid z ω := (joined_valid_iff p app n C z ω).symm

/-- With no application cells, the joined cells meet Rust's assembler's invariants. -/
theorem joinCells_noCells : (joinCells p app n MemoryApp.noCells).WellFormed 4 := by
  have empty : ∀ m l, (MemoryApp.copiesBy (cellPlace p app n MemoryApp.noCells)
      MemoryApp.noCells m).mats l = [] := by
    intro m l
    induction m with
    | zero => rfl
    | succ m ih =>
      show _ ++ _ = []
      rw [ih]
      rfl
  have sizes := MemoryApp.copiesBy_sizes (cellPlace p app n MemoryApp.noCells) MemoryApp.noCells n
  intro l
  obtain ⟨chain, cells⟩ := memoryCells_wellFormed p app n l
  show ((memoryCells p app n).mats l ++ ((copies p app n MemoryApp.noCells).mats l).map _).IsChain _ ∧
    ∀ t ∈ (memoryCells p app n).mats l ++ ((copies p app n MemoryApp.noCells).mats l).map _,
      t.2.2 ≠ 0 ∧ t.2.1 < 1 + 4 + 4 + ((memoryCells p app n).k + (copies p app n MemoryApp.noCells).k) ∧
        t.1 < (memoryCells p app n).used + (copies p app n MemoryApp.noCells).used
  rw [copies, empty, List.map_nil, List.append_nil, sizes.1, sizes.2]
  simp only [MemoryApp.noCells, Nat.mul_zero, Nat.add_zero]
  exact ⟨chain, cells⟩

/-- The copies of the pad's row, one a step: copy `k` on row `k`, on step `k`'s column for operation
slot 0's pad, in matrices 0, 1 and 2. -/
theorem copies_padCells (l : Fin 4) :
    (copies p app n (MemoryApp.padCells p)).mats l = if l = 3 then [] else
      (List.range n).map fun k => (k, cellPlace p app n (MemoryApp.padCells p) k
        (9 + Words.op p 0 0), (1 : Fin Q)) := by
  unfold copies
  generalize cellPlace p app n (MemoryApp.padCells p) = place
  induction n with
  | zero => split_ifs <;> rfl
  | succ m ih =>
    show (MemoryApp.copiesBy place _ m).mats l ++ ((MemoryApp.placedBy (place m)
      (MemoryApp.padCells p)).mats l).map _ = _
    rw [ih, (MemoryApp.copiesBy_sizes place (MemoryApp.padCells p) m).2]
    by_cases hl : l = 3
    · simp [MemoryApp.placedBy, MemoryApp.padCells, hl]
    · simp [MemoryApp.placedBy, MemoryApp.padCells, hl, List.range_succ]

/-- With a slot, the joined cells of the pad's row meet Rust's assembler's invariants. -/
theorem joinCells_padCells (h : 0 < p.bOps) :
    (joinCells p app n (MemoryApp.padCells p)).WellFormed 4 := by
  have sizes : (copies p app n (MemoryApp.padCells p)).k = 0 ∧
      (copies p app n (MemoryApp.padCells p)).used = n := by
    obtain ⟨a, b⟩ := MemoryApp.copiesBy_sizes (cellPlace p app n (MemoryApp.padCells p))
      (MemoryApp.padCells p) n
    exact ⟨a.trans (by simp [MemoryApp.padCells]), b.trans (by simp [MemoryApp.padCells])⟩
  have place : ∀ k < n, cellPlace p app n (MemoryApp.padCells p) k (9 + Words.op p 0 0) <
      9 + (block p app n).k := by
    intro k hk
    have reads := MemoryApp.padCells_reads p app h 0 (0, 9 + Words.op p 0 0, 1)
      (by simp [MemoryApp.padCells])
    dsimp only at reads
    rw [Nat.add_sub_cancel_left] at reads
    rcases reads.2 with h0 | ⟨-, hsome⟩ | ⟨hlo, hhi⟩
    · omega
    · obtain ⟨m, hm⟩ := Option.isSome_iff_exists.mp hsome
      have hw := (MemoryApp.viewVar_spec p app hm).1
      have hg := RunWords.chained_lt p app.toAppShape (show k ≤ n - 1 by omega)
        (pull_viewVar p app hm)
      have hwk : wordCount p app n ≤ (block p app n).k := Nat.le_add_right _ _
      rw [cellPlace, ite_eq_right (show ¬ 9 + Words.op p 0 0 < 9 by omega),
        ite_eq_left (show 9 + Words.op p 0 0 < 9 + Words.count p app.toAppShape by omega),
        Nat.add_sub_cancel_left]
      exact Nat.add_lt_add_left (lt_of_lt_of_le hg hwk) 9
    · have : (MemoryApp.padCells p).k = 0 := rfl
      omega
  intro l
  obtain ⟨chain, cells⟩ := memoryCells_wellFormed p app n l
  show ((memoryCells p app n).mats l ++
      ((copies p app n (MemoryApp.padCells p)).mats l).map _).IsChain _ ∧
    ∀ t ∈ (memoryCells p app n).mats l ++ ((copies p app n (MemoryApp.padCells p)).mats l).map _,
      t.2.2 ≠ 0 ∧
        t.2.1 < 1 + 4 + 4 + ((memoryCells p app n).k + (copies p app n (MemoryApp.padCells p)).k) ∧
        t.1 < (memoryCells p app n).used + (copies p app n (MemoryApp.padCells p)).used
  rw [sizes.1, sizes.2, copies_padCells]
  have hk : (memoryCells p app n).k = (block p app n).k := rfl
  by_cases hl : l = 3
  · rw [ite_eq_left hl, List.map_nil, List.append_nil]
    exact ⟨chain, fun t ht => let c := cells t ht; ⟨c.1, by omega, by omega⟩⟩
  rw [ite_eq_right hl, List.map_map]
  refine ⟨List.Pairwise.isChain (List.pairwise_append.mpr ⟨chain.pairwise, ?_, ?_⟩), fun t ht => ?_⟩
  · refine List.pairwise_map.mpr (List.pairwise_lt_range.imp fun hab => Or.inl ?_)
    simp only [Function.comp_apply]
    omega
  · intro a ha b hb
    obtain ⟨k, -, rfl⟩ := List.mem_map.mp hb
    exact Or.inl (show a.1 < k + (memoryCells p app n).used by have := (cells a ha).2.2; omega)
  · rcases List.mem_append.mp ht with ht | ht
    · obtain ⟨c1, c2, c3⟩ := cells t ht
      exact ⟨c1, c2, by omega⟩
    · obtain ⟨k, hk', rfl⟩ := List.mem_map.mp ht
      rw [List.mem_range] at hk'
      refine ⟨show (1 : Fin Q) ≠ 0 by decide, ?_, ?_⟩
      · have := place k hk'
        simp only [Function.comp_apply]
        omega
      · simp only [Function.comp_apply]
        omega

/-- The block the whole-run block's cells define refines the whole-run step with `n ≥ 1` calls a
witness. -/
theorem memoryCells_refines (plan : Plan) (app : PortApp plan.toGeometry)
    (valid : plan.toGeometry.FieldValid) (hn : 0 < n) :
    StepRefines (context plan) app.model (blockBinding plan.toGeometry app) n (fieldModulus - 1)
      (Block.ofCells (memoryCells plan.toGeometry app n) : Block Q 4).valid
      (Block.ofCells (memoryCells plan.toGeometry app n) : Block Q 4).step
      (blockRead plan.toGeometry app n) (RunReach plan.toGeometry) :=
  have R := block_refines n plan app valid hn
  have h := (memoryCells_block plan.toGeometry app n).2.2
  ⟨R.start, fun z ω hv => R.opens z ω ((h z ω).1.mp hv),
    fun z ω hv reach budget => R.holds z ω ((h z ω).1.mp hv) reach budget⟩

/-- On cells that read the view, the block the joined cells define refines the joined application
with `n ≥ 1` calls a witness. -/
theorem joinCells_refines (plan : Plan) (app : PortApp plan.toGeometry) (C : CellBlock Q)
    (valid : plan.toGeometry.FieldValid) (reads : C.ReadsView plan.toGeometry app) (hn : 0 < n) :
    StepRefines (context plan) (MemoryApp.joinedModel plan.toGeometry app C)
      (blockBinding plan.toGeometry app) n (fieldModulus - 1)
      (Block.ofCells (joinCells plan.toGeometry app n C) : Block Q 4).valid
      (Block.ofCells (joinCells plan.toGeometry app n C) : Block Q 4).step
      (joinedRead plan.toGeometry app n C) (RunReach plan.toGeometry) :=
  have R := joined_refines n plan app C valid reads hn
  have h := (joinCells_joined plan.toGeometry app n C).2.2
  ⟨R.start, fun z ω hv => R.opens z ω ((h z ω).1.mp hv),
    fun z ω hv reach budget => R.holds z ω ((h z ω).1.mp hv) reach budget⟩

end RunBlock

end ProtogaLattice.Exec.Memory.WholeRun
