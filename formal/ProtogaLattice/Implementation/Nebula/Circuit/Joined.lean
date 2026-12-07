import ProtogaLattice.Implementation.Nebula.Circuit.LaneBlock
import ProtogaLattice.Implementation.Circuits.Assembly.Assembly

/-!
# The memory block of `n` steps joined to `n` copies of an application's cells

Decision records: `paper/decisions/DR-030-hybrid-encoding.md`, unit H7b2,
`paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 7. An application whose circuit Rust
attaches, such as Starstream's converted segment, joins the memory block as cells
(`Circuit.CellBlock`) on one step's view, and the block of `n` steps takes `n` copies of them, copy
`k` on step `k`'s view. Their rows come after the memory block's, and their own columns after the
memory block's. Lean never sees the cells.

* `MemoryApp.viewVar`: the view variable (`AppView.env`) of a step's witness word: the
  application's words and every operation slot's words.
* `CellBlock.ReadsView`: the cells lie on their used rows and read only column `0`, the columns
  `9 + w` of a step's view and their own columns, which follow the step's words.
* `MemoryApp.joinOf`: cells, then other cells with their rows after the first's.
* `MemoryApp.cellPlace`, `MemoryApp.copies`: copy `k` of the cells on step `k`'s words, its own
  columns after the memory block's and the copies' before it, its rows after theirs; and the `n`
  copies.
* `MemoryApp.joined`, `MemoryApp.joinedRead`: the joined block, and what its witness reads as,
  the memory block's.
* `MemoryApp.joinedModel`: a step of the application's model on the decoded view, its slots well
  formed, at which the cells hold with some values of their own columns, or an idle step.
* `MemoryApp.joined_valid_iff`, `MemoryApp.joined_next`, `MemoryApp.joined_refines`: the joined
  block's rows hold exactly when the memory block's and the copies' do, the forms of `z_{i+1}` give
  it on the joined block, and on cells that read the view the joined block refines the joined
  model with `n` invocations a witness in the form that `V1LaneMemory` takes.
* `MemoryApp.spans`, `MemoryApp.spans_fit`: the memory block's spans, a `lane` for each step's bit
  words, and each of those a bit in every valid witness. `MemoryApp.joined_fitsSpans`: the joined
  block fits the memory's spans and then the copies', when the copies' `lane` columns are small.
* `MemoryApp.v1LaneFits_spans`: the fit at v1 of the memory block and of the joined block on these
  spans, from the geometry's bit words and the blocks' sizes.
* `MemoryApp.noCells`, `MemoryApp.padCells`, `MemoryApp.padCells_valid`: no cells, and one row
  `pad · pad = pad` on operation slot 0's pad, which reads the view and holds on every valid
  memory witness extended by zeros (`MemoryApp.extend`).
* `FirstPlan.joined_nonvacuous`: on the first test plan's block of two steps both read the view
  and fit from `2^17` columns, and the pad's row holds on every valid memory witness.
-/

namespace ProtogaLattice.Exec.Memory

open ProtogaLattice.Protocols.Memory
open Circuit
open Fin.CommRing

local notation "Q" => fieldModulus

namespace MemoryApp

variable (p : Geometry) (app : PortApp p)

/-! ### The view -/

/-- The view variable of a step's witness word `w`, as `AppView.env` numbers them: the
application's words from `Words.memoryCount`, then the operation slots' words from
`Words.op p 0 0`; none for any other word. -/
def viewVar (w : ℕ) : Option ℕ :=
  if Words.memoryCount p ≤ w ∧ w < Words.count p app.toAppShape then some (w - Words.memoryCount p)
  else if Words.op p 0 0 ≤ w ∧ w < Words.initialStart p then
    some (AppView.slotStart app.toAppShape + (w - Words.op p 0 0))
  else none

/-- A view variable's witness word is one of a step's words, and the view reads it. -/
theorem viewVar_spec {w k : ℕ} (h : viewVar p app w = some k) :
    w < Words.count p app.toAppShape ∧ Words.appVar p app.toAppShape k = w := by
  have e112 : Words.op p 0 0 = 112 := by simp [Words.op]
  have hinit : Words.initialStart p ≤ Words.memoryCount p := by
    simp only [Words.initialStart, Words.memoryCount, Words.gatedWt,
      Words.start, Words.cnt, Words.scanProducts, Words.opsProducts, Words.segBits,
      Words.tsBits, Words.finalStart]
    omega
  have hcount : Words.count p app.toAppShape =
      Words.memoryCount p + AppView.slotStart app.toAppShape := by
    simp only [Words.count, AppView.slotStart]
    omega
  unfold viewVar at h
  rw [e112] at h
  by_cases h1 : Words.memoryCount p ≤ w ∧ w < Words.count p app.toAppShape
  · rw [ite_eq_left h1] at h
    cases h
    refine ⟨h1.2, ?_⟩
    unfold Words.appVar
    rw [ite_eq_left (show w - Words.memoryCount p < AppView.slotStart app.toAppShape by omega)]
    omega
  rw [ite_eq_right h1] at h
  by_cases h2 : 112 ≤ w ∧ w < Words.initialStart p
  · rw [ite_eq_left h2] at h
    obtain rfl := Option.some.inj h
    have hpos := Words.opWords_pos (p := p)
    have hlt : w - 112 < Words.opWords p * p.bOps := by
      have := h2.2
      unfold Words.initialStart at this
      rw [Nat.mul_comm]
      omega
    have hdm := Nat.div_add_mod' (w - 112) (Words.opWords p)
    have hslot := slotAt_slot (start := AppView.slotStart app.toAppShape)
      (Nat.div_lt_of_lt_mul hlt) (Nat.mod_lt (w - 112) hpos)
    rw [show AppView.slotStart app.toAppShape + (w - 112) / Words.opWords p * Words.opWords p +
        (w - 112) % Words.opWords p = AppView.slotStart app.toAppShape + (w - 112) by omega] at hslot
    refine ⟨show w < Words.count p app.toAppShape by omega, ?_⟩
    unfold Words.appVar
    rw [ite_eq_right (show ¬ AppView.slotStart app.toAppShape + (w - 112) <
      AppView.slotStart app.toAppShape by omega), hslot]
    simp only [Words.op]
    omega
  · rw [ite_eq_right h2] at h
    cases h

/-- A view variable's witness word is one of a step's words. -/
theorem viewVar_lt {w : ℕ} (h : (viewVar p app w).isSome) : w < Words.count p app.toAppShape := by
  obtain ⟨k, hk⟩ := Option.isSome_iff_exists.mp h
  exact (viewVar_spec p app hk).1

/-- The cells lie on their used rows and read only a step's view: each cell's column is the
constant's, `0`, the column `9 + w` of a step's witness word `w` with a view variable, or one of the
cells' own columns, which follow the step's words from `9 + Words.count`. -/
def _root_.ProtogaLattice.Exec.Circuit.CellBlock.ReadsView (C : CellBlock Q) : Prop :=
  ∀ l, ∀ t ∈ C.mats l, t.1 < C.used ∧ (t.2.1 = 0 ∨ (9 ≤ t.2.1 ∧ (viewVar p app (t.2.1 - 9)).isSome) ∨
    (9 + Words.count p app.toAppShape ≤ t.2.1 ∧ t.2.1 < 9 + Words.count p app.toAppShape + C.k))

/-! ### Cells in turn -/

/-- Cells `M`, then cells `C` with their rows after `M`'s used rows: `M`'s own columns and then
`C`'s, `M`'s used rows and then `C`'s. -/
def joinOf (M C : CellBlock Q) : CellBlock Q :=
  ⟨M.k + C.k, M.used + C.used, fun l => M.mats l ++ (C.mats l).map fun t => (t.1 + M.used, t.2)⟩

/-- Matrix `l` of the joined cells on row `r`: `M`'s on its used rows, and `C`'s on row `r − u`
after them, when every cell of `M` lies on one of its `u` used rows. -/
theorem joinOf_rowValue (M C : CellBlock Q) (hM : ∀ l, ∀ t ∈ M.mats l, t.1 < M.used) (l : Fin 4)
    (r : ℕ) (E : Circuit.Env Q) :
    (joinOf M C).rowValue l r E = if r < M.used then M.rowValue l r E else C.rowValue l (r - M.used) E := by
  unfold CellBlock.rowValue
  show (((M.mats l ++ (C.mats l).map fun t => (t.1 + M.used, t.2)).filter fun t => decide (t.1 = r)).map
    fun t => t.2.2 * E t.2.1).sum = _
  rw [List.filter_append, List.map_append, List.sum_append, List.filter_map, List.map_map]
  split_ifs with h
  · have hC : (C.mats l).filter ((fun t : ℕ × ℕ × Fin Q => decide (t.1 = r)) ∘
        fun t => (t.1 + M.used, t.2)) = [] :=
      List.filter_eq_nil_iff.mpr fun t _ => by simp only [Function.comp_apply, decide_eq_true_eq]; omega
    rw [hC, List.map_nil, List.sum_nil, add_zero]
  · have hM' : (M.mats l).filter (fun t => decide (t.1 = r)) = [] :=
      List.filter_eq_nil_iff.mpr fun t ht => by have := hM l t ht; simp only [decide_eq_true_eq]; omega
    rw [hM', List.map_nil, List.sum_nil, zero_add]
    congr 1
    rw [List.filter_congr fun t _ => show ((fun t : ℕ × ℕ × Fin Q => decide (t.1 = r)) ∘
        fun t : ℕ × ℕ × Fin Q => (t.1 + M.used, t.2)) t = decide (t.1 = r - M.used) by
      simp only [Function.comp_apply, decide_eq_decide]; omega]
    rfl

/-- The joined cells hold exactly when `M`'s and `C`'s do, when every cell of `M` lies on one of
its used rows. -/
theorem joinOf_holds (M C : CellBlock Q) (hM : ∀ l, ∀ t ∈ M.mats l, t.1 < M.used) (E : Circuit.Env Q) :
    (joinOf M C).Holds E ↔ M.Holds E ∧ C.Holds E := by
  unfold CellBlock.Holds
  simp only [joinOf_rowValue M C hM]
  constructor
  · intro h
    refine ⟨fun r hr => ?_, fun r hr => ?_⟩
    · have := h r (show r < M.used + C.used by omega)
      simp only [ite_eq_left hr] at this
      exact this
    · have := h (M.used + r) (show M.used + r < M.used + C.used by omega)
      simp only [ite_eq_right (show ¬ M.used + r < M.used by omega), Nat.add_sub_cancel_left] at this
      exact this
  · rintro ⟨h1, h2⟩ r hr
    split_ifs with h
    · exact h1 r h
    · exact h2 (r - M.used) (show r - M.used < C.used by change r < M.used + C.used at hr; omega)

/-- Cells on their used rows, then others on theirs, lie on the joined cells' used rows. -/
theorem joinOf_rows (M C : CellBlock Q) (hM : ∀ l, ∀ t ∈ M.mats l, t.1 < M.used)
    (hC : ∀ l, ∀ t ∈ C.mats l, t.1 < C.used) : ∀ l, ∀ t ∈ (joinOf M C).mats l, t.1 < (joinOf M C).used := by
  intro l t ht
  rcases List.mem_append.mp ht with ht | ht
  · have := hM l t ht
    show t.1 < M.used + C.used
    omega
  · obtain ⟨s, hs, rfl⟩ := List.mem_map.mp ht
    have := hC l s hs
    show s.1 + M.used < M.used + C.used
    omega

/-! ### The copies -/

variable (n : ℕ)

/-- Where copy `k` of the cells puts their column `c`: the constant on `0`, a step's word `w` on
step `k`'s word in the block, and own column `j` after the memory block's own columns and the
copies' before it. -/
def cellPlace (C : CellBlock Q) (k c : ℕ) : ℕ :=
  if c < 9 then c
  else if c < 9 + Words.count p app.toAppShape then 9 + Words.chained p app.toAppShape n k (c - 9)
  else 9 + (block p app n).k + k * C.k + (c - (9 + Words.count p app.toAppShape))

/-- Copy `k` of the cells: their cells on the columns `cellPlace k`, their own columns and their
used rows. -/
def placed (C : CellBlock Q) (k : ℕ) : CellBlock Q :=
  ⟨C.k, C.used, fun l => (C.mats l).map fun t => (t.1, cellPlace p app n C k t.2.1, t.2.2)⟩

/-- Copies `0, …, m − 1` of the cells, each after the one before it. -/
def copiesUpTo (C : CellBlock Q) : ℕ → CellBlock Q
  | 0 => ⟨0, 0, fun _ => []⟩
  | m + 1 => joinOf (copiesUpTo C m) (placed p app n C m)

/-- The `n` copies of the cells, copy `k` on step `k`'s view. -/
def copies (C : CellBlock Q) : CellBlock Q := copiesUpTo p app n C n

theorem copiesUpTo_sizes (C : CellBlock Q) : ∀ m,
    (copiesUpTo p app n C m).k = m * C.k ∧ (copiesUpTo p app n C m).used = m * C.used
  | 0 => ⟨by simp [copiesUpTo], by simp [copiesUpTo]⟩
  | m + 1 => by
    obtain ⟨hk, hu⟩ := copiesUpTo_sizes C m
    refine ⟨?_, ?_⟩
    · show (copiesUpTo p app n C m).k + C.k = _
      rw [hk]; ring
    · show (copiesUpTo p app n C m).used + C.used = _
      rw [hu]; ring

theorem copies_sizes (C : CellBlock Q) :
    (copies p app n C).k = n * C.k ∧ (copies p app n C).used = n * C.used :=
  copiesUpTo_sizes p app n C n

/-- Matrix `l` of copy `k` on row `r` is the cells' on the copy's columns. -/
theorem placed_rowValue (C : CellBlock Q) (k : ℕ) (l : Fin 4) (r : ℕ) (E : Circuit.Env Q) :
    (placed p app n C k).rowValue l r E = C.rowValue l r fun c => E (cellPlace p app n C k c) := by
  unfold CellBlock.rowValue placed
  rw [List.filter_map, List.map_map]
  rfl

/-- Cells that lie on their used rows hold as copies `0, …, m − 1` exactly when each copy holds,
and the copies' cells lie on their used rows. -/
theorem copiesUpTo_holds (C : CellBlock Q) (hC : ∀ l, ∀ t ∈ C.mats l, t.1 < C.used)
    (E : Circuit.Env Q) : ∀ m, ((copiesUpTo p app n C m).Holds E ↔
      ∀ k < m, C.Holds fun c => E (cellPlace p app n C k c)) ∧
      ∀ l, ∀ t ∈ (copiesUpTo p app n C m).mats l, t.1 < (copiesUpTo p app n C m).used
  | 0 => ⟨⟨fun _ k hk => absurd hk (Nat.not_lt_zero k), fun _ r hr => absurd hr (Nat.not_lt_zero r)⟩,
      fun l t ht => by simp [copiesUpTo] at ht⟩
  | m + 1 => by
    obtain ⟨ih, rows⟩ := copiesUpTo_holds C hC E m
    have hP : ∀ l, ∀ t ∈ (placed p app n C m).mats l, t.1 < (placed p app n C m).used := by
      intro l t ht
      obtain ⟨s, hs, rfl⟩ := List.mem_map.mp ht
      exact hC l s hs
    have placedHolds : (placed p app n C m).Holds E ↔ C.Holds fun c => E (cellPlace p app n C m c) := by
      unfold CellBlock.Holds
      simp only [placed_rowValue]
      rfl
    refine ⟨?_, joinOf_rows _ _ rows hP⟩
    show (joinOf _ _).Holds E ↔ _
    rw [joinOf_holds _ _ rows, ih, placedHolds]
    constructor
    · rintro ⟨h, h'⟩ k hk
      rcases Nat.lt_succ_iff_lt_or_eq.mp hk with hk | rfl
      · exact h k hk
      · exact h'
    · intro h
      exact ⟨fun k hk => h k (by omega), h m (by omega)⟩

/-! ### The joined block -/

/-- The memory block of `n` steps, then the `n` copies of the cells: its own columns, then theirs,
and its rows, then theirs. -/
def joined (C : CellBlock Q) : Block Q 4 :=
  ⟨(block p app n).k + (copies p app n C).k,
    (block p app n).rows ++ (Block.ofCells (copies p app n C) : Block Q 4).rows⟩

/-- The memory block's part of a joined witness: `z_{i+1}` and the memory block's own columns. -/
def memoryPart (C : CellBlock Q) (ω : Fin (4 + (joined p app n C).k) → F) :
    Fin (4 + (block p app n).k) → F :=
  fun i => ω ⟨i.val, by have := i.isLt; show i.val < 4 + ((block p app n).k + _); omega⟩

/-- A joined witness of a memory block's witness: its words, then `0` on the copies' own
columns. -/
def extend (C : CellBlock Q) (ω : Fin (4 + (block p app n).k) → F) :
    Fin (4 + (joined p app n C).k) → F :=
  fun i => if h : i.val < 4 + (block p app n).k then ω ⟨i.val, h⟩ else 0

/-- What a joined witness reads as: its memory part's decoding. -/
def joinedRead (C : CellBlock Q) (ω : Fin (4 + (joined p app n C).k) → F) :
    MemoryStep (Fin app.width → F) (Fin 42 → F) Digest :=
  blockRead p app n (memoryPart p app n C ω)

/-- The local assignment of a view and the cells' own columns, on the cells' columns: `1` on
column `0`, view variable `k` on the column `9 + w` of its witness word `w`, own column `j` on
`9 + Words.count + j`, and `0` elsewhere. -/
def viewEnv (v : AppView p app.toAppShape) (own : ℕ → F) : Circuit.Env Q := fun c =>
  if c = 0 then 1
  else if 9 + Words.count p app.toAppShape ≤ c then own (c - (9 + Words.count p app.toAppShape))
  else if 9 ≤ c then
    match viewVar p app (c - 9) with
    | some k => v.env k
    | none => 0
  else 0

/-- The joined application: a step of the application's model on the ports of a view whose input
and output words are the states and whose slots are well formed, at which the cells hold with some
values of their own columns; or an idle step, which keeps the state. -/
def joinedModel (C : CellBlock Q) : Application p (Fin app.width → F) where
  Step s ports s' :=
    (∃ v : AppView p app.toAppShape, v.appIn = s ∧ v.appOut = s' ∧ (∀ j, (v.ops j).WellFormed) ∧
      List.ofFn (fun j => (v.ops j).decode.port) = ports ∧ app.model.Step s ports s' ∧
      ∃ own : ℕ → F, C.Holds (viewEnv p app v own)) ∨
    (ports = idlePorts p ∧ s' = s)
  idle _ := Or.inr ⟨rfl, rfl⟩

/-! ### The joined block's rows -/

/-- The joined block's rows hold exactly when the memory block's hold on its part of the witness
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

/-- On a joined witness whose rows hold, the memory block's forms of `z_{i+1}` give it. -/
theorem joined_next (C : CellBlock Q) (z : Fin 4 → F) (ω : Fin (4 + (joined p app n C).k) → F)
    (hv : (joined p app n C).valid z ω) (k : Fin 4) :
    (nextForms p app n k).eval ((joined p app n C).env z ω) = (joined p app n C).step z ω k := by
  have hv' : RowsHold ((joined p app n C).env z ω)
      ((block p app n).rows ++ (Block.ofCells (copies p app n C) : Block Q 4).rows) := hv
  have spec := (program p app n).sound (checksStart p app n) ((joined p app n C).env z ω)
    (program_assumptions p app n) ((rowsHold_append _ _ _).mp hv').1
  rw [program, checks] at spec
  have h₂ := listFC_second _ _ _ spec
  rw [nextForms, nextStart, digestCheck_lanes _ _ _ h₂ k, Lin.eval_var,
    show 5 + k.val = 1 + 4 + (Fin.castAdd (joined p app n C).k k).val from by simp,
    (joined p app n C).env_witness z ω]
  rfl

/-- Cells read the same values at two assignments that agree on their columns. -/
theorem holds_congr (C : CellBlock Q) {E E' : Circuit.Env Q}
    (h : ∀ l, ∀ t ∈ C.mats l, E t.2.1 = E' t.2.1) (hE : C.Holds E) : C.Holds E' := by
  intro r hr
  have hv : ∀ l, C.rowValue l r E = C.rowValue l r E' := fun l => by
    unfold CellBlock.rowValue
    congr 1
    exact List.map_congr_left fun t ht => by rw [h l t (List.mem_of_mem_filter ht)]
  rw [← hv 0, ← hv 1, ← hv 2, ← hv 3]
  exact hE r hr

/-- Copy `k` of cells that read the view holds at the joined assignment exactly where the cells
hold at step `k`'s view and the copy's own columns. -/
theorem copy_viewEnv (C : CellBlock Q) (reads : C.ReadsView p app) {k : ℕ} (hk : k ≤ n - 1)
    (z : Fin 4 → F) (ω : Fin (4 + (joined p app n C).k) → F)
    (h : C.Holds fun c => (joined p app n C).env z ω (cellPlace p app n C k c)) :
    C.Holds (viewEnv p app (StepWitness.ofWords p app.toAppShape
      (wordOf (stepWords p app n (memoryPart p app n C ω) k))).view
      fun j => (joined p app n C).env z ω (9 + (block p app n).k + k * C.k + j)) := by
  refine holds_congr C (fun l t ht => ?_) h
  have hwk : wordCount p app n ≤ (block p app n).k := Nat.le_add_right _ _
  rcases (reads l t ht).2 with h0 | ⟨h9, hsome⟩ | ⟨hlo, hhi⟩
  · rw [h0]
    show (joined p app n C).env z ω (cellPlace p app n C k 0) = 1
    rw [cellPlace, ite_eq_left (by omega), Block.env_zero]
  · obtain ⟨m, hm⟩ := Option.isSome_iff_exists.mp hsome
    obtain ⟨hw, hvar⟩ := viewVar_spec p app hm
    have hg : Words.chained p app.toAppShape n k (t.2.1 - 9) < wordCount p app n :=
      Words.chained_lt p app.toAppShape hk hw
    rw [cellPlace, ite_eq_right (show ¬ t.2.1 < 9 by omega), ite_eq_left (show t.2.1 <
      9 + Words.count p app.toAppShape by omega)]
    have e1 := (joined p app n C).env_witness z ω ⟨4 + Words.chained p app.toAppShape n k (t.2.1 - 9), by
      show _ < 4 + ((block p app n).k + _); omega⟩
    rw [show 1 + 4 + (4 + Words.chained p app.toAppShape n k (t.2.1 - 9)) =
      9 + Words.chained p app.toAppShape n k (t.2.1 - 9) by omega] at e1
    rw [e1]
    unfold viewEnv
    rw [ite_eq_right (show ¬ t.2.1 = 0 by omega),
      ite_eq_right (show ¬ 9 + Words.count p app.toAppShape ≤ t.2.1 by omega), ite_eq_left h9, hm]
    simp only
    rw [env_appVar _ fun i hi => wordOf_past _ (by rw [stepOf_length]; exact hi), Function.comp_apply,
      hvar, wordOf_stepOf _ _ _ _ _ hw, List.getD_eq_getElem _ _ (by rw [words_length]; exact hg)]
    simp only [words, List.getElem_ofFn]
    rfl
  · rw [cellPlace, ite_eq_right (show ¬ t.2.1 < 9 by omega),
      ite_eq_right (show ¬ t.2.1 < 9 + Words.count p app.toAppShape by omega)]
    unfold viewEnv
    rw [ite_eq_right (show ¬ t.2.1 = 0 by omega), ite_eq_left hlo]

/-- On cells that read the view, the joined block of `n ≥ 1` steps refines the joined application
from the reachable carries with `n` invocations a witness, in the form that `V1LaneMemory` takes:
the memory block's refinement, with each copy of the cells holding on its step's decoded view. -/
theorem joined_refines (plan : Plan) (app : PortApp plan.toGeometry) (C : CellBlock Q)
    (valid : plan.toGeometry.FieldValid) (reads : C.ReadsView plan.toGeometry app) (hn : 0 < n) :
    Refines (context plan) (joinedModel plan.toGeometry app C) (blockBinding plan.toGeometry app) n
      (joined plan.toGeometry app n C).valid (joined plan.toGeometry app n C).step
      (joinedRead plan.toGeometry app n C) (Reach plan.toGeometry) where
  start := reach_startCarry
  opens z ω hv :=
    (block_refines n plan app valid hn).opens z _ ((joined_valid_iff _ app n C z ω).mp hv).1
  holds z ω hv reach := by
    obtain ⟨hb, hc⟩ := (joined_valid_iff _ app n C z ω).mp hv
    have copiesHold := ((copiesUpTo_holds _ app n C (fun l t ht => (reads l t ht).1) _ n).1.mp hc)
    obtain ⟨sound, step⟩ := block_sound _ app n z _ hb
    obtain ⟨h, r⟩ := blockRead_holds n hn (ctx := context plan)
      (model := joinedModel plan.toGeometry app C) (Reach := Reach plan.toGeometry)
      (b := blockBinding plan.toGeometry app)
      (f := fun k => read plan.toGeometry app (stepWords plan.toGeometry app n (memoryPart _ app n C ω) k))
      (fun j hj r => by
        obtain ⟨h, r'⟩ := (refines plan app valid).holds _ _ (sound j hj) r
        refine ⟨⟨rfl, h.count, h.invoke, ?_⟩, r'⟩
        have rows := (sound j hj).1
        show (joinedModel _ app C).Step _ _ _ ∧ _ = _
        refine ⟨Or.inl ⟨(decode _ app (stepWords _ app n (memoryPart _ app n C ω) j)).view, rfl, rfl,
          fun i => StepWitness.PolyRows.wellFormed _ rows.toPolyRows i,
          (ports_records _ (decode _ app (stepWords _ app n (memoryPart _ app n C ω) j)) _).symm,
          h.application.1, _, copy_viewEnv _ app n C reads (by omega) z ω (copiesHold j hj)⟩, rfl⟩)
      (fun j => by
        have link := stepOf_link plan.toGeometry app n (words plan.toGeometry app n (memoryPart _ app n C ω)) j
        exact Prod.ext link.1 link.2) reach
    refine ⟨⟨?_, h.count, h.invoke, h.application⟩, r⟩
    have output := MemoryStep.chain_output (fun k => read plan.toGeometry app
      (stepWords plan.toGeometry app n (memoryPart _ app n C ω) k)) (n - 1)
    funext j
    rw [show (joined plan.toGeometry app n C).step z ω j =
        (block plan.toGeometry app n).step z (memoryPart _ app n C ω) j from rfl, step j,
      show (joinedRead plan.toGeometry app n C ω).appOut = _ from congrArg Prod.fst output,
      show (joinedRead plan.toGeometry app n C ω).carryOut = _ from congrArg Prod.snd output]
    rfl

/-! ### Spans -/

/-- The bit words: every operation and scan slot's words, then the timestamp and segment bits. -/
def bitWords : ℕ := p.bOps * Words.opWords p + 2 * (p.bScan * p.scanWidth) + p.wTs + p.segWidth

/-- The spans of a step's memory words past its two carries: a `field` for each word before
the first operation slot, a `lane` for each bit word, and a `field` for each later memory
word. -/
def stepSpans : List Span :=
  List.replicate (Words.op p 0 0 - 84) .field ++ List.replicate (bitWords p) .lane ++
    List.replicate (Words.memoryCount p - Words.op p 0 0 - bitWords p) .field

/-- The spans of `k` own columns of a block of `n` steps from the first witness word: a `field`
for each carry word, each step's memory words past its carries as `stepSpans`, and a `field` for
every later column. -/
def spansOf (k : ℕ) : List Span :=
  List.replicate (42 * (n + 1)) .field ++ (List.replicate n (stepSpans p)).flatten ++
    List.replicate (k - 42 * (n + 1) - n * (Words.memoryCount p - 84)) .field

/-- The memory block's spans. -/
def spans : List Span := spansOf p n (block p app n).k

/-- The bit words end within the memory words, and a step's spans are its memory words past its
carries. -/
theorem bitWords_le : Words.op p 0 0 + bitWords p ≤ Words.memoryCount p ∧
    (stepSpans p).length = Words.memoryCount p - 84 ∧ (stepSpans p).count .lane = bitWords p ∧
    (stepSpans p).count .field = Words.memoryCount p - 84 - bitWords p := by
  have hm : Words.op p 0 0 + bitWords p ≤ Words.memoryCount p := by
    simp only [bitWords, Words.op, Words.memoryCount, Words.gatedWt, Words.start,
      Words.cnt, Words.scanProducts, Words.opsProducts, Words.segBits, Words.tsBits,
      Words.finalStart, Words.initialStart]
    omega
  have e112 : Words.op p 0 0 = 112 := by simp [Words.op]
  simp only [stepSpans, List.length_append, List.length_replicate, List.count_append,
    List.count_replicate]
  refine ⟨hm, by omega, by simp, by simp; omega⟩

/-- A block's words hold every carry and every step's memory words past its carries. -/
theorem chainCount_ge : 42 * (n + 1) + n * (Words.memoryCount p - 84) ≤ wordCount p app n := by
  have := Words.memoryCount_ge p
  have hc : Words.count p app.toAppShape =
      Words.memoryCount p + 2 * app.toAppShape.width + app.toAppShape.aux := rfl
  cases n with
  | zero => simp only [wordCount, Words.chainCount, Nat.zero_sub, Nat.zero_mul]; omega
  | succ m =>
    obtain ⟨-, -, -, -, h5⟩ := Words.chained_le p app.toAppShape (n := m + 1) (k := 0) (Nat.zero_le _)
    simp only [wordCount, Words.chainCount]
    rw [h5]
    simp only [Nat.add_sub_cancel]
    rw [show (Words.memoryCount p - 84) * m = m * (Words.memoryCount p - 84) from Nat.mul_comm _ _,
      Nat.add_mul, Nat.one_mul]
    omega

/-- The memory block's spans: one an own column, `n · bitWords` of them `lane`s and the others
`field`s. -/
theorem spans_counts : (spans p app n).length = (block p app n).k ∧
    (spans p app n).count .lane = n * bitWords p ∧
    (spans p app n).count .field = (block p app n).k - n * bitWords p := by
  obtain ⟨hm, hl, hlane, hel⟩ := bitWords_le p
  have hk : 42 * (n + 1) + n * (Words.memoryCount p - 84) ≤ (block p app n).k :=
    le_trans (chainCount_ge p app n) (Nat.le_add_right _ _)
  have e112 : Words.op p 0 0 = 112 := by simp [Words.op]
  have hsplit : n * (Words.memoryCount p - 84 - bitWords p) + n * bitWords p =
      n * (Words.memoryCount p - 84) := by
    rw [← Nat.mul_add]; congr 1; omega
  have hle : n * bitWords p ≤ n * (Words.memoryCount p - 84) := Nat.mul_le_mul_left _ (by omega)
  simp only [spans, spansOf, List.length_append, List.length_replicate, List.count_append,
    List.count_replicate, List.length_flatten, List.count_flatten, List.map_replicate,
    List.sum_replicate, smul_eq_mul, hl, hlane, hel]
  refine ⟨by omega, by simp, by simp; omega⟩

/-- A `lane` span of a block's spans is a step's bit word. -/
theorem getElem?_flatten_replicate {α : Type} (S : List α) {x : α} : ∀ {m j : ℕ},
    ((List.replicate m S).flatten)[j]? = some x →
      ∃ s < m, ∃ i < S.length, j = s * S.length + i ∧ S[i]? = some x
  | 0, j, h => by simp at h
  | m + 1, j, h => by
    rw [List.replicate_succ, List.flatten_cons] at h
    by_cases hj : j < S.length
    · rw [List.getElem?_append_left hj] at h
      exact ⟨0, by omega, j, hj, by simp, h⟩
    · rw [List.getElem?_append_right (by omega)] at h
      obtain ⟨s, hs, i, hi, heq, hx⟩ := getElem?_flatten_replicate S h
      exact ⟨s + 1, by omega, i, hi, by rw [Nat.add_mul, Nat.one_mul]; omega, hx⟩

theorem spansOf_lane {k j : ℕ} (h : (spansOf p n k)[j]? = some .lane) :
    ∃ s < n, ∃ i < bitWords p, j = 42 * (n + 1) + s * (Words.memoryCount p - 84) + 28 + i := by
  obtain ⟨hm, hl, -, -⟩ := bitWords_le p
  have e112 : Words.op p 0 0 = 112 := by simp [Words.op]
  unfold spansOf at h
  rw [List.append_assoc] at h
  by_cases h1 : j < 42 * (n + 1)
  · rw [List.getElem?_append_left (by simpa using h1), List.getElem?_replicate, ite_eq_left h1] at h
    cases h
  rw [List.getElem?_append_right (by simp; omega), List.length_replicate] at h
  by_cases h2 : j - 42 * (n + 1) < ((List.replicate n (stepSpans p)).flatten).length
  · rw [List.getElem?_append_left h2] at h
    obtain ⟨s, hs, i, hi, heq, hx⟩ := getElem?_flatten_replicate (stepSpans p) h
    rw [hl] at heq hi
    unfold stepSpans at hx
    rw [e112, List.append_assoc] at hx
    by_cases i1 : i < 112 - 84
    · rw [List.getElem?_append_left (by simpa using i1), List.getElem?_replicate, ite_eq_left i1] at hx
      cases hx
    rw [List.getElem?_append_right (by simp; omega), List.length_replicate] at hx
    by_cases i2 : i - (112 - 84) < bitWords p
    · exact ⟨s, hs, i - 28, by omega, by omega⟩
    · rw [List.getElem?_append_right (by simp; omega), List.length_replicate,
        List.getElem?_replicate] at hx
      split_ifs at hx
      cases hx
  · rw [List.getElem?_append_right (by omega), List.getElem?_replicate] at h
    split_ifs at h
    cases h

/-- Each bit word of a step is a bit, in every word vector whose polynomial rows hold: an
operation or scan slot's word (rows O1, S1 and the difference bits), a timestamp bit or a segment
bit. -/
theorem bitWord_isBit {j : ℕ} (lane : 112 ≤ j ∧ j < 112 + bitWords p) (v : ℕ → F)
    (rows : (StepWitness.ofWords p app.toAppShape v).PolyRows) : IsBit (v j) := by
  have slot : ∀ {start width count : ℕ}, 0 < width → start ≤ j → j < start + count * width →
      ∃ s < count, ∃ i < width, j = start + s * width + i := by
    intro start width count hw h1 h2
    refine ⟨(j - start) / width, Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; omega),
      (j - start) % width, Nat.mod_lt _ hw, ?_⟩
    have := Nat.div_add_mod' (j - start) width
    omega
  have hscan : 0 < p.scanWidth := by simp [Geometry.scanWidth]
  have scanMem : ∀ base i, i < p.scanWidth →
      v (base + i) ∈ (ScanSlotBits.ofWords p v base).lane := by
    intro base i hi
    simp only [ScanSlotBits.lane, ScanSlotBits.ofWords, Words.scanValue, Words.scanStamp,
      List.mem_append, List.mem_ofFn]
    by_cases h32 : i < 32
    · exact Or.inl ⟨⟨i, h32⟩, rfl⟩
    · refine Or.inr ⟨⟨i - 32, by simp only [Geometry.scanWidth] at hi; omega⟩, ?_⟩
      show v (base + (32 + (i - 32))) = v (base + i)
      congr 1
      omega
  have b := lane.2
  simp only [bitWords] at b
  by_cases r1 : j < 112 + p.bOps * Words.opWords p
  · obtain ⟨s, hs', i, hi, rfl⟩ := slot (count := p.bOps) Words.opWords_pos lane.1 r1
    rw [show 112 + s * Words.opWords p + i = Words.op p s i from rfl,
      ← OpSlotBits.word_ofWords v s hi]
    have hl : ∀ x ∈ (OpSlotBits.ofWords p v s).lane, IsBit x := rows.opsBits ⟨s, hs'⟩
    have hd : ∀ k, IsBit ((OpSlotBits.ofWords p v s).diff k) := rows.diffBits ⟨s, hs'⟩
    unfold OpSlotBits.word
    have L := @List.mem_append_left F
    have R := @List.mem_append_right F
    have C := @List.mem_cons_of_mem F
    split_ifs
    · exact hl _ (L _ (L _ (L _ (L _ (List.mem_cons_self ..)))))
    · exact hl _ (L _ (L _ (L _ (L _ (C _ (List.mem_cons_self ..))))))
    · exact hl _ (L _ (L _ (L _ (L _ (C _ (C _ (List.mem_cons_self ..)))))))
    · exact hl _ (L _ (L _ (L _ (R _ (List.mem_ofFn.mpr ⟨_, rfl⟩)))))
    · exact hl _ (L _ (L _ (R _ (List.mem_ofFn.mpr ⟨_, rfl⟩))))
    · exact hl _ (L _ (R _ (List.mem_ofFn.mpr ⟨_, rfl⟩)))
    · exact hl _ (R _ (List.mem_ofFn.mpr ⟨_, rfl⟩))
    · exact hd _
    · exact Or.inl rfl
  by_cases r2 : j < 112 + p.bOps * Words.opWords p + p.bScan * p.scanWidth
  · obtain ⟨s, hs', i, hi, rfl⟩ := slot (start := 112 + p.bOps * Words.opWords p)
      (count := p.bScan) hscan (by omega) r2
    have := rows.initialBits ⟨s, hs'⟩ (v (Words.initial p s 0 + i))
      (scanMem (Words.initial p s 0) i hi)
    rwa [show Words.initial p s 0 + i = 112 + p.bOps * Words.opWords p + s * p.scanWidth + i by
      simp only [Words.initial, Words.initialStart]; omega] at this
  by_cases r3 : j < 112 + p.bOps * Words.opWords p + 2 * (p.bScan * p.scanWidth)
  · obtain ⟨s, hs', i, hi, rfl⟩ := slot
      (start := 112 + p.bOps * Words.opWords p + p.bScan * p.scanWidth)
      (count := p.bScan) hscan (by omega) (by omega)
    have := rows.finalBits ⟨s, hs'⟩ (v (Words.final p s 0 + i)) (scanMem (Words.final p s 0) i hi)
    rwa [show Words.final p s 0 + i =
        112 + p.bOps * Words.opWords p + p.bScan * p.scanWidth + s * p.scanWidth + i by
      simp only [Words.final, Words.finalStart, Words.initialStart]; omega] at this
  by_cases r4 : j < 112 + p.bOps * Words.opWords p + 2 * (p.bScan * p.scanWidth) + p.wTs
  · have := rows.tsBits ⟨j - (112 + p.bOps * Words.opWords p + 2 * (p.bScan * p.scanWidth)),
      by omega⟩
    change IsBit (v (Words.tsBits p
      (j - (112 + p.bOps * Words.opWords p + 2 * (p.bScan * p.scanWidth))))) at this
    rwa [show Words.tsBits p (j - (112 + p.bOps * Words.opWords p + 2 * (p.bScan * p.scanWidth))) =
      j by simp only [Words.tsBits, Words.finalStart, Words.initialStart]; omega] at this
  · have := rows.segBits
      ⟨j - (112 + p.bOps * Words.opWords p + 2 * (p.bScan * p.scanWidth) + p.wTs), by omega⟩
    change IsBit (v (Words.segBits p
      (j - (112 + p.bOps * Words.opWords p + 2 * (p.bScan * p.scanWidth) + p.wTs)))) at this
    rwa [show Words.segBits p
        (j - (112 + p.bOps * Words.opWords p + 2 * (p.bScan * p.scanWidth) + p.wTs)) = j by
      simp only [Words.segBits, Words.tsBits, Words.finalStart, Words.initialStart]; omega] at this

/-- In every valid witness of the memory block, each own column on a `lane` span is a bit: a
step's operation or scan slot's word, timestamp bit or segment bit. -/
theorem spans_fit : (block p app n).FitsSpans (spans p app n) := by
  intro z ω hv j hj hs
  obtain ⟨s, hs', i, hi, rfl⟩ := spansOf_lane p n hs
  obtain ⟨hm, -, -, -⟩ := bitWords_le p
  have e112 : Words.op p 0 0 = 112 := by simp [Words.op]
  rw [e112] at hm
  have hw : 112 + i < Words.count p app.toAppShape := by simp only [Words.count]; omega
  have hchain : Words.chained p app.toAppShape n s (112 + i) =
      42 * (n + 1) + s * (Words.memoryCount p - 84) + 28 + i := by
    unfold Words.chained
    rw [ite_eq_right (show ¬ 112 + i < 84 by omega), ite_eq_left (show 112 + i < Words.memoryCount p by omega)]
    rw [Nat.mul_comm (Words.memoryCount p - 84) s]
    omega
  have hg : Words.chained p app.toAppShape n s (112 + i) < wordCount p app n :=
    Words.chained_lt p app.toAppShape (by omega) hw
  have e : ω ⟨4 + (42 * (n + 1) + s * (Words.memoryCount p - 84) + 28 + i), by omega⟩ =
      wordOf (stepWords p app n ω s) (112 + i) := by
    rw [wordOf_stepOf _ _ _ _ _ hw, hchain, List.getD_eq_getElem _ _ (by rw [words_length]; omega)]
    simp only [words, List.getElem_ofFn]
  rw [e]
  rcases bitWord_isBit p app (j := 112 + i) ⟨by omega, by omega⟩ _
    ((block_sound p app n z ω hv).1 s hs').1.toPolyRows with h | h <;> rw [h] <;> decide

/-- The joined block fits the memory block's spans, then the copies', when in every valid joined
witness each of the copies' own columns on a `lane` span is `−1`, `0` or `1`. -/
theorem joined_fitsSpans (C : CellBlock Q) (appSpans : List Span)
    (hA : ∀ z ω, (joined p app n C).valid z ω → ∀ j (hj : j < (copies p app n C).k),
      appSpans[j]? = some .lane →
      |centre (ω ⟨4 + (block p app n).k + j, by show _ < 4 + ((block p app n).k + _); omega⟩)| ≤ 1) :
    (joined p app n C).FitsSpans (spans p app n ++ appSpans) := by
  intro z ω hv j hj hs
  have hl := (spans_counts p app n).1
  by_cases hm : j < (block p app n).k
  · rw [List.getElem?_append_left (show j < (spans p app n).length by omega)] at hs
    exact spans_fit p app n z _ ((joined_valid_iff p app n C z ω).mp hv).1 j hm hs
  · change j < (block p app n).k + (copies p app n C).k at hj
    rw [List.getElem?_append_right (show (spans p app n).length ≤ j by omega), hl] at hs
    have := hA z ω hv (j - (block p app n).k) (by omega) hs
    have e : (⟨4 + j, by show 4 + j < 4 + ((block p app n).k + _); omega⟩ :
        Fin (4 + (joined p app n C).k)) =
        ⟨4 + (block p app n).k + (j - (block p app n).k), by
          show _ < 4 + ((block p app n).k + _); omega⟩ :=
      Fin.ext (show 4 + j = 4 + (block p app n).k + (j - (block p app n).k) by omega)
    rw [e]
    exact this

/-- The fit at v1 of the memory block on its spans, and of the joined block on the memory block's
spans and then the copies': the rows within `F'`'s room, the own columns within `2^{ℓz}`, one span
each, and the lanes of the `lane` spans, one each, and of the `field` spans, 41 each, within
`F'`'s room. -/
theorem v1LaneFits_spans {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (C : CellBlock Q) (appSpans : List Span) :
    (V1LaneFits h8 (block p app n) (spans p app n) ↔ (block p app n).rows.length ≤ 33460570 ∧
      97635 + (block p app n).k ≤ 2 ^ ℓz ∧
      n * bitWords p + 41 * ((block p app n).k - n * bitWords p) ≤ 29551438) ∧
    (V1LaneFits h8 (joined p app n C) (spans p app n ++ appSpans) ↔
      (block p app n).rows.length + n * C.used ≤ 33460570 ∧
      97635 + (block p app n).k + n * C.k ≤ 2 ^ ℓz ∧ appSpans.length = n * C.k ∧
      n * bitWords p + appSpans.count .lane +
        41 * ((block p app n).k - n * bitWords p + appSpans.count .field) ≤ 29551438) := by
  obtain ⟨hl, hlane, hel⟩ := spans_counts p app n
  obtain ⟨hck, hcu⟩ := copies_sizes p app n C
  have hrows : (joined p app n C).rows.length = (block p app n).rows.length + n * C.used := by
    simp [joined, Block.ofCells, hcu]
  have hk : (joined p app n C).k = (block p app n).k + n * C.k := by
    show (block p app n).k + (copies p app n C).k = _
    rw [hck]
  refine ⟨?_, ?_⟩
  · rw [v1LaneFits_room, hl, hlane, hel]
    exact ⟨fun ⟨a, b, _, d⟩ => ⟨a, b, d⟩, fun ⟨a, b, d⟩ => ⟨a, b, rfl, d⟩⟩
  · rw [v1LaneFits_room, hrows, hk, List.length_append, List.count_append, List.count_append, hl,
      hlane, hel]
    constructor
    · rintro ⟨a, b, c, d⟩
      exact ⟨a, by omega, by omega, by omega⟩
    · rintro ⟨a, b, c, d⟩
      exact ⟨a, by omega, by omega, by omega⟩

/-! ### Two blocks of cells -/

/-- No cells. -/
def noCells : CellBlock Q := ⟨0, 0, fun _ => []⟩

/-- One row on operation slot 0's pad, on its column `9 + Words.op p 0 0`: `pad · pad = pad`,
in matrices 0, 1 and 2. -/
def padCells : CellBlock Q := ⟨0, 1, fun l => if l = 3 then [] else [(0, 9 + Words.op p 0 0, 1)]⟩

/-- With a slot, the pad row reads the view, and each step's copy holds on every valid memory
witness: the step's pad is a bit, and a bit is its own square. -/
theorem padCells_valid (h : 0 < p.bOps) : (padCells p).ReadsView p app ∧
    ∀ z ω, (block p app n).valid z ω →
      (joined p app n (padCells p)).valid z (extend p app n (padCells p) ω) := by
  have e112 : Words.op p 0 0 = 112 := by simp [Words.op]
  obtain ⟨hm, -, -, -⟩ := bitWords_le p
  have hb : 0 < bitWords p := by
    have := Nat.mul_pos h (Words.opWords_pos (p := p))
    unfold bitWords
    omega
  have hw : Words.op p 0 0 < Words.count p app.toAppShape := by
    simp only [Words.count]
    omega
  have hpad : ∀ l, ∀ t ∈ (padCells p).mats l, t = (0, 9 + Words.op p 0 0, 1) := by
    intro l t ht
    by_cases hl : l = 3
    · simp [padCells, hl] at ht
    · simpa [padCells, hl] using ht
  refine ⟨fun l t ht => ?_, fun z ω hv => ?_⟩
  · obtain rfl := hpad l t ht
    refine ⟨show 0 < 1 by omega, Or.inr (Or.inl ⟨Nat.le_add_right _ _, ?_⟩)⟩
    show (viewVar p app (9 + Words.op p 0 0 - 9)).isSome = true
    have hpos := Words.opWords_pos (p := p)
    have hinit : Words.op p 0 0 < Words.initialStart p := by
      rw [e112]
      unfold Words.initialStart
      have : 0 < p.bOps * Words.opWords p := Nat.mul_pos h hpos
      omega
    unfold viewVar
    rw [ite_eq_right (show ¬ (Words.memoryCount p ≤ 9 + Words.op p 0 0 - 9 ∧
        9 + Words.op p 0 0 - 9 < Words.count p app.toAppShape) by omega),
      ite_eq_left (show Words.op p 0 0 ≤ 9 + Words.op p 0 0 - 9 ∧
        9 + Words.op p 0 0 - 9 < Words.initialStart p by omega)]
    rfl
  · have mp : memoryPart p app n (padCells p) (extend p app n (padCells p) ω) = ω := by
      funext i
      show (if h : i.val < 4 + (block p app n).k then ω ⟨i.val, h⟩ else 0) = ω i
      rw [dite_eq_left i.isLt]
    have rowsC : ∀ l, ∀ t ∈ (padCells p).mats l, t.1 < (padCells p).used := fun l t ht => by
      rw [hpad l t ht]; show 0 < 1; omega
    refine (joined_valid_iff p app n (padCells p) z _).mpr ⟨by rw [mp]; exact hv,
      ((copiesUpTo_holds p app n (padCells p) rowsC _ n).1.mpr fun k hk r hr => ?_)⟩
    have r0 : r = 0 := by simpa [padCells] using hr
    subst r0
    have pad := ((block_sound p app n z ω hv).1 k hk).1.toPolyRows.opsBits ⟨0, h⟩ _ (List.mem_cons_self ..)
    have hg : Words.chained p app.toAppShape n k (Words.op p 0 0) < wordCount p app n :=
      Words.chained_lt p app.toAppShape (by omega) hw
    have hwk : wordCount p app n ≤ (block p app n).k := Nat.le_add_right _ _
    have e : (joined p app n (padCells p)).env z (extend p app n (padCells p) ω)
        (cellPlace p app n (padCells p) k (9 + Words.op p 0 0)) =
        ((decode p app (stepWords p app n ω k)).ops ⟨0, h⟩).pad := by
      rw [cellPlace, ite_eq_right (show ¬ 9 + Words.op p 0 0 < 9 by omega),
        ite_eq_left (show 9 + Words.op p 0 0 < 9 + Words.count p app.toAppShape by omega),
        show 9 + Words.op p 0 0 - 9 = Words.op p 0 0 by omega]
      refine (congrArg ((joined p app n (padCells p)).env z (extend p app n (padCells p) ω))
        (show 9 + Words.chained p app.toAppShape n k (Words.op p 0 0) =
          1 + 4 + (4 + Words.chained p app.toAppShape n k (Words.op p 0 0)) by omega)).trans
        (((joined p app n (padCells p)).env_witness z _ ⟨4 + Words.chained p app.toAppShape n k
          (Words.op p 0 0), by show _ < 4 + ((block p app n).k + _); omega⟩).trans ?_)
      show (if h : 4 + Words.chained p app.toAppShape n k (Words.op p 0 0) < 4 + (block p app n).k then
        ω ⟨4 + Words.chained p app.toAppShape n k (Words.op p 0 0), h⟩ else 0) =
          wordOf (stepWords p app n ω k) (Words.op p 0 0)
      rw [dite_eq_left (show 4 + Words.chained p app.toAppShape n k (Words.op p 0 0) <
        4 + (block p app n).k by omega),
        wordOf_stepOf _ _ _ _ _ hw, List.getD_eq_getElem _ _ (by rw [words_length]; exact hg)]
      simp only [words, List.getElem_ofFn]
    have r1 : ∀ (E : Circuit.Env Q) (l : Fin 4), l ≠ 3 →
        (padCells p).rowValue l 0 E = E (9 + Words.op p 0 0) := by
      intro E l hl
      simp [CellBlock.rowValue, padCells, hl]
    have r3 : ∀ E : Circuit.Env Q, (padCells p).rowValue 3 0 E = 0 := by
      intro E
      simp [CellBlock.rowValue, padCells]
    rw [r1 _ 0 (by decide), r1 _ 1 (by decide), r1 _ 2 (by decide), r3, e]
    rcases pad with hp | hp <;> rw [hp] <;> rfl

end MemoryApp

/-! ### The first test plan -/

namespace FirstPlan

/-- Non-vacuity on the first test plan's block of its segment's two steps: no cells, and one row
on operation slot 0's pad, read the view, and the joined blocks fit v1's step from `2^17` columns
on the memory block's spans; the pad's row holds on every valid memory witness, so the joined
block has a valid witness wherever the memory block does. -/
theorem joined_nonvacuous {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (h17 : 17 ≤ ℓz) :
    MemoryApp.noCells.ReadsView geometry app ∧ (MemoryApp.padCells geometry).ReadsView geometry app ∧
    Circuit.V1LaneFits h8 (MemoryApp.joined geometry app 2 MemoryApp.noCells)
      (MemoryApp.spans geometry app 2 ++ []) ∧
    Circuit.V1LaneFits h8 (MemoryApp.joined geometry app 2 (MemoryApp.padCells geometry))
      (MemoryApp.spans geometry app 2 ++ []) ∧
    ∀ z ω, (MemoryApp.block geometry app 2).valid z ω →
      (MemoryApp.joined geometry app 2 (MemoryApp.padCells geometry)).valid z
        (MemoryApp.extend geometry app 2 (MemoryApp.padCells geometry) ω) := by
  have hbits : MemoryApp.bitWords geometry = 462 := by decide
  have fits : ∀ C : CellBlock Q, C.k = 0 → C.used ≤ 1 →
      Circuit.V1LaneFits h8 (MemoryApp.joined geometry app 2 C) (MemoryApp.spans geometry app 2 ++ []) := by
    intro C hk hu
    rw [(MemoryApp.v1LaneFits_spans geometry app 2 h8 C []).2, block_sized.1, block_sized.2, hbits, hk]
    refine ⟨by omega, le_trans (by norm_num) (Nat.pow_le_pow_right (by norm_num) h17), rfl, by simp⟩
  have pad := MemoryApp.padCells_valid geometry app 2 (by decide)
  refine ⟨fun l t ht => by simp [MemoryApp.noCells] at ht, pad.1, ?_, ?_, pad.2⟩
  · exact fits MemoryApp.noCells rfl (by decide)
  · exact fits (MemoryApp.padCells geometry) rfl (by decide)

end FirstPlan

end ProtogaLattice.Exec.Memory
