import ProtogaLattice.Implementation.Nebula.Circuit.MemorySize
import ProtogaLattice.Implementation.Circuits.Assembly.Assembly

/-!
# Cells joined to a block, and copies of an application's cells

Decision records: `paper/decisions/DR-030-hybrid-encoding.md`, unit H7b2,
`paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 7. An application whose circuit Rust
attaches, such as Starstream's converted segment, joins a memory block as cells
(`Circuit.CellBlock`) on one step's view, and a block of `n` steps takes `n` copies of them, copy
`k` on step `k`'s view. Their rows come after the block's, and their own columns after the
block's. Lean never sees the cells.

* `MemoryApp.viewVar`: the view variable (`AppView.env`) of a step's witness word: the
  application's words and every operation slot's words.
* `CellBlock.ReadsView`: the cells lie on their used rows and read only column `0`, the columns
  `9 + w` of a step's view and their own columns, which follow the step's words.
* `MemoryApp.joinOf`: cells, then other cells with their rows after the first's.
* `MemoryApp.placedBy`, `MemoryApp.copiesBy`: cells on other columns, and copies of them in turn,
  copy `k` on the columns `place k`, for any block's layout.
* `MemoryApp.viewEnv`, `MemoryApp.joinedModel`: the cells' assignment on a step's view, and the
  joined application, a step of the application's model on the decoded view, its slots well formed,
  at which the cells hold with some values of their own columns, or an idle step.
* `MemoryApp.noCells`, `MemoryApp.padCells`, `MemoryApp.padCells_reads`: no cells, and one row
  `pad · pad = pad` on operation slot 0's pad, which reads the view.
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

/-! ### Copies on placed columns -/

/-- The cells on the columns `place c`: their own columns and their used rows. -/
def placedBy (place : ℕ → ℕ) (C : CellBlock Q) : CellBlock Q :=
  ⟨C.k, C.used, fun l => (C.mats l).map fun t => (t.1, place t.2.1, t.2.2)⟩

/-- Copies `0, …, m − 1` of the cells, copy `k` on the columns `place k`, each after the one
before it. -/
def copiesBy (place : ℕ → ℕ → ℕ) (C : CellBlock Q) : ℕ → CellBlock Q
  | 0 => ⟨0, 0, fun _ => []⟩
  | m + 1 => joinOf (copiesBy place C m) (placedBy (place m) C)

theorem copiesBy_sizes (place : ℕ → ℕ → ℕ) (C : CellBlock Q) : ∀ m,
    (copiesBy place C m).k = m * C.k ∧ (copiesBy place C m).used = m * C.used
  | 0 => ⟨by simp [copiesBy], by simp [copiesBy]⟩
  | m + 1 => by
    obtain ⟨hk, hu⟩ := copiesBy_sizes place C m
    refine ⟨?_, ?_⟩
    · show (copiesBy place C m).k + C.k = _
      rw [hk]; ring
    · show (copiesBy place C m).used + C.used = _
      rw [hu]; ring

/-- Matrix `l` of the placed cells on row `r` is the cells' on the placed columns. -/
theorem placedBy_rowValue (place : ℕ → ℕ) (C : CellBlock Q) (l : Fin 4) (r : ℕ)
    (E : Circuit.Env Q) : (placedBy place C).rowValue l r E = C.rowValue l r fun c => E (place c) := by
  unfold CellBlock.rowValue placedBy
  rw [List.filter_map, List.map_map]
  rfl

/-- Cells that lie on their used rows hold as copies `0, …, m − 1` exactly when each copy holds on
its placed columns, and the copies' cells lie on their used rows. -/
theorem copiesBy_holds (place : ℕ → ℕ → ℕ) (C : CellBlock Q)
    (hC : ∀ l, ∀ t ∈ C.mats l, t.1 < C.used) (E : Circuit.Env Q) : ∀ m,
    ((copiesBy place C m).Holds E ↔ ∀ k < m, C.Holds fun c => E (place k c)) ∧
      ∀ l, ∀ t ∈ (copiesBy place C m).mats l, t.1 < (copiesBy place C m).used
  | 0 => ⟨⟨fun _ k hk => absurd hk (Nat.not_lt_zero k), fun _ r hr => absurd hr (Nat.not_lt_zero r)⟩,
      fun l t ht => by simp [copiesBy] at ht⟩
  | m + 1 => by
    obtain ⟨ih, rows⟩ := copiesBy_holds place C hC E m
    have hP : ∀ l, ∀ t ∈ (placedBy (place m) C).mats l, t.1 < (placedBy (place m) C).used := by
      intro l t ht
      obtain ⟨s, hs, rfl⟩ := List.mem_map.mp ht
      exact hC l s hs
    have placedHolds : (placedBy (place m) C).Holds E ↔ C.Holds fun c => E (place m c) := by
      unfold CellBlock.Holds
      simp only [placedBy_rowValue]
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

/-! ### Spans -/

/-- Entry `j` of `m` copies of `S` in turn is entry `i` of copy `s`, at `j = s · |S| + i`. -/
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

/-! ### Two blocks of cells -/

/-- No cells. -/
def noCells : CellBlock Q := ⟨0, 0, fun _ => []⟩

/-- One row on operation slot 0's pad, on its column `9 + Words.op p 0 0`: `pad · pad = pad`,
in matrices 0, 1 and 2. -/
def padCells : CellBlock Q := ⟨0, 1, fun l => if l = 3 then [] else [(0, 9 + Words.op p 0 0, 1)]⟩

/-- With a slot, the pad row reads the view. -/
theorem padCells_reads (h : 0 < p.bOps) : (padCells p).ReadsView p app := by
  have e112 : Words.op p 0 0 = 112 := by simp [Words.op]
  intro l t ht
  have ht : t = (0, 9 + Words.op p 0 0, 1) := by
    by_cases hl : l = 3
    · simp [padCells, hl] at ht
    · simpa [padCells, hl] using ht
  subst ht
  refine ⟨show 0 < 1 by omega, Or.inr (Or.inl ⟨Nat.le_add_right _ _, ?_⟩)⟩
  show (viewVar p app (9 + Words.op p 0 0 - 9)).isSome = true
  have hpos := Words.opWords_pos (p := p)
  have hm : Words.op p 0 0 < Words.memoryCount p := by
    simp only [Words.op, Words.memoryCount, Words.gatedWt, Words.start, Words.cnt,
      Words.scanProducts, Words.opsProducts, Words.segBits, Words.tsBits, Words.finalStart,
      Words.initialStart]
    omega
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

end MemoryApp

end ProtogaLattice.Exec.Memory
