import W24PieceHistory
import W24ProfileRows

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium
open ProtogaLattice.Exec ProtogaLattice.Exec.Circuit
open ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Exec.IVC.HeterogeneousCreate
open ProtogaLattice.Exec.Memory
open ProtogaLattice.Math
open ProtogaLattice.Akita.Fresh24.Profile (BooleanRowPattern boolean_row)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn
attribute [local irreducible] Circuit.CompactLane.slotFC
open Fin.CommRing

variable (C : Create)

def base (c : Fin 5) :=
  let r := C.runFor c
  Circuit.CompactLane.base r.colFits C.seed r.block r.spans

theorem compact_fits : ∀ c, Circuit.CompactLane.Fits (ℓz := Create.columns c)
    (C.runFor c).block (C.runFor c).spans := by
  intro c
  obtain ⟨r, k, spans, fit⟩ := (C.runFor c).laneFits
  rw [v1_laneFirstRow] at r
  rw [v1_laneFirstColumn] at k
  refine ⟨le_trans (Nat.add_le_add_right (show Circuit.CompactLane.firstRow ≤ v1LaneFirstRow by decide) _) r,
    le_trans (Nat.add_le_add_right (show Circuit.CompactLane.firstColumn ≤ v1LaneFirstColumn by decide) _) k,
    spans, le_trans ?_ fit⟩
  unfold spanElements Circuit.CompactLane.firstColumn v1LaneFirstColumn
  omega

private theorem matrix_bound {n m : ℕ} (rs : List (Row fieldModulus)) (l : Fin 4)
    (cell : FqCell fieldModulus n m) (h : cell ∈ (linkedCCS n 4 rs m).mats l) :
    cell.row.val < 8 + rs.length := by
  fin_cases l <;> have le := (Poseidon2.row_mem_formRows (k := 0) h).2 <;>
    simpa only [List.length_map, List.length_append, linkRows, List.length_range, zero_add] using le

theorem compact_rows (c : Fin 5) (l : Fin 4) (cell) (h : cell ∈ (lanes C c).dk.cs.mats l) :
    cell.row.val < Circuit.CompactLane.firstRow + (C.runFor c).block.rows.length := by
  let X := base C c
  have le := matrix_bound
    (assemble (Circuit.CompactLane.rowsOf X (C.runFor c).colFits) (laneZiColumn X)
      (Circuit.CompactLane.slotEnd X (C.runFor c).colFits) X.app) l cell h
  rw [assemble, List.length_append, List.length_map, ← Nat.add_assoc,
    Circuit.CompactLane.firstRow_eq _ _ rfl rfl] at le
  exact le

theorem compact_terms (c : Fin 5) (t) (h : t ∈ (lanes C c).dk.cs.terms) :
    t.2 ≠ [] ∧ t.2.length ≤ 7 := by
  change t ∈ [(1, [0, 1]), (-1, [2]), (1, [3, 3, 3, 3, 3, 3, 3])] at h
  simp only [List.mem_cons, List.not_mem_nil, or_false] at h
  rcases h with rfl | rfl | rfl <;> decide

theorem compact_direct (c : Fin 5) : DirectLayout (ℓ₀ := 6) (lanes C c) := by
  refine ⟨rfl, ?_, ?_⟩
  · intro col
    let w := spanWidth (Create.columns c) (2 ^ 19) 64 41 Circuit.CompactLane.firstColumn (C.runFor c).spans col
    change w = 0 ∨ w = 1 ∨ w = 41
    unfold w spanWidth
    split
    · unfold spanPlace
      split
      · exact .inl rfl
      split
      · exact .inr (.inr rfl)
      split
      · rename_i s _
        cases s
        · exact .inr (.inl rfl)
        · exact .inr (.inr rfl)
      · exact .inl rfl
    · exact .inl rfl
  · intro col h
    have hh := of_decide_eq_true (Finset.mem_filter.mp h).2
    change 0 < (binEquiv (Create.columns c) col).val ∧ (binEquiv (Create.columns c) col).val ≤ 4 + 4 at hh
    let w := spanWidth (Create.columns c) (2 ^ 19) 64 41 Circuit.CompactLane.firstColumn (C.runFor c).spans col
    change w = 0 ∨ w = 41
    unfold w spanWidth
    split
    · right
      rw [spanPlace, ite_eq_right hh.1.ne', ite_eq_left (hh.2.trans_lt (by decide))]
    · exact .inl rfl

def columns (c : Fin 5) := Circuit.CompactLane.firstColumn + (C.runFor c).block.k

theorem live_column (c : Fin 5) (col : Fin (Create.columns c) → Bool)
    (lane : (lanes C c).lay.span.width col = 1) :
    (binEquiv (Create.columns c) col).val < columns C c := by
  change spanWidth (Create.columns c) (2 ^ 19) 64 41 Circuit.CompactLane.firstColumn (C.runFor c).spans col = 1 at lane
  unfold spanWidth at lane
  split at lane
  · have p := spanPlace_cases (Nat.lt_of_lt_of_eq Nat.zero_lt_one lane.symm)
    rcases p with ⟨_, h, _⟩ | ⟨_, s, hs, _⟩
    · exact h.trans_le (Nat.le_add_right _ _)
    · have h := List.getElem?_eq_some_iff.mp hs
      obtain ⟨inside, _⟩ := h
      rw [(compact_fits C c).2.2.1] at inside
      unfold columns
      omega
  · contradiction

open scoped Classical
noncomputable section

def Uncovered (c : Fin 5) (col : Fin (Create.columns c) → Bool) : Prop :=
  (lanes C c).lay.span.width col = 1 ∧
    ¬ BooleanRowPattern (lanes C c).dk.cs (binEquiv _ col)

def keep (c : Fin 5) (i : ℕ) : Bool :=
  decide (∃ col, (binEquiv (Create.columns c) col).val = i ∧ Uncovered C c col)

theorem keep_iff (c : Fin 5) (col : Fin (Create.columns c) → Bool) :
    keep C c (binEquiv _ col).val = true ↔ Uncovered C c col := by
  simp only [keep, decide_eq_true_eq, Fin.val_inj, EmbeddingLike.apply_eq_iff_eq,
    exists_eq_left]

def direct : DirectProfile (lanes C) where
  direct := compact_direct C
  wVars := 24
  chunkVars := 15
  chunkOffset := ![0, 113, 226, 339, 452]
  directCols := columns C
  isLane := keep C
  boolCovered_sound := by
    intro c z sat one col _ lane off
    have row : BooleanRowPattern (lanes C c).dk.cs (binEquiv _ col) := by
      by_contra no
      exact Bool.false_ne_true (off.symm.trans ((keep_iff C c col).mpr ⟨lane, no⟩))
    exact boolean_row rfl row z sat one

private theorem placed (k : ℕ) (r : Row fieldModulus) :
    (r.place (1 + 4 + 4 + k) (blockColumn 4 17 91763)).DependsBelow (91763 + k) := by
  have dep (f : Lin fieldModulus) :
      (f.place (1 + 4 + 4 + k) (blockColumn 4 17 91763)).DependsBelow (91763 + k) := by
    intro a b same
    rw [Lin.eval_place, Lin.eval_place]
    apply congrArg f.eval
    funext j
    unfold placedEnv
    split
    · rfl
    split
    · apply same
      unfold blockColumn
      split <;> omega
    · rfl
  unfold Row.DependsBelow
  exact ⟨dep r.a, dep r.b, dep r.c, dep r.s⟩

private theorem linked_bound {n m k : ℕ} (rs : List (Row fieldModulus)) (hk : 91772 + k ≤ m)
    (dep : ∀ r ∈ rs, r.DependsBelow (91763 + k)) (l : Fin 4) (cell : FqCell fieldModulus n m)
    (h : cell ∈ (linkedCCS n 4 rs m).mats l) : cell.col.val < 91772 + k := by
  unfold linkedCCS at h
  rw [compile_eq, compileCells_padCols hk (by omega)] at h
  · obtain ⟨cell', _, rfl⟩ := List.mem_map.mp h
    exact cell'.col.isLt
  · intro r hr
    rcases List.mem_append.mp hr with hr | hr
    · exact (linkRows_dependsBelow 4 r hr).mono (by omega)
    · obtain ⟨r', mem, rfl⟩ := List.mem_map.mp hr
      exact ((dep r' mem).shift (1 + 4 + 4)).mono (by omega)

theorem cell_lt (c : Fin 5) (l : Fin 4) (cell) (h : cell ∈ (lanes C c).dk.cs.mats l) :
    cell.col.val < columns C c := by
  let X := base C c
  have endSlot : Circuit.CompactLane.slotEnd X (C.runFor c).colFits = 91763 := by
    have hh := Circuit.CompactLane.firstColumn_eq X (C.runFor c).colFits rfl rfl
    unfold Circuit.CompactLane.firstColumn at hh
    omega
  refine linked_bound
    (assemble (Circuit.CompactLane.rowsOf X (C.runFor c).colFits) (laneZiColumn X)
      (Circuit.CompactLane.slotEnd X (C.runFor c).colFits) X.app)
    (compact_fits C c).2.1 ?_ l cell h
  intro r hr
  rcases List.mem_append.mp hr with hr | hr
  · have dep := Circuit.CompactLane.rowsOf_dependsBelow X (C.runFor c).colFits r hr
    rw [endSlot] at dep
    exact dep.mono (Nat.le_add_right _ _)
  · obtain ⟨r', _, rfl⟩ := List.mem_map.mp hr
    rw [endSlot]
    exact placed _ _

theorem mapped (c : Fin 5) (l : Fin 4) (cell) (h : cell ∈ (lanes C c).dk.cs.mats l)
    (nonconstant : cell.col.val ≠ 0) :
    1 ≤ (lanes C c).lay.span.width ((binEquiv _).symm cell.col) := by
  have fit := compact_fits C c
  apply spanLayoutC_width_pos _ (by decide) _ fit.2.2.2
  · rw [Ne, ← binEquiv_eq_zero_iff, Equiv.apply_symm_apply]
    exact nonconstant
  · rw [Equiv.apply_symm_apply, fit.2.2.1]
    exact cell_lt C c l cell h

theorem degree (c : Fin 5) : (lanes C c).dk.cs.degree = 7 := rfl

#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.compact_fits
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.compact_rows
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.compact_terms
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.compact_direct
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.columns
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.live_column
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.keep_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.direct
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.cell_lt
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.mapped
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium.degree

end
end ProtogaLattice.Akita.Fresh24.Pieces.V2.Medium
