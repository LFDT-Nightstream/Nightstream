import W24ProfileRows

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.Profile
open ProtogaLattice.Exec ProtogaLattice.Exec.Circuit
open ProtogaLattice.Exec.IVC.DirectFresh ThreeRunCreate
open ProtogaLattice.Exec.IVC.CompactLane.Direct.ThreeRun
open ProtogaLattice.Exec.Memory
open ProtogaLattice.Math
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn
attribute [local irreducible] Circuit.CompactLane.slotFC
open Fin.CommRing

variable (C : WholeRunClaims)

theorem compact_fits : Fits C := by
  intro c
  obtain ⟨r, k, spans, fit⟩ := (C.run c).laneFits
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

theorem compact_rows (c : Fin 3) (l : Fin 4) (cell) (h : cell ∈ (lanes (rows C) c).dk.cs.mats l) :
    cell.row.val < Circuit.CompactLane.firstRow + (C.run c).block.rows.length := by
  let X := base C c
  have le := matrix_bound
    (assemble (Circuit.CompactLane.rowsOf X (C.run c).colFits) (laneZiColumn X)
      (Circuit.CompactLane.slotEnd X (C.run c).colFits) X.app) l cell h
  rw [assemble, List.length_append, List.length_map, ← Nat.add_assoc,
    Circuit.CompactLane.firstRow_eq _ _ rfl rfl] at le
  exact le

theorem compact_terms (c : Fin 3) (t) (h : t ∈ (lanes (rows C) c).dk.cs.terms) :
    t.2 ≠ [] ∧ t.2.length ≤ 7 := by
  change t ∈ [(1, [0, 1]), (-1, [2]), (1, [3, 3, 3, 3, 3, 3, 3])] at h
  simp only [List.mem_cons, List.not_mem_nil, or_false] at h
  rcases h with rfl | rfl | rfl <;> decide

theorem compact_direct (c : Fin 3) : DirectLayout (ℓ₀ := 6) (lanes (rows C) c) := by
  refine ⟨rfl, ?_, ?_⟩
  · intro col
    let w := spanWidth (C.cols c) (2 ^ 19) 64 41 Circuit.CompactLane.firstColumn (C.run c).spans col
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
    change 0 < (binEquiv (C.cols c) col).val ∧ (binEquiv (C.cols c) col).val ≤ 4 + 4 at hh
    let w := spanWidth (C.cols c) (2 ^ 19) 64 41 Circuit.CompactLane.firstColumn (C.run c).spans col
    change w = 0 ∨ w = 41
    unfold w spanWidth
    split
    · right
      rw [spanPlace, ite_eq_right hh.1.ne', ite_eq_left (hh.2.trans_lt (by decide))]
    · exact .inl rfl

def columns (c : Fin 3) := Circuit.CompactLane.firstColumn + (C.run c).block.k

theorem live_column (c : Fin 3) (col : Fin (C.cols c) → Bool)
    (lane : (lanes (rows C) c).lay.span.width col = 1) :
    (binEquiv (C.cols c) col).val < columns C c := by
  change spanWidth (C.cols c) (2 ^ 19) 64 41 Circuit.CompactLane.firstColumn (C.run c).spans col = 1 at lane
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

def Uncovered (c : Fin 3) (col : Fin (C.cols c) → Bool) : Prop :=
  (lanes (rows C) c).lay.span.width col = 1 ∧
    ¬ BooleanRowPattern (lanes (rows C) c).dk.cs (binEquiv _ col)

def keep (c : Fin 3) (i : ℕ) : Bool :=
  decide (∃ col, (binEquiv (C.cols c) col).val = i ∧ Uncovered C c col)

theorem keep_iff (c : Fin 3) (col : Fin (C.cols c) → Bool) :
    keep C c (binEquiv _ col).val = true ↔ Uncovered C c col := by
  simp only [keep, decide_eq_true_eq, Fin.val_inj, EmbeddingLike.apply_eq_iff_eq,
    exists_eq_left]

def direct : DirectProfile (lanes (rows C)) where
  direct := compact_direct C
  wVars := 24
  chunkVars := 15
  chunkOffset := ![0, 108, 216]
  directCols := columns C
  isLane := keep C
  boolCovered_sound := by
    intro c z sat one col _ lane off
    have row : BooleanRowPattern (lanes (rows C) c).dk.cs (binEquiv _ col) := by
      by_contra no
      exact Bool.false_ne_true (off.symm.trans ((keep_iff C c col).mpr ⟨lane, no⟩))
    exact boolean_row rfl row z sat one

def chunks : Fin 3 → ℕ := ![108, 108, 53]

structure Size : Prop where
  uncovered : ∀ c, ∃ col, Uncovered C c col
  placement : ∀ c, (columns C c + 2 ^ 15 - 1) / 2 ^ 15 = chunks c
  rowBound : ∀ c, Circuit.CompactLane.firstRow + (C.run c).block.rows.length ≤
    2 ^ small512.n (small512.group c)

theorem minimal_cube (s : Size C) (c : Fin 3) :
    2 ^ (small512.n (small512.group c) - 1) < columns C c ∧
    columns C c ≤ 2 ^ small512.n (small512.group c) := by
  have h := s.placement c
  fin_cases c <;> norm_num [chunks, small512, Grouping.n, Grouping.group] at h ⊢ <;> omega

theorem packed (s : Size C) (c : Fin 3) :
    (direct C).chunkOffset c * 2 ^ (direct C).chunkVars + (direct C).directCols c ≤
      2 ^ (direct C).wVars := by
  have h := s.placement c
  change ![0, 108, 216] c * 2 ^ 15 + columns C c ≤ 2 ^ 24
  fin_cases c <;> norm_num [chunks] at h ⊢ <;> omega

theorem supported (s : Size C) : Supports (rows C) (direct C) small512 := by
  refine ⟨fun c l cell h => (compact_rows C c l cell h).trans_le (s.rowBound c),
    fun c t h => (compact_terms C c t h).1, ?_⟩
  intro c i hi
  change keep C c i = true at hi
  unfold keep at hi
  obtain ⟨col, rfl, lane, _⟩ := of_decide_eq_true hi
  exact ⟨rfl, (live_column C c col lane).trans_le (minimal_cube C s c).2⟩

def profile (s : Size C) : SmallProfile (rows C) where
  profile := direct C
  packed := packed C s
  support := supported C s
  hasUncovered := by
    intro c
    obtain ⟨col, h⟩ := s.uncovered c
    exact ⟨_, (keep_iff C c col).mpr h⟩
  arity := fun c t h => (compact_terms C c t h).2

def register (s : Size C) (input : IVC.CompactLane.Direct.ThreeRun.Input C) :
    IVC.CompactLane.Direct.ThreeRun.Registered :=
  ⟨⟨C, compact_fits C⟩, profile C s, input⟩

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

theorem cell_lt (c : Fin 3) (l : Fin 4) (cell) (h : cell ∈ (lanes (rows C) c).dk.cs.mats l) :
    cell.col.val < columns C c := by
  let X := base C c
  have endSlot : Circuit.CompactLane.slotEnd X (C.run c).colFits = 91763 := by
    have hh := Circuit.CompactLane.firstColumn_eq X (C.run c).colFits rfl rfl
    unfold Circuit.CompactLane.firstColumn at hh
    omega
  refine linked_bound
    (assemble (Circuit.CompactLane.rowsOf X (C.run c).colFits) (laneZiColumn X)
      (Circuit.CompactLane.slotEnd X (C.run c).colFits) X.app)
    (compact_fits C c).2.1 ?_ l cell h
  intro r hr
  rcases List.mem_append.mp hr with hr | hr
  · have dep := Circuit.CompactLane.rowsOf_dependsBelow X (C.run c).colFits r hr
    rw [endSlot] at dep
    exact dep.mono (Nat.le_add_right _ _)
  · obtain ⟨r', _, rfl⟩ := List.mem_map.mp hr
    rw [endSlot]
    exact placed _ _

theorem mapped (c : Fin 3) (l : Fin 4) (cell) (h : cell ∈ (lanes (rows C) c).dk.cs.mats l)
    (nonconstant : cell.col.val ≠ 0) :
    1 ≤ (lanes (rows C) c).lay.span.width ((binEquiv _).symm cell.col) := by
  have fit := compact_fits C c
  apply spanLayoutC_width_pos _ (by decide) _ fit.2.2.2
  · rw [Ne, ← binEquiv_eq_zero_iff, Equiv.apply_symm_apply]
    exact nonconstant
  · rw [Equiv.apply_symm_apply, fit.2.2.1]
    exact cell_lt C c l cell h

theorem degree (c : Fin 3) : (lanes (rows C) c).dk.cs.degree = 7 := rfl

theorem fresh_dimensions (s : Size C) (input : IVC.CompactLane.Direct.ThreeRun.Input C) :
    let r := register C s input
    ((r.batches 0).members, (r.batches 0).n, (r.batches 0).d) = (2, 22, 8) ∧
    ((r.batches 1).members, (r.batches 1).n, (r.batches 1).d) = (1, 21, 8) ∧
    r.profile.wVars = 24 ∧ r.profile.chunkVars = 15 ∧
    r.profile.chunkOffset = ![0, 108, 216] :=
  ⟨rfl, rfl, rfl, rfl, rfl⟩

def chunkCount (c : Fin 3) :=
  (columns C c + 2 ^ (direct C).chunkVars - 1) / 2 ^ (direct C).chunkVars

theorem contiguous (s : Size C) :
    (direct C).chunkOffset 0 = 0 ∧
    (direct C).chunkOffset 1 = (direct C).chunkOffset 0 + chunkCount C 0 ∧
    (direct C).chunkOffset 2 = (direct C).chunkOffset 1 + chunkCount C 1 ∧
    (direct C).chunkOffset 2 + chunkCount C 2 = 269 := by
  have count (c : Fin 3) : chunkCount C c = chunks c := s.placement c
  rw [count, count, count]
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem witness_cube (s : Size C) :
    let used := ((direct C).chunkOffset 2 + chunkCount C 2) * 2 ^ (direct C).chunkVars
    used = 8814592 ∧ 2 ^ ((direct C).wVars - 1) < used ∧ used ≤ 2 ^ (direct C).wVars := by
  dsimp only
  rw [(contiguous C s).2.2.2]
  change 269 * 2 ^ 15 = 8814592 ∧ 2 ^ (24 - 1) < 269 * 2 ^ 15 ∧ 269 * 2 ^ 15 ≤ 2 ^ 24
  decide

theorem package_delta (c : Fin 3) :
    v1LaneFirstColumn + (C.run c).block.k = columns C c + 5863 ∧
    v1LaneFirstRow + (C.run c).block.rows.length =
      Circuit.CompactLane.firstRow + (C.run c).block.rows.length + 5735 := by
  unfold columns Circuit.CompactLane.firstRow Circuit.CompactLane.firstColumn
    v1LaneFirstColumn v1LaneFirstRow
  omega

theorem of_full_layout (P : DirectProfile (lanes C.frame))
    (layout : Small512Layout C.frame P)
    (bound : ∀ c, P.directCols c = v1LaneFirstColumn + (C.run c).block.k) :
    columns C = ![3509491, 3509491, 1717157] ∧
      (∀ c, chunkCount C c = chunks c) ∧ ¬ Small512Layout (rows C) (direct C) := by
  have widths : columns C = ![3509491, 3509491, 1717157] := by
    funext c
    have h := (bound c).trans (package_delta C c).1
    rw [layout.2.2.2] at h
    fin_cases c <;> norm_num at h ⊢ <;> omega
  refine ⟨widths, ?_, ?_⟩
  · intro c
    change (columns C c + 2 ^ 15 - 1) / 2 ^ 15 = chunks c
    rw [widths]
    fin_cases c <;> decide
  · intro v2
    have h : columns C 0 = 3515354 := congrFun v2.2.2.2 0
    rw [widths] at h
    contradiction

#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.compact_fits
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.compact_rows
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.compact_terms
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.compact_direct
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.columns
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.live_column
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.Uncovered
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.keep
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.keep_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.direct
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.chunks
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.minimal_cube
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.packed
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.supported
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.profile
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.register
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.cell_lt
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.mapped
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.degree
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.fresh_dimensions
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.chunkCount
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.contiguous
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.witness_cube
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.package_delta
#audit_axioms ProtogaLattice.Akita.Fresh24.Profile.of_full_layout

end
end ProtogaLattice.Akita.Fresh24.Profile
