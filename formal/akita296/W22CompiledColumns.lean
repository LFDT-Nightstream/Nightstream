import W22CompiledRows
import ProtogaLattice.Implementation.Circuits.Rows.Cells

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.Automatic.Compiled

open Exec Exec.Circuit Exec.IVC.Lane.JointHistory Math

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] laneFprimeRowsOf laneFprimeOn laneFprimeEnd
attribute [local semireducible] Row.DependsBelow

noncomputable section

local notation "Q" => Params.v1Modulus

theorem placed_columns (B : Block Q 4) (zc ac : ℕ) (fit : zc + 8 ≤ ac) (r : Row Q) :
    (r.place B.width (blockColumn 4 zc ac)).DependsBelow (ac + B.k) := by
  have bound (f : Lin Q) :
      (f.place B.width (blockColumn 4 zc ac)).DependsBelow (ac + B.k) := by
    apply Lin.dependsBelow_of_terms
    intro t ht
    obtain ⟨u, hu, rfl⟩ := List.mem_map.mp ht
    have inside := (of_decide_eq_true (List.mem_filter.mp hu).2).2
    simp only [Block.width] at inside
    simp only [blockColumn]
    split <;> omega
  exact ⟨bound _, bound _, bound _, bound _⟩

theorem linked_columns {n m : ℕ} (B : Block Q 4) (rs : List (Row Q)) (zc ac : ℕ)
    (fit : zc + 8 ≤ ac) (cube : 9 + ac + B.k ≤ m) (below : ∀ r ∈ rs, r.DependsBelow ac)
    (l : Fin 4) (cell : FqCell Q n m)
    (h : cell ∈ (linkedCCS n 4 (assemble rs zc ac B) m).mats l) :
    cell.col.val < 9 + ac + B.k := by
  unfold linkedCCS at h
  rw [compile_eq, compileCells_padCols cube (by omega)] at h
  · obtain ⟨x, _, rfl⟩ := List.mem_map.mp h
    exact x.col.isLt
  intro r hr
  rcases List.mem_append.mp hr with link | app
  · exact (linkRows_dependsBelow 4 r link).mono (by omega)
  obtain ⟨s, hs, rfl⟩ := List.mem_map.mp app
  have bound : s.DependsBelow (ac + B.k) := by
    rcases List.mem_append.mp hs with f | block
    · exact (below _ f).mono (Nat.le_add_right ..)
    obtain ⟨t, _, rfl⟩ := List.mem_map.mp block
    exact placed_columns B zc ac fit t
  exact (bound.shift _).mono (by omega)

variable {e : ℕ} (run : Fin 3 → RunSpec e) (c : Fin 3)

theorem column_bound (l : Fin 4) (cell) (h : cell ∈ (cs run c).mats l) :
    cell.col.val < columns run c := by
  let X := v1LaneBase (run c).room [] (run c).block (run c).spans
  have start : 9 + laneFprimeEnd X (run c).room 6 v1_hk = v1LaneFirstColumn :=
    v1_laneFirstColumn (run c).room [] (run c).block (run c).spans
  have fit : laneZiColumn X + 8 ≤ laneFprimeEnd X (run c).room 6 v1_hk := by
    change 17 + 8 ≤ _
    unfold v1LaneFirstColumn at start
    omega
  unfold columns
  rw [← start]
  exact linked_columns (run c).block _ _ _ fit
    (by rw [start]; exact ((v1LaneFits_iff_first (run c).room _ _).mp (run c).fits).2.1)
    (laneFprimeRowsOf_dependsBelow X (run c).room 6 v1_hk) l cell h

theorem mapped (l : Fin 4) (cell) (h : cell ∈ (cs run c).mats l) (nonzero : cell.col.val ≠ 0) :
    0 < ((run c).app.lane []).lay.span.width ((binEquiv e).symm cell.col) := by
  refine spanLayoutC_width_pos (ℓz := e) (spans := (run c).spans) ?_ (by decide) ?_ (run c).fits.2.2.2
  · intro eq
    exact nonzero (by simpa only [Equiv.apply_symm_apply] using (binEquiv_eq_zero_iff e _).mpr eq)
  · rw [Equiv.apply_symm_apply, (run c).fits.2.2.1]
    exact column_bound run c l cell h

def extent (coord : FqCell Q (2^25) (2^e) → ℕ) :=
  (((List.finRange 4).flatMap (cs run c).mats).map coord).foldr max 0

theorem extent_le (coord : FqCell Q (2^25) (2^e) → ℕ) (limit : ℕ)
    (bound : ∀ l cell, cell ∈ (cs run c).mats l → coord cell ≤ limit) :
    extent run c coord ≤ limit := by
  apply List.max_le_of_forall_le
  intro i hi
  obtain ⟨cell, mem, rfl⟩ := List.mem_map.mp hi
  obtain ⟨l, _, found⟩ := List.mem_flatMap.mp mem
  exact bound l cell found

def usedRows := extent run c (fun cell => cell.row.val + 1)

def directCols :=
  let privateMax := extent run c (fun cell => if cell.col.val ≤ 8 then 0 else cell.col.val)
  min (max (columns run c) (privateMax + 1)) (2 ^ e)

theorem direct_cols : directCols run c = columns run c := by
  have fits : columns run c ≤ 2 ^ e :=
    ((v1LaneFits_iff_first (run c).room _ _).mp (run c).fits).2.1
  have pos : 0 < columns run c := Nat.add_pos_left (by decide : 0 < v1LaneFirstColumn) _
  have bound : extent run c (fun cell => if cell.col.val ≤ 8 then 0 else cell.col.val) ≤
      columns run c - 1 := by
    apply extent_le
    intro l cell h
    have := column_bound run c l cell h
    split <;> omega
  simp only [directCols]
  rw [max_eq_left (by omega), min_eq_left fits]

theorem used_rows (last : ∃ l cell, cell ∈ (cs run c).mats l ∧ cell.row.val + 1 = rows run c) :
    usedRows run c = rows run c := by
  apply le_antisymm (extent_le run c (fun cell => cell.row.val + 1) _ (row_bound run c))
  obtain ⟨l, cell, found, eq⟩ := last
  unfold extent
  apply List.le_max_of_le _ eq.ge
  exact List.mem_map.mpr ⟨cell, List.mem_flatMap.mpr ⟨l, List.mem_finRange _, found⟩, rfl⟩

end
end ProtogaLattice.Akita.Automatic.Compiled

#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.placed_columns
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.linked_columns
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.column_bound
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.mapped
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.extent
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.extent_le
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.usedRows
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.directCols
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.direct_cols
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.used_rows
