import W22CompiledColumns

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.Automatic.Compiled

open Exec Exec.Circuit Exec.IVC.Lane.JointHistory
open Fresh24.Profile (cells)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] laneFprimeRowsOf laneFprimeOn laneFprimeEnd
attribute [local semireducible] Row.DependsBelow

local notation "Q" => Params.v1Modulus

private def placed (B : Block Q 4) (r : Row Q) : Row Q :=
  (r.place B.width (blockColumn 4 17 (v1LaneFirstColumn - 9))).shift 9

private def outputColumn := blockColumn 4 17 (v1LaneFirstColumn - 9) 8 + 9

def checkExtent (B : Block Q 4) : Bool :=
  (B.rows.getLast?.any fun r => (placed B r).c.coeffAt outputColumn != 0) &&
    B.rows.all fun r =>
      (placed B r).a.coeffAt v1LaneFirstColumn == 0 ||
      ((placed B r).c.terms.any fun t => t.1 < 2^20 && (placed B r).c.coeffAt t.1 != 0)

private theorem cell_of_coeff {n m : ℕ} {fs : List (Lin Q)} {f : Lin Q} {j : Fin n}
    (atRow : fs[j.val]? = some f) (i : Fin m) (nz : f.coeffAt i.val ≠ 0) :
    (⟨j, i, f.coeffAt i.val⟩ : FqCell Q n m) ∈ linRows 0 fs := by
  refine List.mem_flatMap.mpr ⟨(f, j.val), List.mem_zipIdx_iff_getElem?.mpr atRow, ?_⟩
  simp only [j.isLt, ↓reduceDIte, Fin.eta]
  exact List.mem_filterMap.mpr ⟨i, by
    by_contra off
    exact nz (f.coeffAt_eq_zero i off), by simp [nz]⟩

private theorem coeff_of_cell {n m : ℕ} {fs : List (Lin Q)} {cell : FqCell Q n m}
    (mem : cell ∈ linRows 0 fs) :
    ∃ f, fs[cell.row.val]? = some f ∧ f.coeffAt cell.col.val ≠ 0 := by
  obtain ⟨⟨f, j⟩, found, h⟩ := List.mem_flatMap.mp mem
  change cell ∈ (if hj : j < n then f.cells ⟨j, hj⟩ else []) at h
  split at h
  · obtain ⟨i, _, eq⟩ := List.mem_filterMap.mp h
    split at eq
    · contradiction
    · cases Option.some.inj eq
      exact ⟨f, List.mem_zipIdx_iff_getElem?.mp found, by assumption⟩
  · contradiction

private theorem no_boolean {n : ℕ} (rs : List (Row Q)) (i : Fin (2 ^ 20))
    (paired : ∀ r ∈ rs, r.a.coeffAt i.val ≠ 0 →
      ∃ col : Fin (2 ^ 20), r.c.coeffAt col.val ≠ 0) :
    ¬ BooleanRowPattern (compile n (2 ^ 20) 4 rs) i := by
  rw [compile_eq]
  rintro ⟨j, a, _, c, _⟩
  have mem : (⟨j, i, 1⟩ : FqCell Q n (2 ^ 20)) ∈
      cells (compileCells n (2 ^ 20) 4 rs) j 0 := by rw [a]; simp
  obtain ⟨f, atRow, nz⟩ := coeff_of_cell (fs := rs.map Row.a) (List.mem_filter.mp mem).1
  change (rs.map Row.a)[j.val]? = some f at atRow
  rw [List.getElem?_map, Option.map_eq_some_iff] at atRow
  obtain ⟨r, hr, rfl⟩ := atRow
  have found : (rs.map Row.c)[j.val]? = some r.c := by rw [List.getElem?_map, hr]; rfl
  obtain ⟨col, h⟩ := paired r (List.mem_of_getElem? hr) nz
  have hit := cell_of_coeff found col h
  exact List.filter_eq_nil_iff.mp c _ hit (decide_eq_true rfl)

variable (run : Fin 3 → RunSpec 20) (c : Fin 3)

noncomputable section

private def leadingRows :=
  let X := v1LaneBase (run c).room [] (run c).block (run c).spans
  linkRows 4 ++ (laneFprimeRowsOf X (run c).room 6 v1_hk).map (Row.shift 9)

private theorem leading_length : (leadingRows run c).length = v1LaneFirstRow := by
  simp only [leadingRows, linkRows, List.length_map, List.length_range, List.length_append]
  exact v1_laneFirstRow (run c).room [] (run c).block (run c).spans

private theorem leading_below (r : Row Q) (mem : r ∈ leadingRows run c) :
    r.DependsBelow v1LaneFirstColumn := by
  rcases List.mem_append.mp mem with link | fp
  · exact (linkRows_dependsBelow 4 r link).mono (by decide)
  obtain ⟨s, hs, rfl⟩ := List.mem_map.mp fp
  have h := v1_laneFirstColumn (run c).room [] (run c).block (run c).spans
  exact ((laneFprimeRowsOf_dependsBelow _ (run c).room 6 v1_hk s hs).shift 9).mono (by omega)

private theorem assembled :
    cs run c = compile (2^25) (2^20) 4
      (leadingRows run c ++ (run c).block.rows.map (placed (run c).block)) := by
  let X := v1LaneBase (run c).room [] (run c).block (run c).spans
  have h : 9 + laneFprimeEnd X (run c).room 6 v1_hk = v1LaneFirstColumn :=
    v1_laneFirstColumn (run c).room [] (run c).block (run c).spans
  change linkedCCS (2^25) 4 (assemble (laneFprimeRowsOf X (run c).room 6 v1_hk)
    17 (laneFprimeEnd X (run c).room 6 v1_hk) (run c).block) (2^20) = _
  rw [linkedCCS, assemble, List.map_append, ← List.append_assoc, List.map_map,
    show laneFprimeEnd X (run c).room 6 v1_hk = v1LaneFirstColumn - 9 by omega]
  rfl

theorem checked_live (checked : checkExtent (run c).block = true)
    (first : (run c).spans[0]? = some .lane) : ∃ i, keep run c i = true := by
  refine ⟨_, (keep_at run c 0 first).mpr ?_⟩
  intro i eq
  rw [assembled]
  apply no_boolean
  intro r hr nz
  rw [eq, Nat.add_zero] at nz
  rcases List.mem_append.mp hr with lead | app
  · exact absurd (Lin.coeffAt_eq_zero_of_dependsBelow (leading_below run c r lead).1
      le_rfl (by decide)) nz
  obtain ⟨s, hs, rfl⟩ := List.mem_map.mp app
  simp only [checkExtent, Bool.and_eq_true, List.all_eq_true] at checked
  have h := checked.2 s hs
  simp only [Bool.or_eq_true, beq_iff_eq, List.any_eq_true, Bool.and_eq_true,
    decide_eq_true_eq, bne_iff_ne] at h
  obtain ⟨t, _, lt, pos⟩ := h.resolve_left nz
  exact ⟨⟨_, lt⟩, pos⟩

private theorem last_cell {n : ℕ} (rs : List (Row Q)) (fits : rs.length ≤ n)
    {r : Row Q} (last : rs.getLast? = some r) (nz : r.c.coeffAt outputColumn ≠ 0) :
    ∃ l cell, cell ∈ (compile n (2^20) 4 rs).mats l ∧ cell.row.val + 1 = rs.length := by
  have h : rs.length - 1 < rs.length := by
    obtain ⟨pre, eq⟩ := List.getLast?_eq_some_iff.mp last
    simp [eq]
  let j : Fin n := ⟨_, h.trans_le fits⟩
  have atRow : (rs.map Row.c)[j.val]? = some r.c := by
    rw [List.getLast?_eq_getElem?] at last
    rw [List.getElem?_map]
    rw [last]
    rfl
  rw [compile_eq]
  refine ⟨2, _, cell_of_coeff atRow (⟨outputColumn, by decide⟩ : Fin (2^20)) nz, ?_⟩
  change rs.length - 1 + 1 = rs.length
  omega

theorem checked_last (checked : checkExtent (run c).block = true) :
    ∃ l cell, cell ∈ (cs run c).mats l ∧ cell.row.val + 1 = rows run c := by
  simp only [checkExtent, Bool.and_eq_true, Option.any_eq_true, bne_iff_ne] at checked
  obtain ⟨r, last, nz⟩ := checked.1
  have len : (leadingRows run c ++ (run c).block.rows.map (placed (run c).block)).length =
      rows run c := by rw [List.length_append, leading_length, List.length_map]; rfl
  rw [assembled, ← len]
  apply last_cell _ _ (r := placed (run c).block r) _ nz
  · rw [len]
    exact ((v1LaneFits_iff_first (run c).room _ _).mp (run c).fits).1
  · rw [List.getLast?_append, List.getLast?_map, last]
    rfl

end
end ProtogaLattice.Akita.Automatic.Compiled

#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.checkExtent
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.checked_live
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.checked_last
