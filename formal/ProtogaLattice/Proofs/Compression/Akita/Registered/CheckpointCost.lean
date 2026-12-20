import ProtogaLattice.Implementation.Compression.Akita.Transcript.GrindingSchedule

/-! # Akita equation (197) applied to the registered fold widths -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaCheckpoint

open AkitaGrindingSchedule
set_option maxRecDepth 4096

def coordinates (runs : List Run) : Option (List ℕ) := do
  let folds := runs.filter fun r => r.site = .foldWork
  guard (folds.map Run.level = List.range 8)
  return folds.map Run.loss

/-- Akita §10, equation (197), with one application checkpoint in addition to the
nonterminal levels. The last width contributes the terminal interpolation factor. -/
def tree (widths : List ℕ) : ℕ :=
  2 ^ widths.length * (widths.map (·+1)).prod

def treeAt (row : ℕ × ℕ) : Option ℕ :=
  ((build row).bind coordinates).map tree

theorem table :
    CompressedSchedule.rows.map (fun r => (r,treeAt r)) =
      [((26,27),some 503858794070016), ((27,28),some 362308310138880),
       ((28,29),some 529556299776000), ((29,29),some 563749373214720),
       ((29,30),some 1879013896224768), ((30,30),some 1129570674278400)] := by
  decide +kernel

theorem recorded :
    (build (27,28)).bind coordinates = some [1280,295,44,23,8,7,7,5] := by
  decide +kernel

theorem supported (row : ℕ × ℕ) (selected : row ∈ CompressedSchedule.rows) :
    ∃ K, treeAt row = some K ∧ 362308310138880 ≤ K ∧ K ≤ 1879013896224768 := by
  have h := List.mem_map_of_mem (f := fun r => (r,treeAt r)) selected
  rw [table] at h
  simp only [List.mem_cons,List.not_mem_nil,or_false,Prod.mk.injEq] at h
  rcases h with h | h | h | h | h | h <;> exact ⟨_,h.2,by decide,by decide⟩

theorem checked (row : ℕ × ℕ) (events : List Request) (ok : checkTrace row events = true) :
    ∃ runs widths, build row = some runs ∧ events = runs.flatMap Run.requests ∧
      coordinates runs = some widths ∧
      362308310138880 ≤ tree widths ∧ tree widths ≤ 1879013896224768 := by
  obtain ⟨d,rs,lookup,built,_,same⟩ := checked_trace row events ok
  have selected : row ∈ CompressedSchedule.rows := by
    rw [← AkitaRootDescriptor.catalog_rows]
    simpa only [List.lookup_isSome_iff,beq_iff_eq,List.mem_map,eq_comm (a:=row)] using
      (Option.isSome_iff_exists.mpr ⟨d,lookup⟩)
  obtain ⟨K,eq,lo,hi⟩ := supported row selected
  rw [treeAt,built,Option.bind_some,Option.map_eq_some_iff] at eq
  obtain ⟨widths,someW,rfl⟩ := eq
  exact ⟨rs,widths,built,same,someW,lo,hi⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaCheckpoint
