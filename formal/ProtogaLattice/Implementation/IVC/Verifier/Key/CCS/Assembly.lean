import ProtogaLattice.Implementation.Circuits.Lane.Package
import ProtogaLattice.Proofs.IVC.Verifier.Key.Input.Layout

/-!
# Sparse assembly of the v1 decider CCS for arbitrary selected application blocks
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyCCSAssembly

open Circuit

attribute [local instance] fact_nonSquare_v1

def select {q : ℕ} (l : Fin 4) : Row q → Lin q := ![Row.a,Row.b,Row.c,Row.s] l

theorem compiled_matrix {q n M w : ℕ} [NeZero q] (rows : List (Row q)) (l : Fin 4) :
    (compileCells n M w rows).mats l = linRows 0 (rows.map (select l)) := by fin_cases l <;> rfl

theorem linked_append {q n M : ℕ} [NeZero q] (preRows suffix : List (Row q)) (l : Fin 4) :
    (linkedCCS n 4 (preRows++suffix) M).mats l =
    (linkedCCS n 4 preRows M).mats l ++
      linRows (8+preRows.length) ((suffix.map (Row.shift 9)).map (select l)) := by
  simp only [linkedCCS,compile_eq,compiled_matrix,List.map_append]
  rw [← List.append_assoc,linRows_append]
  have len : ((linkRows (q:=q) 4).map (select l) ++ (preRows.map (Row.shift 9)).map (select l)).length = 8+preRows.length := by
    simp [linkRows]
  rw [len,Nat.zero_add]

abbrev Cols (s : KeyInput) := 2^s.app.logCols
abbrev Cell (s : KeyInput) := FqCell Params.v1Modulus (2^25) (Cols s)

def placed (s : KeyInput) : List (Row Params.v1Modulus) :=
  s.app.block.rows.map (Row.place s.app.block.width (blockColumn 4 17 (v1LaneFirstColumn-9)))

def appCells (s : KeyInput) (l : Fin 4) : List (Cell s) :=
  linRows v1LaneFirstRow (((placed s).map (Row.shift 9)).map (select l))

theorem fits (s : KeyInput) : 2^17 ≤ Cols s :=
  v1_lane17_le ((v1LaneFits_iff_first s.app.room _ _).mp s.app.fits).2.1

noncomputable def package (s : KeyInput) :=
  (v1LaneAlone (ℓz:=17) (by decide)).padCols (fits s)

theorem matrix (s : KeyInput) (l : Fin 4) :
    s.lane.dk.cs.mats l = (package s).mats l ++ appCells s l := by
  let base := v1LaneBase s.app.room (List.ofFn s.seed) s.app.block s.app.spans
  let rows := laneFprimeRowsOf base s.app.room 6 v1_hk
  have rowCount : 8+rows.length = v1LaneFirstRow := v1_laneFirstRow ..
  have colEnd : laneFprimeEnd base s.app.room 6 v1_hk = v1LaneFirstColumn-9 := by
    have c := v1_laneFirstColumn s.app.room (List.ofFn s.seed) s.app.block s.app.spans
    change 9+laneFprimeEnd base s.app.room 6 v1_hk = v1LaneFirstColumn at c
    omega
  have pkg : linkedCCS (2^25) 4 rows (Cols s) = package s := by
    change laneFprimeAlone base s.app.room 6 v1_hk = _
    exact (v1LaneAlone_eq ..).trans (v1LaneAlone_eq_padCols s.app.room (fits s))
  change (linkedCCS (2^25) 4 (assemble rows (laneZiColumn base) (laneFprimeEnd base s.app.room 6 v1_hk) base.app) (Cols s)).mats l = _
  rw [assemble,colEnd,linked_append,pkg,rowCount]
  rfl

end ProtogaLattice.Exec.IVC.LaneCost.KeyCCSAssembly
