import ProtogaLattice.Implementation.IVC.Verifier.Key.CCS.Writer
import ProtogaLattice.Proofs.IVC.Verifier.Key.Columns.ProjectedColumn
import ProtogaLattice.Implementation.IVC.Verifier.Key.Cells.Output

/-!
# Serializing application cells in the deployed row and column order
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyCellEnumeration

open Circuit CompilerModel CompilerCCS KeyCCSAssembly BytePolynomial

local notation "Q" => Params.v1Modulus

def writeValue (j c : ℕ) (v : Fin Q) : List UInt8 :=
  if v = 0 then [] else MatrixReader.word j ++ MatrixReader.word c ++ MatrixReader.word v.val

def column (M j c : ℕ) (f : Lin Q) := if c < M then writeValue j c (f.coeffAt c) else []

theorem range_val (n : ℕ) : (List.finRange n).map Fin.val = List.range n := by
  apply List.ext_getElem <;> simp

theorem row_cells {n M : ℕ} (j : Fin n) (f : Lin Q) :
    ((f.cells (M := M) j).flatMap MatrixReader.cellBytes) = (List.range M).flatMap (fun c => column M j c f) := by
  rw [← f.formCells_toForm,Poseidon2.formCells,List.filterMap_eq_flatMap_toList,List.flatMap_assoc,← range_val M,List.flatMap_map]
  apply List.flatMap_congr; intro c _
  simp only [column,c.isLt,ite_true,Lin.coeff_toForm]
  by_cases h : f.coeffAt c.val = 0 <;> simp [h,writeValue,MatrixReader.cellBytes]

theorem pad_range {α : Type} (g : ℕ → List α) {M w : ℕ} (bound : M ≤ w) (zero : ∀ i, M ≤ i → g i = []) :
    (List.range w).flatMap g = (List.range M).flatMap g := by
  induction w, bound using Nat.le_induction with
  | base => rfl
  | succ i hi ih => simp only [List.range_succ,List.flatMap_append,List.flatMap_cons,List.flatMap_nil,
      zero i hi,List.append_nil,ih]

def forms (s : BoundedKeyInput) (l : Fin 4) :=
  ((placed s.val).map (Row.shift 9)).map (select l)

def atRow (M n k c : ℕ) (fs : List (Lin Q)) (i : ℕ) :=
  if k+i < n then (fs[i]?).elim [] (column M (k+i) c) else []

theorem rows {n M : ℕ} (k : ℕ) (fs : List (Lin Q)) (w : ℕ) (width : M ≤ w) :
    ((linRows (n:=n) (M:=M) k fs).flatMap MatrixReader.cellBytes) =
      (List.range fs.length).flatMap (fun i => (List.range w).flatMap (fun c => atRow M n k c fs i)) := by
  induction fs generalizing k with
  | nil => simp [linRows]
  | cons f fs ih =>
    rw [List.length_cons,List.range_succ_eq_map,List.flatMap_cons,List.flatMap_map]
    have rest (i c : ℕ) : atRow M n k c (f::fs) (i+1) = atRow M n (k+1) c fs i := by
      simp only [atRow,List.getElem?_cons_succ,show k+(i+1) = (k+1)+i by omega]
    simp only [linRows,List.zipIdx_cons,List.flatMap_cons,List.flatMap_append]
    have split := ih (k+1)
    unfold linRows at split
    rw [split]
    simp only [rest]
    apply congrArg (· ++ _)
    by_cases hk : k<n
    · simp only [hk,dite_true,row_cells]
      rw [pad_range (fun c => atRow M n k c (f::fs) 0) width (by
        intro i hi; simp [atRow,hk,column,Nat.not_lt.mpr hi])]
      simp [atRow,hk]
    · simp [atRow,hk]

def rowCap := 2^25 - v1LaneFirstRow

theorem coordinate_count : 4 * rowCap * 2^30 = 143712053855518720 := by decide

def slots (s : BoundedKeyInput) (l : Fin 4) (i c : ℕ) :=
  atRow (Cols s.val) (2^25) v1LaneFirstRow c (forms s l) i

def rawForm (s : BoundedKeyInput) (l : Fin 4) (i : ℕ) : Lin Q :=
  (s.val.app.block.rows[i]?.map (select l)).getD 0

theorem at_coordinate (s : BoundedKeyInput) (l : Fin 4) {i : ℕ} (hi : i < rowCap) (c : ℕ) :
    slots s l i c = writeValue (v1LaneFirstRow+i) c
      (KeyPlacedCoefficient.projected s.val.app.block.width c (rawForm s l i)) := by
  have row : v1LaneFirstRow+i < 2^25 := by unfold rowCap at hi; omega
  simp only [slots,atRow,row,ite_true,forms,placed,List.getElem?_map,rawForm]
  cases h : s.val.app.block.rows[i]? with
  | none => simp [KeyProjectedColumn.missing,writeValue]
  | some r =>
    simp only [Option.map_some,Option.elim_some,Option.getD_some,column]
    rw [KeyPlacedCoefficient.selected]
    split
    · rfl
    · rename_i beyond
      rw [KeyProjectedColumn.outside _ _ (Nat.le_of_not_gt beyond)]
      simp [writeValue]

theorem slots_in_order (s : BoundedKeyInput) (l : Fin 4) :
    (List.range rowCap).flatMap (fun i => (List.range (2^30)).flatMap (slots s l i)) =
      KeyCCSWriter.application s l := by
  have width : Cols s.val ≤ 2^30 := Nat.pow_le_pow_right (by decide) s.property
  have room := ((v1LaneFits_iff_first s.val.app.room _ _).mp s.val.app.fits).1
  have bound : (forms s l).length ≤ rowCap := by
    simp only [forms,placed,List.length_map,rowCap]
    change v1LaneFirstRow + s.val.app.block.rows.length ≤ 2^25 at room
    omega
  change _ = (linRows (n:=2^25) (M:=Cols s.val) v1LaneFirstRow (forms s l)).flatMap MatrixReader.cellBytes
  rw [rows _ _ _ width]
  apply pad_range _ bound
  intro i hi
  have absent : (forms s l)[i]? = none := List.getElem?_eq_none (by omega)
  simp [slots,atRow,absent]

theorem concatenate {ι : Type} (xs : List ι) (F : ι → BoundedKeyInput → List UInt8)
    (machines : ∀ i ∈ xs, Computes KeyPreparation.input (F i)) :
    Computes KeyPreparation.input (fun s => xs.flatMap (fun i => F i s)) := by
  induction xs with
  | nil => exact KeyCCSWriter.constant_output []
  | cons x xs ih =>
    exact (machines x (List.mem_cons_self ..)).append (ih (fun i hi => machines i (List.mem_cons_of_mem _ hi)))

/-- The finite family ranges over the v1 maximum row and column counts. Each supplied
machine must compute its cell from the complete variable-length request. -/
theorem writer (l : Fin 4) (machines : ∀ i < rowCap, ∀ c < 2^30,
    Computes KeyPreparation.input (fun s => slots s l i c)) :
    Computes KeyPreparation.input (fun s => KeyCCSWriter.application s l) := by
  have matrix := concatenate (List.range rowCap)
    (fun i s => (List.range (2^30)).flatMap (slots s l i))
    (fun i hi => concatenate (List.range (2^30)) (fun c s => slots s l i c)
      (fun c hc => machines i (List.mem_range.mp hi) c (List.mem_range.mp hc)))
  simpa only [slots_in_order] using matrix

theorem emitted (j c : ℕ) (v : Fin Q) : writeValue j c v = KeyCellOutput.output j c v := by
  simp only [writeValue,KeyCellOutput.output,KeyCellOutput.header,Fin.val_eq_zero_iff]

theorem from_raw_rows (l : Fin 4)
    (read : ∀ i < rowCap, Computes KeyPreparation.input (fun s => bits (linWords (rawForm s l i)))) :
    Computes KeyPreparation.input (fun s => KeyCCSWriter.application s l) := by
  apply writer
  intro i hi c _
  let value (s : BoundedKeyInput) := KeyPlacedCoefficient.projected s.val.app.block.width c (rawForm s l i)
  have coeff := KeyProjectedColumn.coefficient (fun s => rawForm s l i) c (read i hi)
  have cell := coeff.follow ((KeyCellOutput.computes (v1LaneFirstRow+i) c).on value)
  simpa only [at_coordinate _ _ hi,emitted] using cell

end ProtogaLattice.Exec.IVC.LaneCost.KeyCellEnumeration
