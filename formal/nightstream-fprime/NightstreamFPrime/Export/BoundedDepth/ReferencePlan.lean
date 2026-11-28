import NightstreamFPrime.Export.BoundedDepth.ReferenceBlock
import NightstreamFPrime.Export.Generic.RelationFits

namespace NightstreamFPrime.Export.BoundedDepth.ReferencePlan

open NightstreamFPrime.Spec NightstreamFPrime.Layout NightstreamFPrime.Layout.ProductionRelation
open NightstreamFPrime.Export.Generic NightstreamFPrime.Export.BoundedDepth.ReferenceBlock
open NightstreamFPrime.Export.BoundedDepth.ReferenceSbox

def geometry (pieces : List Pieces.Piece) (next width : Nat) : Bool :=
  let sboxes := (CircuitRelation.blocksOf pieces).length * 150
  CircuitRelation.packable CircuitRelation.publicColumns pieces &&
    pieces.all (PieceRowsCompleteness.pieceBelow next) && decide (0 < width) &&
    decide (CircuitRelation.sboxStart pieces next + sboxes ≤ width) &&
    decide (RelationFits.relationRowCount pieces + sboxes ≤ 2 ^ NightstreamFPrime.Lifecycle.cubeVariables)

theorem geometry_spec {pieces : List Pieces.Piece} {next width : Nat} (h : geometry pieces next width = true) :
    CircuitRelation.packable CircuitRelation.publicColumns pieces = true ∧
    CircuitRelation.Fits CircuitRelation.publicColumns pieces next width := by
  simp only [geometry, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨packed, below⟩, positive⟩, columns⟩, rows⟩ := h
  refine ⟨packed, RelationFits.fits_of_capacity packed below positive columns ?_⟩
  rwa [← RelationFits.relationRowCount_eq packed]

def ordinary (row : R1CS.Row) (m : Fin 4) : Form :=
  match m.val with
  | 0 => terms row.a
  | 1 => terms row.b
  | 2 => terms row.c
  | _ => []

def sbox (inputs : Vector Form 167) (pair : List (Fin 167 × F) × List (Fin 167 × F))
    (m : Fin 4) : Form :=
  match m.val with
  | 2 => instantiate inputs pair.2
  | 3 => instantiate inputs pair.1
  | _ => []

private theorem empty_mem {n : Nat} (k : Fin n) (v : F) :
    (k.val,v) ∈ normalize [] ↔ v ≠ 0 ∧ v = (SparseForm.empty : SparseForm n).coefficient k := by
  simp [normalize_mem, dot]

theorem ordinary_port {n : Nat} (inside : LogicalPlan.publicCount ≤ n)
    (rows : List R1CS.Row) (fits : LogicalPlan.Fits rows n) (r : Fin rows.length)
    (m : Fin 4) (k : Fin n) (v : F) :
    (k.val, v) ∈ normalize (ordinary rows[r.val] m) ↔ v ≠ 0 ∧
      v = ((LogicalPlan.plan rows n fits (PlanPush.identity n inside)).forms r m).coefficient k := by
  erw [PlanPush.ordinary_forms (PlanPush.identity n inside) rows fits r.val r.isLt m]
  rcases m with ⟨_ | _ | _ | _, _⟩
  exacts [ordinary_mem inside _ k v, ordinary_mem inside _ k v, ordinary_mem inside _ k v, empty_mem k v]

private theorem template_length : (fastTemplate ()).length = 150 := by
  simp only [fastTemplate, List.length_ofFn]

def templateAt (r : Fin 150) := (fastTemplate ())[r.val]'(r.isLt.trans_le template_length.symm.le)

theorem sbox_port {n : Nat} (inside : LogicalPlan.publicCount ≤ n)
    (blocks : List Frame.Block) (start : Nat) (j : Fin blocks.length) (r : Fin 150)
    (capacity : blocks.length * 150 ≤ 2 ^ NightstreamFPrime.Lifecycle.cubeVariables)
    (m : Fin 4) (k : Fin n) (v : F) :
    let inputs := blockInputs (Substitute.lookup (CircuitRelation.outputTable n start blocks))
      start j.val blocks[j.val]
    let interface := CircuitRelation.sboxInterface (PlanPush.identity n inside) blocks start
    (k.val, v) ∈ normalize (sbox inputs (templateAt r) m) ↔ v ≠ 0 ∧
      v = ((PoseidonSboxFamilyPlan.plan interface capacity).forms
        (Plan.indexedRow blocks.length 150 j r) m).coefficient k := by
  have h := block_coefficients inside blocks start j k
  have small : r.val < ((fastTemplate ()).map (fun _ => (0 : F))).length := by
    simpa only [List.length_map, template_length] using r.isLt
  have atRow := List.getElem_of_eq h (i := r.val)
    (by simpa only [List.length_map] using small)
  simp only [List.getElem_map] at atRow
  dsimp only
  unfold PoseidonSboxFamilyPlan.plan
  erw [Plan.indexed_forms _ capacity j r m]
  simp only [PoseidonSboxFamilyPlan.rowForms, PoseidonSboxFamilyPlan.rowAt, PoseidonRetainedRows.rows,
    List.get_eq_getElem, List.getElem_map, PoseidonSboxPlan.Row.meaningfulForm]
  fin_cases m
  · exact empty_mem k v
  · exact empty_mem k v
  · exact (normalize_mem _ _ _).trans (and_congr_right fun _ => Eq.congr_right (congrArg Prod.snd atRow))
  · exact (normalize_mem _ _ _).trans (and_congr_right fun _ => Eq.congr_right (congrArg Prod.fst atRow))

private theorem entry_value {n : Nat} (slots : List (LowNormAssignment.Slot n)) (plan : Plan n)
    (columns : Nat) (m : Fin 4) (r : Fin plan.rowCount) (k : Fin n) :
    dot ((PackageRows.rows slots plan columns).entries m.val r.val) (fun j => unit j k.val) =
      (plan.forms r m).coefficient k := by
  have idx : m.val < Spec.ProductionRelation.matrixCount ∧ r.val < plan.rowCount := ⟨m.isLt, r.isLt⟩
  unfold PackageRows.rows
  simp only [dite_eq_left idx, dot, List.map_map]
  have h := RowsParity.eval_entries (plan.portForm r m) (fun i => unit i.val k.val)
  rw [eval_unit] at h
  refine h.symm.trans ?_
  unfold Plan.portForm meaningfulPort?
  rw [dite_eq_left (show m.val < Spec.ProductionRelation.meaningfulPortCount from m.isLt)]
  rfl

variable {n : Nat} (inside : LogicalPlan.publicCount ≤ n)
  (pieces : List Pieces.Piece) (next : Nat)
  (valid : geometry pieces next n = true)
  (slots : List (LowNormAssignment.Slot n)) (columns : Nat)

private abbrev sourcePlan := CircuitRelation.plan CircuitRelation.publicColumns pieces next n (geometry_spec valid).2
  (PlanPush.identity n inside)

theorem package_ordinary (r : Fin (CircuitRelation.relationRows CircuitRelation.publicColumns pieces next n).length)
    (m : Fin 4) (k : Fin n) (v : F) :
    let rows := CircuitRelation.relationRows CircuitRelation.publicColumns pieces next n
    (k.val,v) ∈ normalize (ordinary rows[r.val] m) ↔ v ≠ 0 ∧ v =
      dot ((PackageRows.rows slots (sourcePlan inside pieces next valid) columns).entries m.val r.val)
        (fun j => unit j k.val) := by
  dsimp only
  obtain ⟨packed, fits⟩ := geometry_spec valid
  unfold sourcePlan CircuitRelation.plan
  rw [dite_eq_left packed]
  have row := ordinary_port inside _ fits.rows r m k v
  convert row using 3
  let left := LogicalPlan.plan _ n fits.rows (PlanPush.identity n inside)
  let right := PoseidonSboxFamilyPlan.plan (CircuitRelation.sboxInterface (PlanPush.identity n inside)
    (CircuitRelation.blocksOf pieces) (CircuitRelation.sboxStart pieces next))
    (by have bound := (fits.blocks packed).rowCount; omega)
  have bound : left.rowCount + right.rowCount ≤ 2 ^ NightstreamFPrime.Lifecycle.cubeVariables :=
    (fits.blocks packed).rowCount
  refine (entry_value slots (Plan.append left right bound) columns m (Plan.leftIndex _ _ r) k).trans ?_
  exact congrArg (fun f : SparseForm n => f.coefficient k) (Plan.append_forms_left left right bound r m)

theorem package_sbox (j : Fin (CircuitRelation.blocksOf pieces).length) (r : Fin 150)
    (m : Fin 4) (k : Fin n) (v : F) :
    let blocks := CircuitRelation.blocksOf pieces
    let start := CircuitRelation.sboxStart pieces next
    let inputs := blockInputs (Substitute.lookup (CircuitRelation.outputTable n start blocks))
      start j.val blocks[j.val]
    let ordinaryCount := (CircuitRelation.relationRows CircuitRelation.publicColumns pieces next n).length
    (k.val,v) ∈ normalize (sbox inputs (templateAt r) m) ↔ v ≠ 0 ∧ v =
      dot ((PackageRows.rows slots (sourcePlan inside pieces next valid) columns).entries m.val
        (ordinaryCount + (150*j.val+r.val))) (fun c => unit c k.val) := by
  dsimp only
  obtain ⟨packed, fits⟩ := geometry_spec valid
  unfold sourcePlan CircuitRelation.plan
  rw [dite_eq_left packed]
  have cap := (fits.blocks packed).rowCount
  have count : (CircuitRelation.blocksOf pieces).length * 150 ≤ 2 ^ NightstreamFPrime.Lifecycle.cubeVariables := by omega
  have row := sbox_port inside _ (CircuitRelation.sboxStart pieces next) j r count m k v
  convert row using 3
  let pos := Plan.indexedRow (CircuitRelation.blocksOf pieces).length 150 j r
  let left := LogicalPlan.plan _ n fits.rows (PlanPush.identity n inside)
  let right := PoseidonSboxFamilyPlan.plan (CircuitRelation.sboxInterface (PlanPush.identity n inside)
    (CircuitRelation.blocksOf pieces) (CircuitRelation.sboxStart pieces next)) count
  have bound : left.rowCount + right.rowCount ≤ 2 ^ NightstreamFPrime.Lifecycle.cubeVariables := cap
  refine (entry_value slots (Plan.append left right bound) columns m (Plan.rightIndex _ _ pos) k).trans ?_
  exact congrArg (fun f : SparseForm n => f.coefficient k) (Plan.append_forms_right left right bound pos m)

end NightstreamFPrime.Export.BoundedDepth.ReferencePlan
