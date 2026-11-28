import NightstreamFPrime.Export.BoundedDepth.RowsParity

namespace NightstreamFPrime.Export.BoundedDepth.ReferenceSbox

open NightstreamFPrime.Spec NightstreamFPrime.Layout.ProductionRelation
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Gadgets.Poseidon2

def unit (i k : Nat) : F := if i = k then 1 else 0

def basisRows (k : Nat) : Array (F × F) :=
  (RowsParity.valueCompile (unit 0 k) (fun i => unit (17+i) k) 0
    (Vector.ofFn fun i : Fin 16 => unit (1+i.val) k) Permutation.schedule).2.2.toArray

def coordinateInterface : PoseidonSboxPlan.Interface 167 where
  oneColumn := 0
  input i := .singleton ⟨1 + i.val, by omega⟩ 1
  sboxOutput i := .singleton ⟨17 + i.val, by
    have h : i.val < 150 := i.isLt.trans_le PoseidonRetainedSlots.rows_length.le
    omega⟩ 1
  output _ := .empty

theorem eval_unit {n : Nat} (form : SparseForm n) (k : Fin n) :
    form.eval (fun i => unit i.val k.val) = form.coefficient k := by
  obtain ⟨entries⟩ := form
  induction entries with
  | nil =>
    exact (SparseForm.empty_eval _).trans (SparseForm.empty_coefficient k).symm
  | cons head tail ih =>
    change (SparseForm.add (.singleton head.column head.coefficient) ⟨tail⟩).eval _ =
      (SparseForm.add (.singleton head.column head.coefficient) ⟨tail⟩).coefficient k
    rw [SparseForm.add_eval, SparseForm.add_coefficient, SparseForm.singleton_eval,
      SparseForm.singleton_coefficient, ih]
    by_cases h : head.column = k <;> simp [unit, h, Fin.val_eq_val]

theorem basisRows_coefficients (k : Fin 167) :
    (basisRows k.val).toList = (PoseidonSboxPlan.trace coordinateInterface).rows.map
      (fun row => (row.input.coefficient k, row.output.coefficient k)) := by
  have compiled := RowsParity.valueCompile_eval (interface := coordinateInterface)
    (assignment := fun i => unit i.val k.val) (one := unit 0 k.val)
    (sbox := fun i => unit (17+i) k.val) rfl (by
      intro i
      by_cases h : i < 150
      · simp [PoseidonSboxPlan.sboxOutputAt, PoseidonRetainedSlots.rows_length, h, coordinateInterface]
      · have outside : 17+i ≠ k.val := by omega
        simp [PoseidonSboxPlan.sboxOutputAt, PoseidonRetainedSlots.rows_length, h, unit, outside])
    Permutation.schedule 0 (state := coordinateInterface.input)
    (values := Vector.ofFn fun i : Fin 16 => unit (1+i.val) k.val)
    (by intro i; simp [coordinateInterface])
  simp only [basisRows, List.toList_toArray, PoseidonSboxPlan.trace, compiled]
  apply List.map_congr_left
  intro row _
  exact Prod.ext (eval_unit row.input k) (eval_unit row.output k)

private def nonzeroCoefficients (coefficient : Fin 167 → F) : List (Fin 167 × F) :=
  (canonicalFinIndices 167).filterMap fun k =>
    let value := coefficient k
    if value = 0 then none else some (k, value)

private noncomputable def sourceRows := (PoseidonSboxPlan.trace coordinateInterface).rows

private noncomputable def rowAt (r : Fin 150) :=
  sourceRows[r.val]'(by simpa only [sourceRows, PoseidonSboxPlan.trace_rows_length] using r.isLt)

noncomputable def template (_ : Unit) : List (List (Fin 167 × F) × List (Fin 167 × F)) :=
  List.ofFn fun r : Fin 150 =>
    (nonzeroCoefficients (rowAt r).input.coefficient, nonzeroCoefficients (rowAt r).output.coefficient)

def dot {α : Type} (form : List (α × F)) (assignment : α → F) : F :=
  (form.map fun (i, coeff) => coeff * assignment i).sum

private theorem dot_coefficients (form : SparseForm 167) (assignment : Fin 167 → F) :
    dot (nonzeroCoefficients form.coefficient) assignment = form.eval assignment := by
  let collect (k : Fin 167) := if form.coefficient k = 0 then none else some (k, form.coefficient k)
  have sum : ∀ (ks : List (Fin 167)) (s : F),
      s + dot (ks.filterMap collect) assignment =
        ks.foldl (fun acc k => acc + form.coefficient k * assignment k) s := by
    intro ks
    induction ks with
    | nil => simp [dot]
    | cons k ks ih =>
      intro s
      by_cases zero : form.coefficient k = 0
      · simp [collect, zero, ih]
      · simp only [List.filterMap_cons, collect, zero, ite_false, List.foldl_cons, dot,
          List.map_cons, List.sum_cons, ← add_assoc]
        exact ih _
  simpa only [zero_add, nonzeroCoefficients, collect, SparseForm.eval, ConcreteCarrier.baseOps] using sum (canonicalFinIndices 167) 0

def blockCoordinate (one : F) (lanes : Fin 16 → F) (sbox : Nat → F) (k : Fin 167) : F :=
  if k.val = 0 then one else if small : k.val < 17 then lanes ⟨k.val - 1, by omega⟩
  else sbox (k.val - 17)

theorem template_values (one : F) (lanes : Fin 16 → F) (sbox : Nat → F) :
    let assignment := blockCoordinate one lanes sbox
    ((template ()).map fun (a,c) => (dot a assignment, dot c assignment)) =
      (RowsParity.valueCompile one (fun i => if i < 150 then sbox i else 0) 0
        (Vector.ofFn lanes) Permutation.schedule).2.2 := by
  let assignment := blockCoordinate one lanes sbox
  have compiled := RowsParity.valueCompile_eval (interface := coordinateInterface)
    (assignment := assignment) (one := one)
    (sbox := fun i => if i < 150 then sbox i else 0) (by simp [assignment, blockCoordinate, coordinateInterface])
    (by
      intro i
      by_cases h : i < 150
      · simp [PoseidonSboxPlan.sboxOutputAt, PoseidonRetainedSlots.rows_length, h, coordinateInterface,
          assignment, blockCoordinate]
      · simp [PoseidonSboxPlan.sboxOutputAt, PoseidonRetainedSlots.rows_length, h])
    Permutation.schedule 0 (state := coordinateInterface.input) (values := Vector.ofFn lanes)
    (by
      intro i
      have h : 1 + i.val < 17 := by omega
      simp [coordinateInterface, assignment, blockCoordinate, h])
  rw [compiled]
  change ((template ()).map _) = sourceRows.map (RowsParity.evalPair assignment)
  rw [template, List.map_ofFn]
  apply List.ext_getElem
  · simp only [List.length_ofFn, List.length_map, sourceRows, PoseidonSboxPlan.trace_rows_length]
  · intro i hl hr
    simp only [List.getElem_ofFn, List.getElem_map, Function.comp_apply]
    let r : Fin 150 := ⟨i, by simpa only [List.length_ofFn] using hl⟩
    exact congrArg₂ Prod.mk (dot_coefficients (rowAt r).input assignment)
      (dot_coefficients (rowAt r).output assignment)

private def basisColumn (k : Fin 167) : Vector (F × F) 150 :=
  ⟨basisRows k.val, by
    have length := congrArg List.length (basisRows_coefficients k)
    simpa only [Array.length_toList, List.length_map, PoseidonSboxPlan.trace_rows_length] using length⟩

private theorem basisColumn_eq (k : Fin 167) (r : Fin 150) :
    (basisColumn k)[r.val] = ((rowAt r).input.coefficient k, (rowAt r).output.coefficient k) := by
  have eq := basisRows_coefficients k
  have small : r.val < (basisRows k.val).toList.length := by
    rw [eq, List.length_map, PoseidonSboxPlan.trace_rows_length]
    exact r.isLt
  have hit := List.getElem_of_eq eq small
  simpa only [basisColumn, Vector.getElem_mk, rowAt, sourceRows, List.getElem_map, Array.getElem_toList] using hit

def fastTemplate (_ : Unit) : List (List (Fin 167 × F) × List (Fin 167 × F)) :=
  let columns := Vector.ofFn basisColumn
  List.ofFn fun r : Fin 150 =>
    (nonzeroCoefficients (fun k => (columns[k.val][r.val]).1),
     nonzeroCoefficients (fun k => (columns[k.val][r.val]).2))

theorem template_eq_fast : @template = @fastTemplate := by
  funext token
  simp only [template, fastTemplate, Vector.getElem_ofFn, basisColumn_eq]

end NightstreamFPrime.Export.BoundedDepth.ReferenceSbox
