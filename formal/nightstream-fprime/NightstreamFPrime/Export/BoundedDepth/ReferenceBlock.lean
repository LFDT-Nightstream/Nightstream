import NightstreamFPrime.Export.BoundedDepth.ReferenceSbox

namespace NightstreamFPrime.Export.BoundedDepth.ReferenceBlock

open NightstreamFPrime.Spec NightstreamFPrime.Circuit NightstreamFPrime.Export.Generic NightstreamFPrime.Layout
open NightstreamFPrime.Layout.ProductionRelation
open NightstreamFPrime.Export.Package (invocationInputCombination)
open NightstreamFPrime.Export.BoundedDepth.ReferenceSbox

abbrev Form := List (Nat × F)

private def addTerm (m : Std.TreeMap Nat F) (e : Nat × F) : Std.TreeMap Nat F :=
  m.insert e.1 (m.getD e.1 0 + e.2)

def normalize (form : Form) : Form :=
  (form.foldl addTerm {}).toList.filter fun (_, v) => v != 0

private theorem accumulated (form : Form) (m : Std.TreeMap Nat F) (k : Nat) :
    (form.foldl addTerm m).getD k 0 =
      m.getD k 0 + dot form (fun j => if j = k then 1 else 0) := by
  induction form generalizing m with
  | nil => simp [dot]
  | cons e tail ih =>
    obtain ⟨c, v⟩ := e
    rw [List.foldl_cons, ih]
    by_cases h : c = k <;> simp [addTerm, Std.TreeMap.getD_insert, dot, h, add_assoc]

theorem normalize_mem (form : Form) (k : Nat) (v : F) :
    (k, v) ∈ normalize form ↔ v ≠ 0 ∧ v = dot form (fun j => if j = k then 1 else 0) := by
  let m := form.foldl addTerm ({} : Std.TreeMap Nat F)
  have value : m[k]?.getD 0 = dot form (fun j => if j = k then 1 else 0) := by
    simpa only [m, ← Std.TreeMap.getD_eq_getD_getElem?, Std.TreeMap.getD_emptyc, zero_add] using
      accumulated form {} k
  change (k, v) ∈ m.toList.filter _ ↔ _
  simp only [List.mem_filter, Std.TreeMap.mem_toList_iff_getElem?_eq_some, bne_iff_ne]
  rw [← value]
  cases h : m[k]? <;> simp [eq_comm, and_comm]

theorem normalize_sorted (form : Form) :
    (normalize form).Pairwise (fun a b => a.1 < b.1) := by
  apply List.Pairwise.filter
  exact (form.foldl addTerm ({} : Std.TreeMap Nat F)).ordered_keys_toList.imp
    fun h => Nat.compare_eq_lt.mp h

def terms (lc : R1CS.LinearCombination) : Form := (0, lc.constant) :: lc.terms

def blockInputs (outputs : Nat → Option R1CS.LinearCombination) (start index : Nat)
    (block : Frame.Block) : Vector Form 167 :=
  Vector.ofFn fun k =>
    if k.val = 0 then [(0, 1)]
    else if k.val < 17 then
      terms (Substitute.substitute outputs (invocationInputCombination block.invocation (k.val - 1)).toR1CS)
    else [(CircuitRelation.sboxColumn start index (k.val - 17), 1)]

def instantiate (inputs : Vector Form 167) (form : List (Fin 167 × F)) : Form :=
  form.flatMap fun (k, factor) => inputs[k.val].map fun (c, v) => (c, factor * v)

private theorem scaled (input : Form) (factor : F) (w : Nat → F) :
    dot (input.map fun (c, v) => (c, factor * v)) w = factor * dot input w := by
  induction input with
  | nil => simp [dot]
  | cons head tail ih =>
    obtain ⟨c, v⟩ := head
    simp only [List.map_cons, dot, List.sum_cons, mul_add, mul_assoc] at ih ⊢
    rw [ih]

private theorem instantiate_eq (inputs : Vector Form 167) (form : List (Fin 167 × F)) (w : Nat → F) :
    dot (instantiate inputs form) w = dot form (fun k => dot inputs[k.val] w) := by
  induction form with
  | nil => rfl
  | cons head tail ih =>
    obtain ⟨k, factor⟩ := head
    change dot (_ ++ instantiate inputs tail) w = _
    have append (a b : Form) : dot (a ++ b) w = dot a w + dot b w := by simp [dot]
    rw [append, scaled, ih]
    rfl

theorem block_values (outputs : Nat → Option R1CS.LinearCombination) (start index : Nat)
    (block : Frame.Block) (w : Nat → F) :
    let inputs := blockInputs outputs start index block
    ((fastTemplate ()).map fun (a, c) => (dot (instantiate inputs a) w, dot (instantiate inputs c) w)) =
      RowsParity.blockRows w outputs start index block := by
  let lanes (lane : Fin 16) := RowsParity.combinationValue w
    (Substitute.substitute outputs (invocationInputCombination block.invocation lane.val).toR1CS)
  let sbox i := w (CircuitRelation.sboxColumn start index i)
  have coordinates (k : Fin 167) :
      dot (blockInputs outputs start index block)[k.val] w = blockCoordinate (w 0) lanes sbox k := by
    simp only [blockInputs, Vector.getElem_ofFn, blockCoordinate]
    split
    · simp [dot]
    · split
      · rfl
      · simp [dot, sbox]
  have rows := template_values (w 0) lanes sbox
  simp only [lanes, sbox] at rows
  unfold RowsParity.blockRows
  rw [← rows, ← template_eq_fast]
  apply List.map_congr_left
  intro (a,c) _
  simp only [instantiate_eq, coordinates, lanes, sbox]

private theorem outside {n : Nat} (k : Fin n) : ∀ c, n ≤ c → unit c k.val = 0 := by
  intro c h
  have ne : c ≠ k.val := by omega
  simp [unit, ne]

theorem ordinary_mem {n : Nat} (inside : LogicalPlan.publicCount ≤ n)
    (lc : R1CS.LinearCombination) (k : Fin n) (v : F) :
    (k.val, v) ∈ normalize (terms lc) ↔ v ≠ 0 ∧
      v = ((PlanPush.identity n inside).combination lc).coefficient k := by
  rw [normalize_mem, ← eval_unit, RowsParity.identity_combination_eval inside (outside k)]
  rfl

theorem block_coefficients {n : Nat} (inside : LogicalPlan.publicCount ≤ n)
    (blocks : List Frame.Block) (start : Nat) (index : Fin blocks.length) (k : Fin n) :
    let inputs := blockInputs (Substitute.lookup (CircuitRelation.outputTable n start blocks))
      start index.val blocks[index.val]
    ((fastTemplate ()).map fun (a, c) =>
      (dot (instantiate inputs a) (fun j => unit j k.val), dot (instantiate inputs c) (fun j => unit j k.val))) =
      (PoseidonSboxPlan.trace (PoseidonSboxFamilyPlan.invocationInterface
        (CircuitRelation.sboxInterface (PlanPush.identity n inside) blocks start) index)).rows.map
        (fun row => (row.input.coefficient k, row.output.coefficient k)) := by
  dsimp only
  rw [block_values, RowsParity.blockRows_eq inside (outside k)]
  apply List.map_congr_left
  intro row _
  exact Prod.ext (eval_unit row.input k) (eval_unit row.output k)

end NightstreamFPrime.Export.BoundedDepth.ReferenceBlock
