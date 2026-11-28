import CompilerRingRows
import NightstreamFPrime.Export.BoundedDepth.ReferencePlan

open NightstreamFPrime.Spec NightstreamFPrime.Circuit NightstreamFPrime.Layout
open NightstreamFPrime.Export.Generic NightstreamFPrime.Export.BoundedDepth
open Classical
open scoped NightstreamFPrime.Spec.Compression.Production

namespace Nightstream.CompilerRingModel

def form (w : Nat → F) (r : R1CS.LinearCombination) :=
  ReferenceSbox.dot (ReferenceBlock.terms r) w

private theorem add (w : Nat → F) (a b : R1CS.LinearCombination) :
    form w (.add a b) = form w a + form w b := by
  simp [form, ReferenceSbox.dot, ReferenceBlock.terms, R1CS.LinearCombination.add, add_mul, add_assoc, add_left_comm]

private theorem scale (w : Nat → F) (k : F) (a : R1CS.LinearCombination) :
    form w (.scale k a) = k * form w a := by
  unfold form ReferenceSbox.dot ReferenceBlock.terms R1CS.LinearCombination.scale
  simp only [List.map_cons, List.sum_cons, List.map_map, Function.comp_def, mul_add, mul_assoc]
  congr 1
  induction a.terms with
  | nil => simp
  | cons term rest ih =>
    simp only [List.map_cons, List.sum_cons, mul_add, ih]

private theorem accumulated (w : Nat → F) (xs : List R1CS.LinearCombination) :
    form w (PieceRows.sumCombinations xs) = (xs.map (form w)).sum := by
  induction xs with
  | nil => simp [PieceRows.sumCombinations, R1CS.LinearCombination.zero, form, ReferenceBlock.terms, ReferenceSbox.dot]
  | cons x xs ih => simp [PieceRows.sumCombinations, add, ih]

private theorem evaluation (w : Nat → F) (point : F) (lanes : Fin ringDegree → R1CS.LinearCombination) :
    form w (PieceRows.evaluation point lanes) =
      ∑ k : Fin ringDegree, point ^ k.val * form w (lanes k) := by
  simp [PieceRows.evaluation, accumulated, List.map_ofFn, scale, Function.comp_def, Fin.sum_ofFn]

private theorem variableValue (w : Nat → F) (c : Nat) : form w (.ofVar c) = w c := by
  simp [form, ReferenceBlock.terms, ReferenceSbox.dot, R1CS.LinearCombination.ofVar]

def lane (w : Nat → F) (exprs : List Expr) (i : Nat) := form w (PieceRows.laneCombination (exprs.getD i 0))

theorem emitted (w : Nat → F) (n start quotient cell : Nat) (exprs : List Expr) (index : Fin 128) :
    let point := RingRelation.QuotientProduct.node index
    let row := PieceRows.ringRow n start quotient exprs cell index
    let terms := CompilerRingEquation.contributions w (point ^ ·) (RingRelation.QuotientProduct.modulusValue point)
      n start quotient cell (lane w exprs)
    form w row.a = ∑ k ∈ Finset.range 64, terms.a k ∧
    form w row.b = ∑ k ∈ Finset.range 64, terms.b k ∧
    form w row.c = ∑ k ∈ Finset.range 64, terms.c k := by
  dsimp only
  simp only [PieceRows.ringRow, add, scale, evaluation, variableValue]
  simp only [CompilerRingEquation.contributions, lane, Pieces.ringValue, Pieces.ringPrior, PieceRows.outputColumn,
    PieceRows.quotientColumn, ringDegree, Nat.add_assoc, Finset.mul_sum, Finset.sum_add_distrib,
    mul_add, mul_sub, Finset.sum_sub_distrib, neg_one_mul]
  constructor
  · rfl
  constructor
  · rfl
  · simp only [Finset.sum_range, sub_eq_add_neg, Finset.sum_neg_distrib, mul_assoc, mul_left_comm, mul_comm, add_assoc]
    rfl

open Aeneas Aeneas.Std nightstream_fprime bounded_depth in
theorem node {cells start quotient cell : Usize} {lanes : Slice Linear} {b out : expand.Builder}
    {index : Nat} (walk : CompilerRingRows.Node cells start quotient lanes cell index b out)
    (exprs : List Expr)
    (inputs : ∀ w i, CompilerRingEquation.laneValue w lanes i = lane w exprs i) :
    ∃ (inside : index < 128) (row : Row),
      let ideal := PieceRows.ringRow cells.val start.val quotient.val exprs cell.val ⟨index, inside⟩
      CompilerOrdinaryRows.RowPorts b [row] out ∧ ∀ w,
        CompilerRingForms.value w row.a = form w ideal.a ∧ CompilerRingForms.value w row.b = form w ideal.b ∧
        CompilerRingForms.value w row.c = form w ideal.c := by
  obtain ⟨inside, row, values, ports⟩ := walk
  refine ⟨inside, row, ports, fun w => ?_⟩
  have h := values w
  rw [show CompilerRingEquation.laneValue w lanes = lane w exprs by funext i; exact inputs w i] at h
  obtain ⟨a,b,c⟩ := emitted w cells.val start.val quotient.val cell.val exprs ⟨index, inside⟩
  exact ⟨h.a_eq.trans a.symm, h.b_eq.trans b.symm, h.c_eq.trans c.symm⟩

open Lean Elab Command in
run_cmd do
  let deps ← liftCoreM <| collectAxioms ``emitted
  unless deps.toList.all ([``propext, ``Classical.choice, ``Quot.sound].contains ·) do
    throwError "unexpected ring-model dependencies {deps}"

end Nightstream.CompilerRingModel
