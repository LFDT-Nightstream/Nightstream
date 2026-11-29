import CompilerRingRows
import LaneInputs
import NightstreamFPrime.Export.BoundedDepth.ReferencePlan

open compiler_delivery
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

open Aeneas Aeneas.Std nightstream_fprime bounded_depth
open NightstreamFPrime.Export.Package

def laneForm (r : Linear) : SparseCombination :=
  ⟨r.constant.val, r.terms.val.map (fun term => ⟨term.1.val, term.2.val⟩)⟩

private theorem value (w : Nat → F) (r : Linear) :
    CompilerRingForms.value w r = form w (laneForm r).toR1CS := by
  have cast (n : Nat) : fieldValue n = (n : F) := rfl
  simp [CompilerRingForms.value, PortRows.input, CompilerRingWeights.word, form,
    ReferenceSbox.dot, ReferenceBlock.terms, laneForm, SparseCombination.toR1CS,
    List.map_map, Function.comp_def, cast, mul_comm]

private theorem zeroForm (w : Nat → F) : form w (PieceRows.laneCombination 0) = 0 := by
  change 0 * w 0 + 0 = 0
  simp

private theorem decodedLane (w : Nat → F) (rs : List Linear) (es : List Expr)
    (matching : LaneInputs.Match (rs.map laneForm) es) (i : Nat) :
    (rs[i]?.map (CompilerRingForms.value w)).getD 0 = lane w es i := by
  induction rs generalizing es i with
  | nil =>
    cases matching
    simpa [lane] using (zeroForm w).symm
  | cons r rs ih =>
    cases matching with
    | cons eq rest =>
      cases i with
      | zero =>
        simp [lane, PieceRows.laneCombination, eq, value]
      | succ i => exact ih _ rest i

open Aeneas Aeneas.Std nightstream_fprime bounded_depth in
theorem node {cells start quotient cell : Usize} {lanes : Slice Linear} {b out : expand.Builder}
    {index : Nat} (walk : CompilerRingRows.Node cells start quotient lanes cell index b out)
    (exprs : List Expr)
    (inputs : LaneInputs.Match (lanes.val.map laneForm) exprs) :
    ∃ (inside : index < 128) (row : Row),
      let ideal := PieceRows.ringRow cells.val start.val quotient.val exprs cell.val ⟨index, inside⟩
      CompilerOrdinaryRows.RowPorts b [row] out ∧ ∀ w,
        CompilerRingForms.value w row.a = form w ideal.a ∧ CompilerRingForms.value w row.b = form w ideal.b ∧
        CompilerRingForms.value w row.c = form w ideal.c := by
  obtain ⟨inside, row, values, ports⟩ := walk
  refine ⟨inside, row, ports, fun w => ?_⟩
  have h := values w
  rw [show CompilerRingEquation.laneValue w lanes = lane w exprs by funext i; exact decodedLane w lanes.val exprs inputs i] at h
  obtain ⟨a,b,c⟩ := emitted w cells.val start.val quotient.val cell.val exprs ⟨index, inside⟩
  exact ⟨h.a_eq.trans a.symm, h.b_eq.trans b.symm, h.c_eq.trans c.symm⟩

private theorem normalizeEq {a b : ReferenceBlock.Form}
    (same : ∀ w, ReferenceSbox.dot a w = ReferenceSbox.dot b w) :
    ReferenceBlock.normalize a = ReferenceBlock.normalize b := by
  have sorted := ReferenceBlock.normalize_sorted
  have distinct (f : ReferenceBlock.Form) : (ReferenceBlock.normalize f).Nodup :=
    (sorted f).imp fun {_ _} lt eq => (Nat.ne_of_lt lt) (congrArg Prod.fst eq)
  apply List.Perm.eq_of_pairwise (fun _ _ _ _ h k => (Nat.lt_asymm h k).elim) (sorted a) (sorted b)
  apply (List.perm_ext_iff_of_nodup (distinct a) (distinct b)).2
  rintro ⟨k,v⟩
  simp only [ReferenceBlock.normalize_mem, same]

def beforeSubstitution (r : Linear) (lc : R1CS.LinearCombination) : Prop :=
  ReferenceBlock.normalize (ReferenceBlock.terms (laneForm r).toR1CS) =
    ReferenceBlock.normalize (ReferenceBlock.terms lc)

def emittedNode (cells start quotient : Nat) (lanes : List Expr) (cell index : Nat)
    (b out : expand.Builder) : Prop :=
  ∃ (inside : index < 128) (row : Row),
    let ideal := PieceRows.ringRow cells start quotient lanes cell ⟨index, inside⟩
    CompilerOrdinaryRows.RowPorts b [row] out ∧ beforeSubstitution row.a ideal.a ∧
      beforeSubstitution row.b ideal.b ∧ beforeSubstitution row.c ideal.c

private theorem walkMap {step step' : Nat → expand.Builder → expand.Builder → Prop}
    (f : ∀ i b out, step i b out → step' i b out) {finish i b out}
    (h : CompilerRingRows.Walk step finish i b out) : CompilerRingRows.Walk step' finish i b out := by
  induction h with
  | done => exact .done _
  | next inside s _ tail => exact .next inside (f _ _ _ s) tail

theorem ringWalk {cells start quotient : Usize} {lanes : Slice Linear} {b out : expand.Builder}
    (exprs : List Expr) (inputs : LaneInputs.Match (lanes.val.map laneForm) exprs)
    (walk : CompilerRingRows.Walk (CompilerRingRows.Cell cells start quotient lanes) cells.val 0 b out) :
    CompilerRingRows.Walk (fun cell => CompilerRingRows.Walk
      (emittedNode cells.val start.val quotient.val exprs cell) 128 0) cells.val 0 b out := by
  refine walkMap (fun i before after cell => ?_) walk
  obtain ⟨cell, rfl, h⟩ := cell
  refine walkMap (fun j first last step => ?_) h
  obtain ⟨inside, row, trace, forms⟩ := node step exprs inputs
  refine ⟨inside, row, trace, ?_, ?_, ?_⟩
  all_goals
    apply normalizeEq
    intro w
    first
    | exact (value w _).symm.trans (forms w).1
    | exact (value w _).symm.trans (forms w).2.1
    | exact (value w _).symm.trans (forms w).2.2

theorem ring {cells start quotient : Usize} {lanes : Slice Linear} {b out : expand.Builder}
    (exprs : List Expr) (inputs : LaneInputs.Match (lanes.val.map laneForm) exprs)
    (run : expand.Builder.push_ring b cells start quotient lanes = .ok (.Ok (),out)) :
    CompilerRingRows.Walk (fun cell => CompilerRingRows.Walk
      (emittedNode cells.val start.val quotient.val exprs cell) 128 0) cells.val 0 b out :=
  ringWalk exprs inputs (CompilerRingRows.traversal run)

open Lean Elab Command in
run_cmd do
  let deps ← liftCoreM <| collectAxioms ``emitted
  unless deps.toList.all ([``propext, ``Classical.choice, ``Quot.sound].contains ·) do
    throwError "unexpected ring-model dependencies {deps}"

end Nightstream.CompilerRingModel
