import AdmissionKey
import AdmissionSource
import AdmissionWidths
import NightstreamFPrime.Export.BoundedDepth.StepRelation

open Aeneas Aeneas.Std Result nightstream CompressionTrace
open lifecycle.bounded_depth lifecycle.bounded_depth.compression
open neo_reductions.superneo_eval.factored
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Export.BoundedDepth NightstreamFPrime.Export.BoundedDepth.FinalVerifier

open scoped Production

noncomputable section
namespace Nightstream.FreshSelected

private abbrev Step := relation.CompiledStep

def compiledRows (s : Step) : Verifier.Factored F where
  rows := (MatrixStorage.portCount s.expanded.rows).val / 4
  columns := ((s.expanded.layout.width.val ⌈/⌉ 64) * 64) % UScalar.size .Usize
  entries m r := PhysicalRows.entries (MatrixStorage.entries s.expanded.rows) (4*r+m)
  start i := (s.expanded.layout.spans.starts.val[i]?.map UScalar.val).getD 0
  width i := (s.expanded.layout.spans.widths.val[i]?.map UScalar.val).getD 0
  ratio := ClaimRows.lane s.expanded.layout.spans.ratio

private theorem fromStorage {s : Step} {rows : FactoredRows} (storage : MatrixStorage.stored s rows) :
    compiledRows s = PhysicalRows.matrix rows := by
  obtain ⟨entries, slots, _, matrices, height, width⟩ := storage
  unfold compiledRows PhysicalRows.matrix
  rw [entries, slots, height, width, matrices]
  simp [MatrixStorage.slots, alloc.vec.Vec.deref, Slice.from_val]

def index (pc : U64) := (pc.wrapping_sub 1#u64).cast .Usize

private def compiled (self : BoundedDepth) (i : Fin 2) : Result Step :=
  alloc.rcs.arc.Arc.Insts.CoreOpsDerefDeref.deref alloc.alloc.Global
    (self.relations.val[i.val]'(by simpa using i.isLt)).step

private def ofCompiled (s : Step) : ProductionKey.LogicalRelation StepRelation.keyWidth StepRelation.keyPublicFits where
  cubeFits := StepRelation.keyCubeFits
  matrices m v c :=
    let r := NumericBooleanDomain.index v
    if r < (compiledRows s).rows then (compiledRows s).matrices.entry m.val r c.val else 0

private theorem fromRead {self : BoundedDepth} {i : Usize} {r : relation.Relation}
    (selected : self.relations.index_usize i = .ok r) {j : Fin 2} (indexOf : i.val = j.val)
    {s : Step} (read : alloc.rcs.arc.Arc.Insts.CoreOpsDerefDeref.deref alloc.alloc.Global r.step = .ok s) :
    compiled self j = .ok s := by
  have atIndex : self.relations.val[i.val]? = some r := by
    unfold Array.index_usize at selected
    cases h : self.relations.val[i.val]? <;> simp_all
  have hit : self.relations.val[j.val]'(by simpa using j.isLt) = r := by
    rw [indexOf, List.getElem?_eq_getElem (by simpa using j.isLt)] at atIndex
    exact Option.some.inj atIndex
  simpa only [compiled, hit] using read

private theorem index_eq {pc : U64} {cl : Claims StepRelation.keyWidth StepRelation.keyPublicFits}
    (same : cl.pc = pc.val) (valid : pc.val = 1 ∨ pc.val = 2) :
    (index pc).val = (freshIndex cl).val := by
  rcases valid with a | a
  · have p : pc = 1#u64 := UScalar.eq_of_val_eq a
    subst pc
    simp only [index, UScalar.cast_val_eq, show (U64.wrapping_sub 1#u64 1#u64).val = 0 by decide,
      Nat.zero_mod, freshIndex, same]
    rfl
  · have p : pc = 2#u64 := UScalar.eq_of_val_eq a
    subst pc
    simp only [index, UScalar.cast_val_eq, show (U64.wrapping_sub 2#u64 1#u64).val = 1 by decide,
      freshIndex, same]
    have h := (1#usize).hSize
    rw [UScalar.size_def] at h
    exact Nat.mod_eq_of_lt h


def Selected (self : BoundedDepth) (pc : U64) (cl : Claims StepRelation.keyWidth StepRelation.keyPublicFits)
    (params : neo_params.NeoParams) (header : neo_ccs.relations.CcsStructure neo_math.field.Fq)
    (output : ClaimRows.CE) (statements : alloc.vec.Vec ns_compress.Statement) : Prop :=
  let i := freshIndex cl
  ∃ (r : relation.Relation) (s : Step) (fr : FactoredRows) (last : ns_compress.Statement),
    (index pc).val = i.val ∧ self.relations.index_usize (index pc) = .ok r ∧
    r.«structure» = header ∧ r.params.inner = params ∧
    alloc.rcs.arc.Arc.Insts.CoreOpsDerefDeref.deref alloc.alloc.Global r.step = .ok s ∧
    BoundedDepth.statement_rows self (index pc) = .ok last.rows ∧
    statements.val.getLast? = some last ∧ last.claim = output ∧
    last.rows.factored = some fr ∧ MatrixStorage.stored s fr ∧
    compiled self i = .ok s ∧
    compiledRows s = PhysicalRows.matrix fr ∧
    ∀ outside, MatrixStorage.family self outside i.val = compiledRows s

theorem selected {self : BoundedDepth} {iteration steps slots st output params header}
    {cl : Claims StepRelation.keyWidth StepRelation.keyPublicFits}
    (envelope : Admission.FromEnvelope self steps cl)
    (checked : BoundedDepth.final_slots self iteration steps = .ok (.Ok slots))
    (ran : RecursiveTrace.UsesRelation self steps.pc params header)
    (built : TerminalStatements.Rows self steps.pc slots.deref output st) :
    Selected self steps.pc cl params header output st := by
  obtain ⟨running, last, order, _, row, claim, _⟩ := built
  obtain ⟨r, s, fr, selected, step, cache, fact, store⟩ := MatrixStorage.selectedStorage row
  obtain ⟨r', p, headerIndex, readParams, inner, cs⟩ := ran
  cases Result.ok.injEq.mp (selected.symm.trans headerIndex)
  obtain ⟨fr', lookup, same, _⟩ := MatrixStorage.lookupSelected row
  cases core.result.Result.Ok.inj (Result.ok.injEq.mp (fact.symm.trans same))
  obtain ⟨pc, _, _⟩ := envelope
  have i := index_eq pc (Admission.sourceChecks checked).2.1
  have compiledOk := fromRead selected i step
  have rows := fromStorage store
  refine ⟨r, s, fr, last, i, selected, Result.ok.injEq.mp cs, ?_, step, row, by simp [order], claim, cache, store, compiledOk, rows, ?_⟩
  · exact congrArg folding.params.Params.inner (Result.ok.injEq.mp readParams) |>.trans (Result.ok.injEq.mp inner)
  · intro outside
    unfold MatrixStorage.family
    rw [← i]
    change MatrixStorage.lookup self (index steps.pc).val = some fr at lookup
    rw [lookup, Option.map_some, Option.getD_some, rows]

private def inputStep (c : circuit.Circuit) (i : Fin 2) : Result Step := do
  let ptr := c.steps.steps.val[i.val]'(by simpa using i.isLt)
  let owned ← alloc.rcs.arc.Arc.Insts.CoreCloneClone.clone alloc.alloc.Global.Insts.CoreAllocAllocatorClone ptr
  alloc.rcs.arc.Arc.Insts.CoreOpsDerefDeref.deref alloc.alloc.Global owned

def packageKeys (c : circuit.Circuit) (i : Fin 2) :
    CircuitKey StepRelation.keyWidth StepRelation.keyPublicFits where
  digest := match (TerminalProfile.keyDigests c.steps).match with
    | .ok keys => TranscriptEvents.fields (keys.val[i.val]'(by simpa using i.isLt)).val
    | _ => []
  relation := match (inputStep c i).match with
    | .ok s => ofCompiled s
    | _ => StepRelation.keyRelation

def FromPackage (c : circuit.Circuit) (self : BoundedDepth) (i : Fin 2)
    (header : neo_ccs.relations.CcsStructure neo_math.field.Fq) : Prop :=
  ∃ s n, inputStep c i = .ok s ∧ compiled self i = .ok s ∧
    (packageKeys c i).relation = ofCompiled s ∧ (∀ outside, MatrixStorage.family self outside i.val = compiledRows s) ∧
    (compiledRows s).rows = n.val ∧ s.expanded.rows.row_count = .ok n ∧
    relation.verifier_structure n s.expanded.layout.width = .ok (.Ok header) ∧
    ∀ commitment x, (CompressionFresh.statement (packageKeys c i).relation commitment x).matrixSource =
      RingMatrixSource.source cubeVariables 1 0 productionProfile.ccsMatrices StepRelation.keyWidth
        (ofCompiled s).matrices ProductionRelation.polynomial

theorem fromPackage {c engine bits v pc cl params header output st}
    (setup : circuit.Circuit.verifier c engine bits = .ok (.Ok v))
    (same : Selected v.lifecycle pc cl params header output st) :
    FromPackage c v.lifecycle (freshIndex cl) header := by
  obtain ⟨r, s, fr, last, idx, picked, eq, _, actual, _, _, _, _, _, compiledOk, _, family⟩ := same
  obtain ⟨⟨s', n, read, rows, built⟩, ptr, source, cloned⟩ := TerminalProfile.header setup picked
  cases Result.ok.injEq.mp (actual.symm.trans read)
  have bound : (index pc).val < 2 := idx ▸ (freshIndex cl).isLt
  have atIndex := Array.index_usize_spec c.steps.steps (index pc) (by simpa using bound)
  rw [source, WP.spec_ok] at atIndex
  have owned : inputStep c (freshIndex cl) = .ok s := by
    unfold inputStep
    simp only [idx] at atIndex
    simp only [← atIndex, cloned, bind_ok, actual]
  have model : (packageKeys c (freshIndex cl)).relation = ofCompiled s := by simp [packageKeys, owned]
  refine ⟨s, n, owned, compiledOk, model, family, (MatrixStorage.rowCount rows).symm,
    rows, eq ▸ built, ?_⟩
  intro commitment x
  rw [model]
  rfl

private theorem represented {s : Step} (cover : (compiledRows s).columns / 64 ≤ 2^19)
    (inside : (compiledRows s).rows ≤ 2^cubeVariables) :
    Claim.Represents (compiledRows s).matrices (ofCompiled s).matrices := by
  refine ⟨?_, inside, ?_⟩
  · change 64 * ((compiledRows s).columns / 64) ≤ _
    exact (Nat.mul_le_mul_left 64 cover).trans (by decide)
  · intro m r c hr hc
    have small : c < StepRelation.keyWidth := by
      change c < 64 * ((compiledRows s).columns / 64) at hc
      exact lt_of_lt_of_le hc ((Nat.mul_le_mul_left 64 cover).trans (by decide))
    simp only [small, _root_.dite_true, ofCompiled, NumericBooleanDomain.index_vertex]
    rfl

private theorem activeRow {self : BoundedDepth} {iteration steps slots st output}
    (checked : BoundedDepth.final_slots self iteration steps = .ok (.Ok slots))
    (built : TerminalStatements.Rows self steps.pc slots.deref output st)
    (i : Fin (Admission.mode self.compression).slots) :
    ∃ (j : Usize) (row : ns_compress.Statement), j.val = i.val ∧ row ∈ st.val ∧
      BoundedDepth.statement_rows self j = .ok row.rows ∧ row.claim.r.val.length = 28 := by
  obtain ⟨running, last, order, pairs, _⟩ := built
  obtain ⟨contents, details⟩ := FinalClaimDimensions.slotDetails checked
  have within : i.val < slots.val.length := by
    rw [contents, (Admission.sourceChecks checked).2.2.1]
    exact i.isLt
  have hi : i.val < slots.deref.val.zipIdx.length := by
    simpa only [List.length_zipIdx, alloc.vec.Vec.deref, Slice.from_val] using within
  have hr : i.val < running.length := pairs.length_eq ▸ hi
  obtain ⟨j, _, hj, chosen, _, claim, _⟩ := pairs.get (i := i.val) hi hr
  simp only [List.get_eq_getElem, List.getElem_zipIdx, Nat.zero_add] at hj claim chosen
  refine ⟨j, running[i.val], hj, ?_, chosen, ?_⟩
  · rw [order]
    exact List.mem_append_left _ (List.getElem_mem _)
  · rw [claim]
    simp only [alloc.vec.Vec.deref, Slice.from_val]
    exact (details _ (List.getElem_mem _)).1.2

private theorem rowDomain {self : BoundedDepth} {iteration steps slots st output}
    (outside : Verifier.Factored F)
    (checked : BoundedDepth.final_slots self iteration steps = .ok (.Ok slots))
    (built : TerminalStatements.Rows self steps.pc slots.deref output st)
    (i : Fin (Admission.mode self.compression).slots)
    (extent : ∀ row ∈ st.val, row.claim.r.val.length = 28 →
      ∃ dims, ns_compress.Statement.shape row = .ok dims ∧ dims.rows.val ≤ 2^28) :
    (MatrixStorage.family self outside i.val).rows ≤ 2^28 := by
  obtain ⟨j, row, idx, member, read, point⟩ := activeRow checked built i
  obtain ⟨_, _, fr, _, _, cached, factored, _⟩ := MatrixStorage.selectedStorage read
  obtain ⟨fr', lookup, factored', _⟩ := MatrixStorage.lookupSelected read
  cases core.result.Result.Ok.inj (Result.ok.injEq.mp (factored.symm.trans factored'))
  obtain ⟨dims, shape, bound⟩ := extent row member point
  simp only [ns_compress.Statement.shape, cached, Result.ok.injEq] at shape
  subst dims
  rw [← idx]
  simpa only [MatrixStorage.family, lookup, Option.map_some, Option.getD_some, PhysicalRows.matrix] using bound

theorem represents {self : BoundedDepth} {c iteration steps slots st output header shape cap key}
    {cl : Claims StepRelation.keyWidth StepRelation.keyPublicFits} (outside : Verifier.Factored F)
    (envelope : Admission.FromEnvelope self steps cl)
    (key30 : key.schedules.key_vars.val = 30)
    (keySize : BoundedDepth.check_key_size self key = .ok (.Ok ()))
    (checked : BoundedDepth.final_slots self iteration steps = .ok (.Ok slots))
    (origin : FromPackage c self (freshIndex cl) header)
    (built : TerminalStatements.Rows self steps.pc slots.deref output st)
    (placed : ns_compress.layout st.deref cap = .ok (.Ok shape)) :
    Claim.Represents (MatrixStorage.family self outside (freshIndex cl).val).matrices
      (packageKeys c (freshIndex cl)).relation.matrices := by
  obtain ⟨s, _, _, _, cfg, family, _⟩ := origin
  obtain ⟨w, bound, read, sel, measured⟩ := Admission.acceptedKey keySize
  have eq : bound = 524288#usize := Result.ok.injEq.mp (measured.symm.trans (Admission.key30Blocks key30))
  subst bound
  have small := (Admission.sourceKey30 sel).2
  obtain ⟨_, widths⟩ := Admission.nativeWidths outside checked built placed read small
  obtain ⟨pc, _, _⟩ := envelope
  have idx : (freshIndex cl).val < (Admission.mode self.compression).slots := by
    cases m : Admission.mode self.compression with
    | both => exact (freshIndex cl).isLt
    | light =>
      have one := (Admission.sourceChecks checked).2.2.2 m
      simp [freshIndex, Mode.slots, pc, one]
  let i : Fin (Admission.mode self.compression).slots := ⟨(freshIndex cl).val, idx⟩
  have cover := (widths i).2.trans small
  have rows := rowDomain outside checked built i (fun _ member point =>
    LayoutWidth.rowCube placed (by simpa only [alloc.vec.Vec.deref, Slice.from_val] using member) point)
  rw [family outside, cfg]
  refine represented ?_ ?_
  · rw [← family outside]
    exact cover
  · rw [← family outside]
    exact rows

end Nightstream.FreshSelected
