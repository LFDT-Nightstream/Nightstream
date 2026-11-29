import EmittedCompilerRows
import ResolvedOutputs
import NightstreamFPrime.Export.BoundedDepth.ReferenceRows

open Aeneas Aeneas.Std compiler_delivery compiler_delivery.nightstream_fprime bounded_depth expand
open NightstreamFPrime.Circuit NightstreamFPrime.Export NightstreamFPrime.Export.Generic NightstreamFPrime.Export.BoundedDepth
open NightstreamFPrime.Export.BoundedDepth.StepPackage

namespace Nightstream.ReferenceCompilerRows

abbrev Region := Nat × Nat × Nat × Nat × Nat

def manifest (source : ReferenceRows.Source) (index : Nat) (region : Region) (witness : List WitnessBatch) :
    NightstreamFPrime.Export.BoundedDepth.StepPackage.Package :=
  packageOf index CircuitRelation.publicColumns source.pieces source.next EmittedPackages.sourceWidth
    source.batches region witness

private abbrev offsets (b : Builder) := b.rows.offsets.val.length

private theorem rowOffsets {b out : Builder} {rs : List Row}
    (run : CompilerOrdinaryRows.RowPorts b rs out) : offsets out = offsets b + 4 * rs.length := by
  induction run with
  | nil => simp
  | cons _ _ _ _ _ _ _ _ _ _ writes _ ih =>
    have sizes := congrArg List.length writes
    simp only [List.length_append, List.length_cons, List.length_nil] at sizes
    unfold offsets at *
    simp only [List.length_cons]
    omega

private theorem steps {step : Nat → Builder → Builder → Prop} {i finish b out} (cost : Nat)
    (size : ∀ i b out, step i b out → offsets out = offsets b + cost)
    (h : CompilerRingRows.Walk step finish i b out) :
    offsets out = offsets b + (finish - i) * cost := by
  induction h with
  | done => simp
  | @next i b mid out inside tick _ ih =>
    rw [ih, size _ _ _ tick]
    have diff : finish - i = (finish - (i+1)) + 1 := by omega
    rw [diff, Nat.add_mul, Nat.one_mul]
    omega

private theorem pieceOffsets {p : PackagePiece} {b out} (advance : EmittedCompilerRows.Step b out p) :
    offsets out = offsets b + 4 * p.relationRows.length := by
  cases p with
  | rows rs =>
    obtain ⟨xs, matched, ports⟩ := advance
    simpa only [PackagePiece.relationRows, ← matched.length_eq] using rowOffsets ports
  | block start es =>
    change out = b at advance
    simp [advance, PackagePiece.relationRows]
  | ring n start q lanes =>
    obtain ⟨_,_,mid,_,_,walk,_,_,rfl⟩ := advance
    have counts := steps (128*4) (fun cell pre post nodes => by
      have emitted := steps 4 (fun _ _ _ node => by
        obtain ⟨_,row,trace,_⟩ := node
        simpa using rowOffsets trace) nodes
      simpa using emitted) walk
    change offsets mid = _
    simp only [PackagePiece.relationRows, PieceRows.ringRows, List.length_flatMap, List.length_ofFn,
      List.map_const', List.sum_replicate, List.length_range, smul_eq_mul]
    simp only [Nat.sub_zero] at counts
    omega

private theorem walkOffsets {ps : List PackagePiece} {b out} (run : EmittedCompilerRows.Walk ps b out) :
    offsets out = offsets b + 4 * (ps.flatMap PackagePiece.relationRows).length := by
  induction run with
  | nil => simp
  | @cons piece pieces before middle out first last _ step _ _ _ _ ih =>
    have done := pieceOffsets step
    change offsets out = offsets middle + 4 * (pieces.flatMap PackagePiece.relationRows).length at ih
    simp only [List.flatMap_cons, List.length_append]
    omega

private theorem sourceCount (source : ReferenceRows.Source) :
    ((packagePieces source.pieces source.next).flatMap PackagePiece.relationRows).length =
      RelationFits.relationRowCount source.pieces := by
  have same := pieceRows_packageOf 0 CircuitRelation.publicColumns source.pieces source.next
    EmittedPackages.sourceWidth source.batches (0,0,0,0,0)
  change (packagePieces source.pieces source.next).flatMap PackagePiece.relationRows = _ at same
  rw [same, PieceRowsCompleteness.lowerPieces_eq, RelationFits.lowerList_length]
  rfl

structure Expansion (source : ReferenceRows.Source) (pkg : StepPackage) (rows : PlanRows) : Prop where
  width : pkg.width.val = EmittedPackages.sourceWidth
  sboxStart : pkg.sbox_start.val = CircuitRelation.sboxStart source.pieces source.next
  pieces : ∃ initial ordinary blocks height,
    initial.width.val = EmittedPackages.sourceWidth ∧ initial.port.val = [] ∧
    initial.rows.offsets.val = [0#usize] ∧ initial.rows.columns.val = [] ∧ initial.rows.coefficients.val = [] ∧
    ResolvedOutputs.tableMatches initial EmittedPackages.sourceWidth
      (CircuitRelation.sboxStart source.pieces source.next) (CircuitRelation.blocksOf source.pieces) ∧
    EmittedCompilerRows.Walk (packagePieces source.pieces source.next) initial ordinary ∧
    ordinary.rows.offsets.val.length = 1 + 4 * RelationFits.relationRowCount source.pieces ∧
    PlanRows.row_count ordinary.rows = .ok height ∧
    CompilerTraversal.Blocks pkg pkg.pieces.val 0 {ordinary with rows := {ordinary.rows with ordinary := height}} blocks ∧
    CompilerStorage.Preserves blocks.rows rows

private theorem expanded {source pkg rows index region witness}
    (h : EmittedCompilerRows.Rows pkg (manifest source index region witness) rows) : Expansion source pkg rows := by
  obtain ⟨b, ordinary, blocks, height, width, empty, first, cols, coeffs, forms, walk, count, blockWalk, shared⟩ := h.emitted
  have size := walkOffsets walk
  change offsets ordinary = offsets b + 4 * ((packagePieces source.pieces source.next).flatMap _).length at size
  unfold offsets at size
  rw [first, sourceCount] at size
  have table := ResolvedOutputs.resolved h.inputs.native h.inputs.pieces forms
  rw [h.inputs.width, h.inputs.sboxStart] at table
  change ResolvedOutputs.tableMatches b EmittedPackages.sourceWidth _
    ((packagePieces source.pieces source.next).filterMap PackagePiece.block?) at table
  rw [SlotRuns.packagePieces_blocks] at table
  exact ⟨h.inputs.width, h.inputs.sboxStart, b, ordinary, blocks, height, width, empty, first, cols, coeffs,
    table, walk, size, count, blockWalk, shared⟩

theorem reference {light refresh : Slice U8} {cache : artifacts.Embedded} {out : ExpandedPackages}
    {lightRegion refreshRegion : Region} {lightWitness refreshWitness : List WitnessBatch}
    (load : artifacts.from_bytes light refresh = .ok cache)
    (lightBytes : AtomParser.EmitsBytes (manifest (ReferenceRows.light ()) 0 lightRegion lightWitness) light)
    (refreshBytes : AtomParser.EmitsBytes (manifest (ReferenceRows.refresh ()) 1 refreshRegion refreshWitness) refresh)
    (run : cache.packages.expand_embedded = .ok (.Ok out)) :
    Expansion (ReferenceRows.light ()) cache.packages.light out.light.rows ∧
    Expansion (ReferenceRows.refresh ()) cache.packages.refresh out.refresh.rows := by
  obtain ⟨left,right⟩ := EmittedCompilerRows.fromBytes load lightBytes refreshBytes run
  exact ⟨expanded left, expanded right⟩

open Lean Elab Command in
run_cmd do
  let actual ← liftCoreM <| collectAxioms ``reference
  let mut allowed := [``propext, ``Classical.choice, ``Quot.sound]
  for ancestor in [``EmittedCompilerRows.fromBytes] do
    let deps ← liftCoreM <| collectAxioms ancestor
    allowed := deps.toList ++ allowed
  let extra := actual.toList.filter fun d => !allowed.contains d
  unless extra.isEmpty do throwError "unexpected ReferenceCompilerRows assumptions {extra}"

end Nightstream.ReferenceCompilerRows
