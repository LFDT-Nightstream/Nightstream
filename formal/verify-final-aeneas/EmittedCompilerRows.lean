import CompilerDelivery
import CompilerRingModel
import EmittedPackageBytes

open Aeneas Aeneas.Std Result compiler_delivery compiler_delivery.nightstream_fprime bounded_depth expand
open NightstreamFPrime.Export NightstreamFPrime.Export.Generic.Pieces
open NightstreamFPrime.Export.BoundedDepth.StepPackage Nightstream.SlotDecoding

namespace Nightstream.EmittedCompilerRows

def Step (before after : Builder) : PackagePiece → Prop
  | .rows rows => ∃ decoded, List.Forall₂ PieceDecoding.RowMatches decoded rows ∧
      CompilerOrdinaryRows.RowPorts before decoded after
  | .block _ _ => after = before
  | .ring cells start quotient lanes =>
    ∃ first last middle ranges, PlanRows.row_count before.rows = .ok first ∧
      CompilerRingRows.Walk (fun cell => CompilerRingRows.Walk
        (CompilerRingModel.emittedNode cells start quotient lanes cell) 128 0) cells 0 before middle ∧
      PlanRows.row_count middle.rows = .ok last ∧
      ranges.val = middle.rows.rings.val ++ [({start := first, «end» := last} : core.ops.range.Range Usize)] ∧
      after = {middle with rows := {middle.rows with rings := ranges}}

inductive Walk : List PackagePiece → Builder → Builder → Prop where
  | nil (b) : Walk [] b b
  | cons {piece pieces before middle out} (first last : Usize) :
      PlanRows.row_count before.rows = .ok first → Step before middle piece →
      PlanRows.row_count middle.rows = .ok last →
      ∀ ranges, ranges.val = middle.rows.piece_ranges.val ++ [({start := first, «end» := last} : core.ops.range.Range Usize)] →
      Walk pieces {middle with rows := {middle.rows with piece_ranges := ranges}} out →
      Walk (piece :: pieces) before out

private theorem step {p : StepPackage} {ed before i after piece manifest}
    (decoded : PieceDecoding.PieceMatches piece manifest) (reference : p.native = none)
    (source : CompilerTraversal.PieceAction p ed before i after piece) : Step before after manifest := by
  cases decoded with
  | rows matching =>
    exact ⟨_, matching, by simpa [CompilerTraversal.PieceAction, reference] using source⟩
  | block _ => exact source
  | @ring a b c lanes es matching =>
    have sameForm : CompilerRingModel.laneForm = PieceDecoding.sparse := by funext r; rfl
    obtain ⟨first, last, mid, ranges, atFirst, cells, atLast, appended, returned⟩ := source
    exact ⟨first, last, mid, ranges, atFirst,
      CompilerRingModel.ringWalk (lanes := lanes.deref) es (by
        simpa only [sameForm, alloc.vec.Vec.deref, Slice.from_val] using PieceDecoding.laneForms (rs := lanes) matching) cells, atLast, appended, returned⟩

private theorem pieces {p : StepPackage} {ed inputs i b out} (reference : p.native = none)
    (run : CompilerTraversal.Pieces p ed inputs i b out) {emitted}
    (matching : List.Forall₂ PieceDecoding.PieceMatches inputs emitted) : Walk emitted b out := by
  induction run generalizing emitted with
  | nil => cases matching; exact .nil _
  | cons _ first last atFirst source atLast ranges appended _ tail =>
    cases matching with
    | cons h hs => exact .cons first last atFirst (step h reference source) atLast ranges appended (tail hs)

structure Rows (pkg : StepPackage) (manifest : Manifest) (rows : PlanRows) : Prop where
  inputs : AtomParser.DecodedInputs pkg manifest
  traversal : CompilerTraversal.Traversal pkg rows
  emitted : ∃ b ordinary blocks height, b.width.val = manifest.width ∧ b.port.val = [] ∧
    b.rows.offsets.val = [0#usize] ∧ b.rows.columns.val = [] ∧ b.rows.coefficients.val = [] ∧
    expand.StepPackage.resolved_forms pkg = .ok (.Ok b.forms) ∧ Walk manifest.pieces b ordinary ∧
    PlanRows.row_count ordinary.rows = .ok height ∧
    CompilerTraversal.Blocks pkg pkg.pieces.val 0 {ordinary with rows := {ordinary.rows with ordinary := height}} blocks ∧
    CompilerStorage.Preserves blocks.rows rows

theorem fromPlan {pkg : StepPackage} {manifest : Manifest} {rows : PlanRows}
    (inputs : AtomParser.DecodedInputs pkg manifest) (run : expand.StepPackage.plan_rows pkg = .ok (.Ok rows)) :
    Rows pkg manifest rows := by
  have traversal := CompilerTraversal.planRows run
  obtain ⟨b, ordinary, blocks, _, height, width, port, offsets, columns, coefficients, forms, _, walk, count, bs, compact⟩ := traversal
  refine ⟨inputs, CompilerTraversal.planRows run, b, ordinary, blocks, height, ?_, port, offsets, columns,
    coefficients, forms, pieces inputs.native walk inputs.pieces, count, bs, ?_⟩
  · exact (congrArg UScalar.val width).trans inputs.width
  · exact compact.2

theorem fromBytes {light refresh : Slice U8} {cache : artifacts.Embedded} {left right : Manifest} {out : ExpandedPackages}
    (load : artifacts.from_bytes light refresh = .ok cache)
    (lightBytes : AtomParser.EmitsBytes left light) (refreshBytes : AtomParser.EmitsBytes right refresh)
    (expanded : cache.packages.expand_embedded = .ok (.Ok out)) :
    Rows cache.packages.light left out.light.rows ∧ Rows cache.packages.refresh right out.refresh.rows := by
  obtain ⟨lh, rh⟩ := AtomParser.embeddedInputs load lightBytes refreshBytes
  obtain ⟨_, lightPlan, refreshPlan⟩ := CompilerDelivery.templates expanded
  exact ⟨fromPlan lh lightPlan.rows, fromPlan rh refreshPlan.rows⟩

theorem initialized {cache : artifacts.Embedded} {out : ExpandedPackages}
    (created : artifacts.embedded.closure.Insts.CoreOpsFunctionFnOnceTupleEmbedded.call_once () () = .ok cache)
    (expanded : cache.packages.expand_embedded = .ok (.Ok out)) :
    ∃ light refresh left right, artifacts.LIGHT = .ok light ∧ artifacts.REFRESH = .ok refresh ∧
      artifacts.unpack light = .ok left ∧ artifacts.unpack refresh = .ok right ∧
      ∀ lm rm, AtomParser.EmitsBytes lm left.deref → AtomParser.EmitsBytes rm right.deref →
        Rows cache.packages.light lm out.light.rows ∧ Rows cache.packages.refresh rm out.refresh.rows := by
  obtain ⟨l, r, left, right, light, refresh, unpackL, unpackR, parsed⟩ := CompilerDelivery.initializer created
  refine ⟨l, r, left, right, light, refresh, unpackL, unpackR, fun _ _ lbytes rbytes => ?_⟩
  have raw : artifacts.from_bytes left.deref right.deref = .ok cache := by
    unfold artifacts.from_bytes
    rw [parsed]
    cases cache
    simp only [bind_ok, core.result.Result.expect]
  exact fromBytes raw lbytes rbytes expanded

open Lean Elab Command in
run_cmd do
  let declared ← liftCoreM <| collectAxioms ``initialized
  let parser ← liftCoreM <| collectAxioms ``artifacts.embedded.closure.Insts.CoreOpsFunctionFnOnceTupleEmbedded.call_once
  let planner ← liftCoreM <| collectAxioms ``BoundedDepthPackages.expand_embedded
  let core := [``propext, ``Classical.choice, ``Quot.sound]
  let unexpected := declared.toList.filter fun d =>
    !parser.contains d && !planner.contains d && !core.contains d
  unless unexpected.isEmpty do throwError "unexpected assumptions in emitted compiler rows: {unexpected}"

end Nightstream.EmittedCompilerRows
