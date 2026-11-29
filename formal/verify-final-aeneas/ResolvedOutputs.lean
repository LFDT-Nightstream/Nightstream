import PackagePieceInputs
import ResolvedStorage
import OutputLane
import CompilerPush
import OutputSelection
import OutputStateModel

open Aeneas Aeneas.Std compiler_delivery compiler_delivery.nightstream_fprime bounded_depth
open NightstreamFPrime NightstreamFPrime.Spec NightstreamFPrime.Layout NightstreamFPrime.Export
open NightstreamFPrime.Export.Generic NightstreamFPrime.Export.BoundedDepth
open NightstreamFPrime.Export.BoundedDepth.StepPackage
open scoped NightstreamFPrime.Spec.Compression.Production

namespace Nightstream.ResolvedOutputs

theorem starts {decoded : List bounded_depth.Piece} {pieces : List PackagePiece}
    (shape : List.Forall₂ PieceDecoding.PieceMatches decoded pieces) :
    ResolvedStorage.blockStarts decoded = (pieces.filterMap PackagePiece.block?).map Frame.Block.start := by
  induction shape with
  | nil => rfl
  | cons h _ rest =>
    cases h with
    | rows => exact rest
    | ring => exact rest
    | block => exact congrArg (List.cons _) rest

def words (form : R1CS.LinearCombination) : List (Nat × Nat) :=
  (ReferenceBlock.normalize (ReferenceBlock.terms form)).map fun (c,v) => (c,v.val)

theorem laneWords {width start block lane : Nat} (inside : lane < 16)
    (fits : start + block * 150 + 134 + 16 ≤ width) :
    words (OutputSelection.selectedForm width start (block,lane)) =
      (List.range 16).map fun i => (start + block * 150 + 134 + i, OutputStateModel.coefficient lane i) := by
  simp only [words, OutputSelection.selectedForm, Nat.mod_eq_of_lt inside,
    OutputStateModel.normalized ⟨lane,inside⟩ fits, List.map_map]
  apply List.map_congr_left
  intro i _
  have small : OutputStateModel.coefficient lane i < fieldModulus := by
    unfold OutputStateModel.coefficient fieldModulus
    (repeat' split) <;> decide
  exact Prod.ext rfl (Nat.mod_eq_of_lt small)

def tableMatches (builder : expand.Builder) (width sboxStart : Nat) (blocks : List Frame.Block) : Prop :=
  ∀ column : Usize, ∃ actual, CompilerPush.lookup builder column = .ok actual ∧
    actual.map (fun form => form.val.map fun e => (e.1.val, e.2.val)) =
      (Substitute.lookup (CircuitRelation.outputTable width sboxStart blocks) column.val).map words

theorem resolved {pkg : StepPackage} {builder : expand.Builder} {pieces : List PackagePiece}
    (reference : pkg.native = none)
    (decoded : List.Forall₂ PieceDecoding.PieceMatches pkg.pieces.val pieces)
    (run : expand.StepPackage.resolved_forms pkg = .ok (.Ok builder.forms)) :
    tableMatches builder pkg.width.val pkg.sbox_start.val (pieces.filterMap PackagePiece.block?) := by
  intro col
  obtain ⟨actual, read, cell⟩ := ResolvedStorage.reference reference run col
  refine ⟨actual, read, ?_⟩
  rw [OutputSelection.lookup, ← starts decoded]
  cases h : OutputSelection.select (ResolvedStorage.blockStarts pkg.pieces.val) col.val with
  | none =>
    rw [h] at cell
    cases actual <;> first | rfl | exact cell.elim
  | some owner =>
    obtain ⟨position,lane⟩ := owner
    rw [h] at cell
    cases actual with
    | none => exact cell.elim
    | some entries =>
      obtain ⟨inside,first,index,base,number,generated⟩ := cell
      obtain ⟨cells,fit⟩ := OutputLane.cells generated
      rw [base] at fit cells
      simp only [Option.map_some, Option.some.injEq]
      rw [laneWords inside fit]
      simpa only [number] using cells

end Nightstream.ResolvedOutputs
