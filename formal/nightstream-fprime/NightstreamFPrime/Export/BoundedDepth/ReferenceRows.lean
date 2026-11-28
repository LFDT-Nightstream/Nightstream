import NightstreamFPrime.Export.BoundedDepth.ReferencePlan
import NightstreamFPrime.Export.BoundedDepth.Parity
import NightstreamFPrime.Export.BoundedDepth.EmittedPackages
import NightstreamFPrime.Lifecycle.Stage1.Poseidon2HashChainV1

namespace NightstreamFPrime.Export.BoundedDepth.ReferenceRows

open NightstreamFPrime.Spec NightstreamFPrime.Circuit NightstreamFPrime.Layout
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Export.Generic

open ReferenceBlock (Form blockInputs normalize)

private def word (buf : ByteArray) (n : UInt64) : ByteArray := Id.run do
  let mut out := buf
  for i in [:8] do out := out.push (n >>> (8 * i.toUInt64)).toUInt8
  return out

private def port (buf : ByteArray) (entries : Form) : ByteArray := Id.run do
  let sorted := normalize entries
  let mut out := word buf sorted.length.toUInt64
  for (c, v) in sorted do
    out := word (word out c.toUInt64) v.val.toUInt64
  return out

private def writeRow (buf : ByteArray) (row : Fin 4 → Form) : ByteArray :=
  (List.finRange 4).foldl (fun b m => port b (row m)) buf

structure Source where
  pieces : List Pieces.Piece
  next : Nat
  batches : List WitnessBatch

def light (_ : Unit) : Source :=
  let program := Stage1.Poseidon2HashChainV1.program
  let ops := StepCompleteness.lightOps program StepRelation.keyRelation
  ⟨StepCompleteness.piecesOf ops (StepRelation.lightDigestColumn program),
    EmittedPackages.lightFresh program StepRelation.keyRelation, witnesses ops⟩

def refresh (_ : Unit) : Source :=
  let program := Stage1.Poseidon2HashChainV1.program
  let ops := StepCompleteness.refreshOps program StepRelation.keyRelation
  ⟨StepCompleteness.piecesOf ops (StepRelation.refreshDigestColumn program),
    EmittedPackages.refreshFresh program StepRelation.keyRelation, witnesses ops⟩

private def emit (out : IO.FS.Stream) (source : Source) : IO Unit := do
  let ⟨pieces, next, batches⟩ := source
  let width := EmittedPackages.sourceWidth
  unless ReferencePlan.geometry pieces next width do
    throw (IO.userError "reference pieces exceed their scope or plan capacity")
  let rows := CircuitRelation.relationRows CircuitRelation.publicColumns pieces next width
  let blocks := CircuitRelation.blocksOf pieces
  let start := CircuitRelation.sboxStart pieces next
  let outputs := Substitute.lookup (CircuitRelation.outputTable width start blocks)
  let runs := StepPackage.slotRuns CircuitRelation.publicColumns pieces next batches
  let mut buf := word (word ByteArray.empty rows.length.toUInt64) blocks.length.toUInt64
  buf := word buf runs.length.toUInt64
  for (first, count, kind) in runs do
    buf := word (word (word buf first.toUInt64) count.toUInt64) (SlotLayout.kindOf kind).width.toUInt64
  out.write buf
  buf := ByteArray.empty
  for row in rows do
    buf := writeRow buf (ReferencePlan.ordinary row)
    if buf.size ≥ 65536 then
      out.write buf
      buf := ByteArray.empty
  out.write buf
  let forms := ReferenceSbox.fastTemplate ()
  for (block, index) in blocks.zipIdx do
    let inputs := blockInputs outputs start index block
    buf := ByteArray.empty
    for pair in forms do
      buf := writeRow buf (ReferencePlan.sbox inputs pair)
    out.write buf
  out.flush

def run (args : List String) : IO Unit := do
  let out ← IO.getStdout
  match args with
  | ["light"] => emit out (light ())
  | ["refresh"] => emit out (refresh ())
  | _ => throw (IO.userError "usage: emitReferenceRows light|refresh")

end NightstreamFPrime.Export.BoundedDepth.ReferenceRows

def main := NightstreamFPrime.Export.BoundedDepth.ReferenceRows.run
