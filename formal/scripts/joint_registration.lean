import scripts.Create.JointAssignment
import scripts.Create.JointOrderedEquivalence
import VCVio.Algorithms.Sha2

open CreateHistory CreateHistory.JointCircuit ProtogaLattice.Exec.Memory
open Lean (Json)
open private CreateHistory.JointCircuit.Lowering.checkOrderedLayout from scripts.Create.JointOrderedEquivalence

private def appendWord (out : ByteArray) (n : Nat) : ByteArray := Id.run do
  let mut bytes := out
  for i in [:8] do bytes := bytes.push (n.toUInt64 >>> (8 * i).toUInt64).toUInt8
  return bytes

private def writeRegistration (path : System.FilePath) (r : Registration) (z : Array Nat) :
    IO Unit := do
  let trace := #[r.inputs] ++ r.defines.map (fun i => i.elim 0 (· + 1)) ++ z
  IO.FS.writeBinFile (path.addExtension "trace") (trace.foldl appendWord ByteArray.empty)
  let file ← IO.FS.Handle.mk path .write
  let header := z.extract 1 9 ++ #[r.defines.size, r.spans.size] ++ r.spans
  file.write (header.foldl appendWord ByteArray.empty)
  for matrix in r.cells do
    let mut bytes := appendWord (ByteArray.emptyWithCapacity (8 + matrix.size * 24)) matrix.size
    for cell in matrix do
      bytes := appendWord (appendWord (appendWord bytes cell.row) cell.col) cell.value
    file.write bytes

private def initial (c : Capture) (aux : Nat) : Array Nat := Id.run do
  let app := (c.values.extract c.app_in.1 c.app_in.2).toList.map natWord
  let header := [c.rom.size, c.ram.size, c.ops.size, app.length, aux].map natWord
  let rom := Joint.digest JointProgram.Domain.rom.tag (c.rom.toList.map natWord)
  let ram := Joint.digest JointProgram.Domain.ram.tag (c.ram.toList.map natWord)
  return (Joint.digest JointProgram.Domain.committed.tag (header ++ rom ++ ram ++ app)).toArray.map Fin.val

private def exportLane (dir : System.FilePath) (native : Option System.FilePath)
    (lane : Nat) (c : Capture) (rows : Rows) : IO Unit := do
  let app ← application c rows
  let plan := captureFragment .committedBoundary c app
  let base ← captureInputs plan.1 c app #[]
  let prior := #[0,0,0,0]
  let inputs := base ++ prior ++ initial c app.inputs.size ++ Array.replicate JointProgram.indexBits 0
  let file := s!"{lane}-Ordered"
  let r ← IO.ofExcept (registerOrdered plan.1 plan.2 ⟨c.rom,rfl⟩)
  let z ← IO.ofExcept (r.execute prior inputs)
  match native with
  | none => writeRegistration (dir / file) r z
  | some source =>
    let data ← IO.FS.readBinFile (source / file)
    let trace ← IO.FS.readBinFile ((dir / file).addExtension "trace")
    let some (actual,assignment) := Native.decode data trace
      | throw (IO.userError s!"invalid native registration for {file}")
    unless actual = r ∧ assignment = z do
      throw (IO.userError s!"native registration differs for {file}")
    unless Native.checkAssignment actual assignment do
      throw (IO.userError s!"invalid assignment for {file}")
    if Native.checkAssignment actual (assignment.modify 5 (· + 1)) then
      throw (IO.userError s!"accepted altered output column for {file}")
  unless CreateHistory.JointCircuit.Lowering.checkOrderedLayout plan.1 r do
    throw (IO.userError s!"invalid joint layout for {file}")
  IO.println s!"{file} {r.defines.size} rows, {r.spans.size} spans"

def main (args : List String) : IO Unit := do
  let (directory,native) ← match args with
    | [dir] => pure (dir, none)
    | [dir,"--check",src] => pure (dir, some (System.FilePath.mk src))
    | _ => throw (IO.userError "expected fixture directory [--check native-directory]")
  let dir : System.FilePath := directory
  let read := fun name : String => do IO.ofExcept (Json.parse (← IO.FS.readFile (dir / name)))
  let input ← read "input.json"
  let digest ← IO.ofExcept (input.getObjValAs? (Array Nat) "digest")
  let actual := (VCVio.Algorithms.Sha2.sha256 (← IO.FS.readBinFile (dir / "create.cbor"))).data
  unless actual.map UInt8.toNat == digest do throw (IO.userError "invalid transaction ID")
  let #[coord, utxo, links] ← IO.ofExcept (input.getObjValAs? (Array Capture) "lanes")
    | throw (IO.userError "expected three lanes")
  let #[wasm, il] ← IO.ofExcept (Lean.fromJson? (α := Array Rows) (← read "rows.json"))
    | throw (IO.userError "expected WASM and interleaving constraints")
  exportLane dir native 0 coord wasm
  exportLane dir native 1 utxo wasm
  exportLane dir native 2 links il
