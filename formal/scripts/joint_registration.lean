import scripts.Create.JointSparseProof
import scripts.Create.JointEndpointProof
import scripts.Create.JointSlotProof
import VCVio.Algorithms.Sha2

open CreateHistory CreateHistory.JointCircuit ProtogaLattice.Exec.Memory
open Lean (Json)

private def appendWord (out : ByteArray) (n : Nat) : ByteArray := Id.run do
  let mut bytes := out
  for i in [:8] do bytes := bytes.push (n.toUInt64 >>> (8 * i).toUInt64).toUInt8
  return bytes

private def writeRegistration (path : System.FilePath) (r : Registration) (z : Array Nat) :
    IO Unit := do
  let trace := r.defines.map (fun i => i.getD 0) ++ z
  IO.FS.writeBinFile (path.addExtension "trace") (trace.foldl appendWord ByteArray.empty)
  let file ← IO.FS.Handle.mk path .write
  let header := z.extract 1 9 ++ #[r.defines.size, r.spans.size] ++ r.spans
  file.write (header.foldl appendWord ByteArray.empty)
  for matrix in r.cells do
    let mut bytes := appendWord (ByteArray.emptyWithCapacity (8 + matrix.size * 24)) matrix.size
    for cell in matrix do
      bytes := appendWord (appendWord (appendWord bytes cell.row) cell.col) cell.value
    file.write bytes

private def initial (mode : Transition) (c : Capture) (aux : Nat) : Array Nat := Id.run do
  if mode == .history then return #[0,0,0,0]
  let app := (c.values.extract c.app_in.1 c.app_in.2).toList.map natWord
  if mode == .boundary then
    return (Joint.root c.ops.size aux c.rom.toList c.ram.toList app).toArray.map Fin.val
  let header := [c.rom.size, c.ram.size, c.ops.size, app.length, aux].map natWord
  let rom := Joint.digest JointProgram.Domain.rom.tag (c.rom.toList.map natWord)
  let ram := Joint.digest JointProgram.Domain.ram.tag (c.ram.toList.map natWord)
  return (Joint.digest mode.boundaryDomain.tag (header ++ rom ++ ram ++ app)).toArray.map Fin.val

private def exportLane (dir : System.FilePath) (lane : Nat) (c : Capture) (rows : Rows)
    (tx : Array Nat) : IO Unit := do
  let app ← application c rows
  for (mode, name) in [(JointProgram.Mode.boundary, "Boundary"), (.committedBoundary, "CommittedBoundary"),
      (.history, "History")] do
    let plan := captureFragment mode c app
    let r ← IO.ofExcept (register plan.1 plan.2 ⟨c.rom, rfl⟩)
    let inputs ← captureInputs plan.1 c app (tx.extract 0 mode.txWords)
    let z ← IO.ofExcept (r.execute (initial mode c app.inputs.size) inputs)
    writeRegistration (dir / s!"{lane}-{name}") r z
    IO.println s!"{lane}-{name} {r.defines.size} rows, {r.spans.size} spans"

def main (args : List String) : IO Unit := do
  let [directory] := args | throw (IO.userError "expected a directory with input.json and rows.json")
  let dir : System.FilePath := directory
  let read := fun name : String => do IO.ofExcept (Json.parse (← IO.FS.readFile (dir / name)))
  let input ← read "input.json"
  let digest ← IO.ofExcept (input.getObjValAs? (Array Nat) "digest")
  let actual := (VCVio.Algorithms.Sha2.sha256 (← IO.FS.readBinFile (dir / "create.cbor"))).data
  unless actual.map UInt8.toNat == digest do throw (IO.userError "invalid transaction ID")
  let tx := (Array.range 8).map fun i =>
    (digest.extract (4*i) (4*i+4)).foldr (fun x y => x + 256 * y) 0
  let #[coord, utxo, links] ← IO.ofExcept (input.getObjValAs? (Array Capture) "lanes")
    | throw (IO.userError "expected three lanes")
  let #[wasm, il] ← IO.ofExcept (Lean.fromJson? (α := Array Rows) (← read "rows.json"))
    | throw (IO.userError "expected WASM and interleaving constraints")
  exportLane dir 0 coord wasm tx
  exportLane dir 1 utxo wasm tx
  exportLane dir 2 links il tx
