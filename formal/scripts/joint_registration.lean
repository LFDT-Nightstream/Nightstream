import scripts.Create.JointAssignment
import scripts.Create.JointEquivalence
import VCVio.Algorithms.Sha2

open CreateHistory CreateHistory.JointCircuit ProtogaLattice.Exec.Memory
open Lean (Json)
open private CreateHistory.JointCircuit.Lowering.checkLayout from scripts.Create.JointEquivalence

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

private def initial (mode : Transition) (c : Capture) (aux : Nat) : Array Nat := Id.run do
  if mode == .history then return #[0,0,0,0]
  let app := (c.values.extract c.app_in.1 c.app_in.2).toList.map natWord
  if mode == .boundary then
    return (Joint.root c.ops.size aux c.rom.toList c.ram.toList app).toArray.map Fin.val
  let header := [c.rom.size, c.ram.size, c.ops.size, app.length, aux].map natWord
  let rom := Joint.digest JointProgram.Domain.rom.tag (c.rom.toList.map natWord)
  let ram := Joint.digest JointProgram.Domain.ram.tag (c.ram.toList.map natWord)
  return (Joint.digest mode.boundaryDomain.tag (header ++ rom ++ ram ++ app)).toArray.map Fin.val

private def exportLane (dir : System.FilePath) (native : Option System.FilePath)
    (lane : Nat) (c : Capture) (rows : Rows) (tx : Array Nat) : IO Unit := do
  let app ← application c rows
  for (mode, name) in [(JointProgram.Mode.boundary, "Boundary"), (.committedBoundary, "CommittedBoundary"),
      (.history, "History")] do
    let plan := captureFragment mode c app
    let inputs ← captureInputs plan.1 c app (tx.extract 0 mode.txWords)
    let prior := initial mode c app.inputs.size
    let file := s!"{lane}-{name}"
    let rom : Vector ℕ plan.1.rom := ⟨c.rom,rfl⟩
    let r ← match native with
      | none => do
        let r ← IO.ofExcept (register plan.1 plan.2 rom)
        let z ← IO.ofExcept (r.execute prior inputs)
        writeRegistration (dir / file) r z
        pure r
      | some source => do
        let data ← IO.FS.readBinFile (source / file)
        let trace ← IO.FS.readBinFile ((dir / file).addExtension "trace")
        let some (r,z) := Native.certify plan.1 plan.2 rom prior inputs data trace
          | throw (IO.userError s!"native registration rejected for {file}")
        if Native.checkAssignment r (z.modify 5 (· + 1)) then
          throw (IO.userError s!"accepted altered output column for {file}")
        pure r
    unless CreateHistory.JointCircuit.Lowering.checkLayout plan.1 r do
      throw (IO.userError s!"invalid joint layout for {file}")
    IO.println s!"{lane}-{name} {r.defines.size} rows, {r.spans.size} spans"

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
  let tx := (Array.range 8).map fun i =>
    (digest.extract (4*i) (4*i+4)).foldr (fun x y => x + 256 * y) 0
  let #[coord, utxo, links] ← IO.ofExcept (input.getObjValAs? (Array Capture) "lanes")
    | throw (IO.userError "expected three lanes")
  let #[wasm, il] ← IO.ofExcept (Lean.fromJson? (α := Array Rows) (← read "rows.json"))
    | throw (IO.userError "expected WASM and interleaving constraints")
  exportLane dir native 0 coord wasm tx
  exportLane dir native 1 utxo wasm tx
  exportLane dir native 2 links il tx
