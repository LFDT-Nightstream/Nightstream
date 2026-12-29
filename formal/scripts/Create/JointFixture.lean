import scripts.Create.JointAssignment

open CreateHistory CreateHistory.JointCircuit ProtogaLattice.Exec.Memory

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

private def boundaryWords (c : Capture) (aux : Nat)
    (image values : Array Nat) : Array Nat := Id.run do
  let app := values.toList.map natWord
  let header := [c.rom.size, image.size, c.ops.size, app.length, aux].map natWord
  let rom := Joint.digest JointProgram.Domain.rom.tag (c.rom.toList.map natWord)
  let ram := Joint.digest JointProgram.Domain.ram.tag (image.toList.map natWord)
  return (Joint.digest JointProgram.Domain.committed.tag (header ++ rom ++ ram ++ app)).toArray.map Fin.val

private def initial (c : Capture) (aux : Nat) : Array Nat :=
  boundaryWords c aux c.ram (c.values.extract c.app_in.1 c.app_in.2)
