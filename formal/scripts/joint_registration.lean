import scripts.Create.JointFixture
import scripts.Create.StarstreamSource
import scripts.Create.JointCells
import VCVio.Algorithms.Sha2

open CreateHistory CreateHistory.JointCircuit ProtogaLattice.Exec.Memory
open Lean (Json)
open private writeRegistration initial from scripts.Create.JointFixture
open private CreateHistory.JointCircuit.Lowering.Physical.accept from scripts.Create.JointCells
open private CreateHistory.JointCircuit.Lowering.Starstream.compileSource from scripts.Create.StarstreamSource
open private CreateHistory.JointCircuit.Lowering.Starstream.fits from scripts.Create.StarstreamSource

private def exportLane (dir : System.FilePath) (native : Option System.FilePath)
    (lane : Nat) (c : Capture) (rows : Rows) : IO Unit := do
  let app ← application c rows
  let plan := captureFragment c app
  let base ← captureInputs plan.1 c app
  let prior := #[0,0,0,0]
  let inputs := base ++ prior ++ initial c app.inputs.size ++ Array.replicate JointProgram.indexBits 0
  let file := s!"{lane}-Ordered"
  let r ← match native with
    | none => do
      let r ← IO.ofExcept (registerOrdered plan.1 plan.2 ⟨c.rom,rfl⟩)
      let z ← IO.ofExcept (r.execute prior inputs)
      writeRegistration (dir / file) r z
      pure r
    | some source => do
      let data ← IO.FS.readBinFile (source / file)
      let trace ← IO.FS.readBinFile ((dir / file).addExtension "trace")
      let typed ← IO.ofExcept (CreateHistory.JointCircuit.Lowering.Starstream.compileSource plan.1 c app rows)
      let some (actual,assignment) := Native.certify plan.1 typed ⟨c.rom,rfl⟩ prior inputs data trace
        | throw (IO.userError s!"invalid native registration or assignment for {file}")
      unless CreateHistory.JointCircuit.Lowering.Physical.accept actual do
        throw (IO.userError s!"invalid physical cells or spans for {file}")
      if Native.checkAssignment actual (assignment.modify 5 (· + 1)) then
        throw (IO.userError s!"accepted altered output column for {file}")
      pure actual
  unless CreateHistory.JointCircuit.Lowering.Starstream.fits plan.1 r do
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
  let actual := (VCVio.Algorithms.Sha2.sha256 (← IO.FS.readBinFile (dir / "authorized-amount.wasm"))).data
  unless actual.map UInt8.toNat == digest do throw (IO.userError "invalid create contract digest")
  let #[coord, utxo, links] ← IO.ofExcept (input.getObjValAs? (Array Capture) "lanes")
    | throw (IO.userError "expected three lanes")
  let #[wasm, il] ← IO.ofExcept (Lean.fromJson? (α := Array Rows) (← read "rows.json"))
    | throw (IO.userError "expected WASM and interleaving constraints")
  exportLane dir native 0 coord wasm
  exportLane dir native 1 utxo wasm
  exportLane dir native 2 links il
