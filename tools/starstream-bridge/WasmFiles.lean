import WasmProjection

open CreateHistory JointCircuit Lowering.Starstream JointBridge.Wasm

open private parseRows fragment from scripts.Create.Starstream
open private Source.mk from scripts.Create.StarstreamSource
open private initial from scripts.Create.JointFixture
open private indices from scripts.Create.SourceEquations
open private Lane Lane.mk checkBoot checkSource project from WasmProjection

private def readJson (α : Type) [Lean.FromJson α] (path : System.FilePath) : IO α := do
  IO.ofExcept (Lean.fromJson? (← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile path))))

private def checkLane (capture probe output : System.FilePath) (i : Nat) (role : String) : IO Unit := do
  let dir := capture / toString i
  let c ← readJson Capture (dir / "capture.json")
  unless c.name == role do throw (IO.userError "wrong WASM role")
  let rows ← readJson Rows (dir / "rows.json")
  let app ← application c rows
  let l := (captureFragment c app).1
  let ⟨n, p, map⟩ ← IO.ofExcept (parseRows l c app rows)
  let source := Source.mk rows map (indices rows c.values.size)
  let prior := #[0, 0, 0, 0]
  let inputs := (← captureInputs l c app) ++ prior ++ initial c app.inputs.size ++
    Array.replicate JointProgram.indexBits 0
  let file := s!"{i}-Ordered"
  let bytes ← IO.FS.readBinFile (probe / "generated" / file)
  let trace ← IO.FS.readBinFile (probe / "lean" / (file ++ ".trace"))
  let rom : Vector Nat l.rom := ⟨c.rom, rfl⟩
  let some (_, assignment) := Native.certify l (fragment p) rom prior inputs bytes trace
    | throw (IO.userError s!"invalid WASM certificate for {role}")
  let lane := Lane.mk l n p c source rom (Native.environment assignment)
  unless checkSource lane do throw (IO.userError s!"invalid WASM source mapping for {role}")
  unless checkBoot lane do throw (IO.userError s!"invalid WASM initial state for {role}")
  IO.FS.writeFile (output / s!"{i}.json") (Lean.toJson (project lane)).compress
  IO.println s!"Certified {role} and projected its {rows.size} source rows"

def main (args : List String) : IO Unit := do
  let [capture, probe, output] := args.map System.FilePath.mk
    | throw (IO.userError "expected capture, registration probe and output directory")
  IO.FS.createDirAll output
  checkLane capture probe output 0 "Coord(1)"
  checkLane capture probe output 1 "Utxo(0)"
