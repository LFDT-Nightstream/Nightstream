import WasmTemplate
import WasmOpening
import scripts.Create.RegisteredReplay

open CreateHistory JointCircuit Lowering.Starstream JointBridge.Wasm
open ProtogaLattice.Exec.Memory

open private parseRows fragment from scripts.Create.Starstream
open private Source.mk from scripts.Create.StarstreamSource
open private initial from scripts.Create.JointFixture
open private indices from scripts.Create.SourceEquations
open private Lane Lane.mk Lane.z checkBoot checkSource project from WasmProjection

open private checkTemplate checkPins from WasmTemplate
open private checkOpening toRoot from WasmOpening
open private CreateHistory.RegisteredReplay.terminalRam from scripts.Create.RegisteredReplay

private def readJson (α : Type) [Lean.FromJson α] (path : System.FilePath) : IO α := do
  IO.ofExcept (Lean.fromJson? (← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile path))))

private def templateControls (rows : Rows) : IO Unit := do
  for i in [268, 269, 270, 271, 283, 284, 300, 301, 305, 1017, 1037, 1038, 1039,
      3428, 3533, 3549, 3561, 4608, 4619, 2043810, 2044009, 2045056, 2045090,
      2045098, 2045107, 2069130, 2069165] do
    let [a, b, (k, terms)] := rows[i]! | throw (IO.userError "expected host product")
    if checkTemplate (rows.set! i [a, b, ((k+1) % fieldModulus, terms)]) then
      throw (IO.userError s!"accepted altered host equation {i}")
  IO.println "Rejected altered WASM flag, choice, compression, link and pin equations"

private def checkLane (capture probe output : System.FilePath) (i : Nat) (role : String) : IO Unit := do
  let dir := capture / toString i
  let c ← readJson Capture (dir / "capture.json")
  unless c.name == role do throw (IO.userError "wrong WASM role")
  let rows ← readJson Rows (dir / "rows.json")
  unless checkTemplate rows do throw (IO.userError s!"wrong host circuit for {role}")
  if i == 0 then templateControls rows
  let app ← application c rows
  let l := (captureFragment c app).1
  let ⟨n, p, map⟩ ← IO.ofExcept (parseRows l c app rows)
  let order := indices rows c.values.size
  let source := Source.mk rows map order
  unless checkPins l source do throw (IO.userError "wrong carry mapping")
  let aliasedOutput := Source.mk rows (map.set! c.app_out.1 map[c.app_in.1]!) order
  if checkPins l aliasedOutput then throw (IO.userError "accepted aliased state column")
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
  let code : Joint.Rom l.geometry := fun j => Fin.ofNat _ c.rom[j.val]!
  let finalRam ← CreateHistory.RegisteredReplay.terminalRam c l
  let ram := toRoot (Joint.digest JointProgram.Domain.ram.tag (finalRam.toList.map natWord))
  let ends := ((c.values.extract c.app_in.1 c.app_in.2).toList,
    (c.values.extract c.app_out.1 c.app_out.2).toList)
  let link := Joint.Endpoints.segment 4 5 (Lane.z lane)
  unless checkOpening lane ends code ram link do throw (IO.userError s!"wrong endpoint for {role}")
  let altered : Joint.Endpoints.Root := fun j => if j.val == 0 then ram j + 1 else ram j
  if checkOpening lane ends code altered link then throw (IO.userError "accepted altered RAM commitment")
  IO.FS.writeFile (output / s!"{i}-ends.json")
    (Lean.toJson ends).compress
  IO.FS.writeFile (output / s!"{i}.json") (Lean.toJson (project lane)).compress
  IO.println s!"Certified {role} and projected its {rows.size} source rows"

def main (args : List String) : IO Unit := do
  let [capture, probe, output] := args.map System.FilePath.mk
    | throw (IO.userError "expected capture, registration probe and output directory")
  IO.FS.createDirAll output
  checkLane capture probe output 0 "Coord(1)"
  checkLane capture probe output 1 "Utxo(0)"
