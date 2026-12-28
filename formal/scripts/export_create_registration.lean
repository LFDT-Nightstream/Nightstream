import scripts.Create.PublicRegistration
import scripts.Create.FPrime
import scripts.Create.JointOrdered
import VCVio.Algorithms.Sha2

open CreateHistory CreateHistory.JointCircuit
open Lean (Json)

open CreateHistory.PublicRegistration

private def readJson (path : System.FilePath) : IO Json := do
  IO.ofExcept (Json.parse (← IO.FS.readFile path))

def main (args : List String) : IO Unit := do
  let [src, dst] := args | throw (IO.userError "expected native capture and output directories")
  let dir : System.FilePath := src
  let output : System.FilePath := dst
  let source ← readJson (dir / "input.json")
  let lanes ← IO.ofExcept (source.getObjValAs? (Array Capture) "lanes")
  let #[wasm, interleaving] ← IO.ofExcept (Lean.fromJson? (α := Array Rows) (← readJson (dir / "rows.json")))
    | throw (IO.userError "expected WASM and interleaving constraints")
  unless lanes.map (·.name) == #["Coord(1)", "Utxo(0)", "interleaving"] do
    throw (IO.userError "expected three create lanes")
  let digest := (VCVio.Algorithms.Sha2.sha256 (← IO.FS.readBinFile (dir / "authorized-amount.wasm"))).data
  let advertised ← IO.ofExcept (source.getObjValAs? (Array Nat) "digest")
  unless digest.map UInt8.toNat == advertised do throw (IO.userError "wrong create contract digest")
  IO.FS.createDirAll output
  let circuit := circuitData ()
  for lane in lanes, rows in #[wasm, wasm, interleaving], i in [:3] do
    let app ← application lane rows
    let plan := captureFragment lane app
    let r ← IO.ofExcept (registerOrdered plan.1 plan.2 ⟨lane.rom, rfl⟩)
    let assembly ← assembleMatrices circuit r.cells r.spans r.defines.size
    IO.FS.writeBinFile (output / s!"lane-{i}.bin") (encode assembly)
