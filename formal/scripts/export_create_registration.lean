import scripts.Create.PublicRegistration
import scripts.Create.FPrime
import scripts.Create.Joint
import VCVio.Algorithms.Sha2

open CreateHistory CreateHistory.JointCircuit
open Lean (Json toJson)

open CreateHistory.PublicRegistration

private def readJson (path : System.FilePath) : IO Json := do
  IO.ofExcept (Json.parse (← IO.FS.readFile path))

def main (args : List String) : IO Unit := do
  let [src, fields, dst] := args | throw (IO.userError "expected capture directory, registration.json and output directory")
  let dir : System.FilePath := src
  let root : System.FilePath := dst
  let output := root / "folded"
  let ends ← IO.ofExcept ((← readJson fields).getObjValAs? (Array (Array (Array Nat))) "endpoints")
  unless ends.size == 3 do throw (IO.userError "expected three direct endpoint pairs")
  IO.FS.createDirAll (root / "direct")
  let source ← readJson (dir / "input.json")
  let lanes ← IO.ofExcept (source.getObjValAs? (Array Capture) "lanes")
  let #[wasm, interleaving] ← IO.ofExcept (Lean.fromJson? (α := Array Rows) (← readJson (dir / "rows.json")))
    | throw (IO.userError "expected WASM and interleaving constraints")
  unless lanes.map (·.name) == #["Coord(1)", "Utxo(0)", "interleaving"] do
    throw (IO.userError "expected three create lanes")
  let digest := (VCVio.Algorithms.Sha2.sha256 (← IO.FS.readBinFile (dir / "create.cbor"))).data
  let advertised ← IO.ofExcept (source.getObjValAs? (Array Nat) "digest")
  unless digest.map UInt8.toNat == advertised do throw (IO.userError "create digest mismatch")
  let tx := (Array.range 8).map fun i =>
    (digest.extract (4*i) (4*i+4)).foldr (fun b n => b.toNat + 256*n) 0
  IO.FS.createDirAll output
  let circuit := circuitData ()
  let mut endpoints := #[]
  for lane in lanes, rows in #[wasm, wasm, interleaving], i in [:3] do
    let #[prior, next] := ends[i]! | throw (IO.userError "expected direct endpoints")
    let direct ← jointBlockFor .boundary lane rows #[] prior next
    IO.FS.writeBinFile (root / "direct" / s!"lane-{i}.bin") (encode (← assembleBlock circuit direct))
    let app ← application lane rows
    let plan := captureFragment .history lane app
    let r ← IO.ofExcept (register plan.1 plan.2 ⟨lane.rom, rfl⟩)
    let inputs ← captureInputs plan.1 lane app tx
    let mut z := #[1,0,0,0,0,0,0,0,0]
    for _ in [:3] do
      z ← IO.ofExcept (r.execute (z.extract 5 9) inputs)
    let last := z.extract 5 9
    let block : Block := ⟨r.cells, r.spans, r.defines.size, z.extract 9 z.size⟩
    let a ← assembleBlock circuit block
    IO.FS.writeBinFile (output / s!"lane-{i}.bin") (encode a)
    endpoints := endpoints.push last
  IO.FS.writeFile (output / "endpoints.json") ((toJson endpoints).compress ++ "\n")
