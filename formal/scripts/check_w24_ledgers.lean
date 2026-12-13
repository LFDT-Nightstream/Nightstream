import W24CreateLedgers
import W24CreateRoute
import W24MediumSelection

set_option autoImplicit false

open Lean (Json toJson)
open ProtogaLattice.Akita.Fresh24.Transaction
open Wire.Deployed

private def checkFixture (file : String) (l : Wire.Ledger) (size : ProtogaLattice.Params.WasmSize)
    (checked : Wire.Ledger → ByteArray → Bool) (other : ByteArray → Bool) : IO Unit := do
  let path := "akita296/fixtures/" ++ file
  let f ← IO.ofExcept (Json.parse (← IO.FS.readFile (path ++ ".json")))
  let method := fun m : Method => List.ofFn fun i => (m i).toNat
  let root := fun r : Root => List.ofFn fun i => (r i).val
  let starts := List.ofFn fun i =>
    let r := l.start i
    let g := if i = 2 then ProtogaLattice.Params.interleaving else size.geometry
    Json.mkObj [
      ("key", toJson (root r.key)),
      ("initial", toJson (r.initial.map Fin.val)),
      ("carry", toJson (List.ofFn fun j => (r.initialCarry j).val)),
      ("geometry", toJson [g.r, g.μ, g.wTs, g.bOps, g.bScan, r.segmentSteps, r.maxSegments])]
  for (key, expected) in [
      ("script", toJson (method l.tx.script)),
      ("arguments", toJson (root l.tx.arguments)),
      ("storage", toJson (root l.tx.storage)),
      ("methods", toJson (l.tx.methods.map method)),
      ("starts", toJson starts)] do
    unless (← IO.ofExcept (f.getObjVal? key)) == expected do
      throw (IO.userError s!"{file} differs from the deployed ledger at {key}")
  let raw ← IO.FS.readBinFile (path ++ ".cbor")
  unless checked l raw do throw (IO.userError s!"{file} does not match its deployed ledger")
  if checked l (raw.push 0) then throw (IO.userError s!"{file} accepted a trailing byte")
  if other raw then throw (IO.userError s!"{file} passed the other profile")
  let changedContract := Function.update l.contract 0 (l.contract 0 + 1)
  if checked { l with contract := changedContract } raw then
    throw (IO.userError s!"{file} accepted a different contract")
  for i in List.finRange 2 do
    let h := l.headers i
    let program := Function.update h.program 0 (h.program 0 + 1)
    if checked { l with headers := Function.update l.headers i { h with program } } raw then
      throw (IO.userError s!"{file} accepted a different program for header {i}")

def main : IO Unit := do
  let acceptsSmall := fun l raw => (Wire.checked l raw).isSome
  let acceptsMedium := fun l raw => (Wire.Medium.checked l raw).isSome
  checkFixture "w24_create" small .small acceptsSmall (acceptsMedium medium)
  checkFixture "w24_medium_create" medium .medium acceptsMedium (acceptsSmall small)
