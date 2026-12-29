import WasmAgreement

open TraceRefinement IoRows StarstreamCircuit

namespace JointBridge.Wasm

open private HostRow HostRow.absorb HostRow.enter HostRow.exit HostRow.active HostRow.block HostRow.previous
  Projection Projection.mk Projection.initial Projection.terminal Projection.link Projection.steps from WasmProjection
open private after checkRow checkRows frame canonicalFrame events terminal blocks carried Cursor.chain
  checkEvents checkEnds from WasmEvents
open private Role Role.coordinator Role.utxo root owner name endpoints checkGuest from WasmAgreement

private def readGuest (index : Nat) (role : Role) : IO Projection := do
  let some dir ← IO.getEnv "GUEST_DIR" | throw (IO.userError "missing GUEST_DIR")
  let ends ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile (dir ++ s!"/{index}-ends.json")))
  let (start, finish) ← IO.ofExcept (Lean.fromJson? (α := List Nat × List Nat) ends)
  unless (start, finish) == endpoints role && checkEnds start finish (root role) do
    throw (IO.userError s!"bad opening for {name role}")
  let data ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile (dir ++ s!"/{index}.json")))
  let guest ← IO.ofExcept (Lean.fromJson? (α := Projection) data)
  unless Projection.initial guest == start && Projection.terminal guest == finish do
    throw (IO.userError "opening and registered assignment disagree")
  return guest

private def changed (xs : List Nat) (i : Nat) : List Nat :=
  xs.set i (xs.getD i 0 + 1)

private def rejectWord (row : HostRow) (field : String) : IO Unit := do
  let data := Lean.toJson row
  let words ← IO.ofExcept (data.getObjValAs? (List Nat) field)
  let edited := data.setObjVal! field (Lean.toJson (changed words 0))
  let altered ← IO.ofExcept (Lean.fromJson? edited)
  if checkRow altered then throw (IO.userError s!"accepted changed {field}")

private def checkPayload (row : HostRow) : IO Unit := do
  let block := changed (HostRow.block row) 0
  let edited := (Lean.toJson row).setObjVal! "block" (Lean.toJson block)
  let withInput := edited.setObjVal! "sharedInput" (Lean.toJson (HostRow.previous row ++ block))
  let altered ← IO.ofExcept (Lean.fromJson? withInput)
  if checkRow altered then throw (IO.userError "accepted changed block with matching shared input")

private def checkOpaque (rows : List HostRow) : IO Unit := do
  let some enter := rows.find? (fun r => HostRow.enter r == 1)
    | throw (IO.userError "missing opaque entry")
  let some inner := rows.find? (fun r => HostRow.active r == 1 && HostRow.absorb r == 1)
    | throw (IO.userError "missing opaque absorption")
  let some exit := rows.find? (fun r => HostRow.exit r == 1)
    | throw (IO.userError "missing opaque exit")
  unless (blocks inner).isEmpty do throw (IO.userError "inner block leaked")
  rejectWord enter "nextSaved"
  checkPayload inner
  rejectWord exit "saved"
  for (r, field) in [(enter, "enter"), (exit, "exit"), (inner, "active")] do
    let altered ← IO.ofExcept (Lean.fromJson? ((Lean.toJson r).setObjVal! field (Lean.toJson 0)))
    if checkRow altered then throw (IO.userError s!"accepted changed {field}")

private def checkLane (role : Role) (other : Role) (v : Projection)
    (rows : List circuit.Assignment) : IO Unit := do
  unless checkGuest role v do throw (IO.userError s!"invalid {name role} guest")
  let expected := coroutineEvents rows (owner role)
  let actual := events v
  unless frame (guestEventBlocks expected) == frame (guestEventBlocks actual) do
    throw (IO.userError s!"wrong {name role} guest events")
  let start := Projection.initial v
  let finish := Projection.terminal v
  let steps := Projection.steps v
  let link := Projection.link v
  if checkGuest other v || checkGuest role (Projection.mk (changed link 0) start finish steps) then
    throw (IO.userError "accepted exchanged lanes or changed link")
  for i in [0, 1, 2, 3, 14, 26, 29, 30] do
    if terminal (changed finish i) then throw (IO.userError s!"accepted terminal word {i}")
  let altered := changed finish 22
  let forged := Projection.mk link start altered steps
  if checkEvents v (root other) || checkGuest role forged ||
      checkEvents forged (Cursor.chain (carried altered)) then
    throw (IO.userError "accepted exchanged roots or a forged terminal chain")
  if checkGuest role (Projection.mk link (changed start 22) finish steps) ||
      checkGuest role (Projection.mk link start finish steps.tail) then
    throw (IO.userError "accepted changed initial chain or missing step")
  let some active := steps.find? (fun r => HostRow.absorb r == 1)
    | throw (IO.userError "missing outer absorption")
  checkPayload active
  for field in ["block", "previous", "nextChain", "sharedInput", "sharedOutput"] do
    rejectWord active field
  if checkRows (after active) (after active) [active] then
    throw (IO.userError "accepted repeated absorption")
  IO.println s!"Matched {name role} with {actual.length} events in {(guestEventBlocks actual).length} blocks"

private def checkGuests (rows : List circuit.Assignment) : IO Unit := do
  let coord ← readGuest 0 Role.coordinator
  let utxo ← readGuest 1 Role.utxo
  checkLane Role.coordinator Role.utxo coord rows
  checkLane Role.utxo Role.coordinator utxo rows
  checkOpaque (Projection.steps utxo)
  if canonicalFrame [fun _ => 0] then throw (IO.userError "accepted unknown event tag")
  IO.println "Rejected changed WASM links, endpoints, event rows and opaque transitions"

end JointBridge.Wasm
