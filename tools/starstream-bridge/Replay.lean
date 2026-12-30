import Lean.Data.Json
import Preload
import Batch
import WasmControls

open Lean ProtogaLattice ProtogaLattice.Protocols.Memory
open ProtogaLattice.Protocols.Memory.MemoryTrace StarstreamCircuit TraceRefinement


namespace JointBridge

open private Wasm.checkGuests from WasmControls
open private Batch.packed from Batch

open private createPlan smallBinding from Preload
open private createStatement createOutput createMethods from Fixture

private def readData (α : Type) [FromJson α] (file : String) : IO α := do
  let some root ← IO.getEnv "CAPTURE_OUTPUT" | throw (IO.userError "missing CAPTURE_OUTPUT")
  let json ← IO.ofExcept (Json.parse (← IO.FS.readFile (root ++ "/" ++ file ++ ".json")))
  IO.ofExcept (fromJson? json)

private def assignment (values : Array Nat) : circuit.Assignment :=
  fun c => Fin.ofNat _ values[c.val]!

private def mapped (e : Event) (access : PortAccess) : Bool := Id.run do
  let some r := smallBinding.region e.memory | return false
  if e.address.length != r.widths.length ||
      !(e.address.zip r.widths).all (fun (x, bits) => decide (0 ≤ x ∧ x < 2^bits)) then
    return false
  if access.isRam != isRam circuit.catalog e.memory || access.addr != r.addr e.address then
    return false
  return match e with
  | .read _ _ v => !access.isWrite && (access.vr : Int) == v
  | .write _ _ v old => access.isWrite && (access.vw : Int) == v && old.all (fun x => (access.vr : Int) == x)

private def toWitness (env : Nat → PGLApplication.F) : Witness Params.v1Modulus where
  entries c := ⟨(env c).val, by omega, by exact_mod_cast (env c).isLt⟩

private def wordAt (data : Array (Array Nat)) (col : Nat) : PGLApplication.F :=
  let index := col - 100426
  Fin.ofNat _ (data[index / 6318]!)[index % 6318]!

private def checkPorts (data : Array (Array Nat)) : IO Unit := do
  let slots ← readData (List (List Nat)) "slots"
  let [ops] ← readData (List (List (List Nat))) "operations"
    | throw (IO.userError "expected a single batch")
  let ports := (rankedPorts Batch.packed).toArray
  unless slots.length == 896 && ops.length == slots.length &&
      slots.flatten.mergeSort == List.range ports.size do
    throw (IO.userError "bad slot plan")
  let witness := toWitness (wordAt data)
  let mut seenEvents : List (Nat × Event) := []
  let mut machine := initialMachine createPlan
  for (slot, op) in slots.zip ops do
    let [pad, wr, ram, addr, vr, vw, rt, delta] := op | throw (IO.userError "bad port length")
    let hits := slot.filterMap fun rank => do
      let (m, port) ← ports[rank]?
      return (rank, ← portEvent m witness port)
    match pad, hits with
    | 1, [] =>
      unless op == [1, 0, 0, 0, 0, 0, 0, 0] do
        throw (IO.userError "noncanonical padding port")
    | 0, [(rank, e)] =>
      let a : PortAccess := ⟨wr == 1, ram == 1, addr, vr, vw⟩
      unless wr ≤ 1 && ram ≤ 1 && mapped e a do
        throw (IO.userError s!"event and port disagree at rank {rank}")
      for (earlier, prev) in seenEvents do
        if prev.memory == e.memory && (prev.isWrite || e.isWrite) && earlier > rank then
          throw (IO.userError "dependent ports out of order")
      seenEvents := (rank, e) :: seenEvents
      let p := createPlan.toGeometry
      unless (machine.memory (a.globalIndex p)).stamp == rt && rt + delta == machine.ts do
        throw (IO.userError "wrong memory timestamp")
      let some next := access p machine a | throw (IO.userError "physical memory replay failed")
      machine := next
    | _, _ => throw (IO.userError "bad slot activation")
  unless machine.ts == 154 do throw (IO.userError "unexpected active port count")
  IO.println s!"Lean matched {machine.ts} active accesses across {slots.length} slots"

private def checkCapture : IO Unit := do
  let data ← readData (Array (Array Nat)) "assignments"
  unless data.size == 16 && data.all (fun w =>
      w.size == circuit.columnCount && w.all (· < Params.v1Modulus)) do
    throw (IO.userError "noncanonical assignment or wrong dimensions")
  let rows := data.toList.map assignment
  let mut state := initialCarried createMethods.length
  for (w, i) in rows.zipIdx do
    let values := data[i]!
    let env := fun c => Fin.ofNat Params.v1Modulus (values[c]?.getD 0)
    unless env circuit.oneColumn == 1 && circuit.stateIn w == state do
      throw (IO.userError s!"wrong boundary at step {i}")
    for (tag, j) in circuit.constraints.zipIdx do
      let r := tag.row
      unless r.a.eval env * r.b.eval env + r.s.eval env ^ 7 == r.c.eval env do
        throw (IO.userError s!"unsatisfied step {i}, row {j} ({tag.label})")
    state := circuit.stateOut w
  unless state == createOutput do throw (IO.userError "wrong final state")
  IO.println s!"Lean checked {rows.length} × {circuit.constraints.length} exported constraints"
  checkPorts data
  let events ← (eventRows rows).mapM fun w => do
    let [op] := ExecutionRows.eventOpcodes.filter (fun op => circuit.env w op.selector == 1)
      | throw (IO.userError "expected one event opcode")
    pure (rowEvent w op)
  unless events.length == 14 && Starstream.verify_trace (toSpecStatement createStatement) events do
    throw (IO.userError "Starstream rejected the decoded trace")
  IO.println s!"Starstream.verify_trace accepted {events.length} events"
  Wasm.checkGuests rows

#eval checkCapture

end JointBridge
