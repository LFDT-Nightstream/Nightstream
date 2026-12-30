import BoundaryControls
import RegisteredBinding
import HonestBinding
import scripts.Create.StarstreamSource

open CreateHistory CreateHistory.JointCircuit
open private indices matchesAt from scripts.Create.SourceEquations

namespace JointBridge

open private checkCreate from BoundaryControls
open private sourceRows from Mapped
open private Batch.packed from Batch
open private Ports.checkSeparate from HonestBinding
open private Ports.gate from BindingModel
open ProtogaLattice.Protocols.Memory.MemoryTrace
open private bindingSuffix validateTemplate from RegisteredBinding
open private Ports.locate Ports.normalize from BindingEquations
open private Ports.checkPorts from PortEncoding
open CreateHistory.JointCircuit.Lowering.Starstream
open private parseRows program from scripts.Create.Starstream
open private Source Source.mk placement from scripts.Create.StarstreamSource

private def data (α : Type) [Lean.FromJson α] (name : String) : IO α := do
  let some root ← IO.getEnv "CAPTURE_OUTPUT" | throw (IO.userError "missing CAPTURE_OUTPUT")
  let json ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile (root ++ "/" ++ name ++ ".json")))
  IO.ofExcept (Lean.fromJson? json)

private def reportRows (slots : List (List Nat)) (total : Nat) : IO Unit := do
  let ports := rankedPorts Batch.packed
  let activations := (ports.map Ports.gate).eraseDups.length
  let headers := 3 * slots.length
  let payloads := (ports.map fun p =>
    p.2.addressColumns.length + 1 + match p.2.portKind with
      | .write (some _) => 2
      | _ => 1).sum
  let inversions := total - (activations + headers + payloads)
  IO.println s!"{ports.length} ports in {slots.length} slots: {activations} activation, {headers} flag, {payloads} payload and {inversions} ordering rows"

private def checkTyped : IO Unit := do
  let input ← data Capture "input"
  let c := { input with values := Array.replicate input.values.size 0,
                        ops := Array.replicate input.ops.size [] }
  let slots ← data (List (List Nat)) "slots"
  let rows ← data Rows "rows"
  let app ← application c rows
  let l : Layout := ⟨c.rom.size, c.ram.size, c.ops.size,
    c.app_in.2 - c.app_in.1, app.inputs.size, app.bits⟩
  let ⟨n,p,map⟩ ← IO.ofExcept (parseRows l c app rows)
  let ρ := fun i => (map[i]?).getD 0
  let order := indices rows c.values.size
  let placed := fun m => placement l n c (Source.mk rows m order)
  unless placed map do throw (IO.userError "wrong column assignment")
  if placed (map.set! c.app_out.1 0) then throw (IO.userError "accepted aliased output")
  let prog := program p
  let prefixLen := sourceRows.length
  unless Ports.checkSeparate Batch.packed slots do throw (IO.userError "overlapping port columns")
  let start ← IO.monoNanosNow
  let expected := bindingSuffix slots
  let cert := Ports.locate prefixLen expected rows order
  let found ← IO.monoNanosNow
  unless cert.size == rows.size do throw (IO.userError "missing binding equation")
  unless validateTemplate p ρ slots cert do
    let expressions := prog.rows.toArray
    for entry in (sourceRows ++ expected.map Ports.normalize).zipIdx do
      unless matchesAt expressions ρ cert entry do
        throw (IO.userError s!"wrong row {entry.2} mapped to expression {cert[entry.2]?}")
    throw (IO.userError "invalid template, slot plan or column map")
  let checked ← IO.monoNanosNow
  IO.println s!"Lean matched {prefixLen} prefix + {expected.length} binding rows in {prog.rows.length} logical equations with {n} power chains"
  IO.println s!"Binding certificate construction {found-start} ns, complete static validation {checked-found} ns"
  reportRows slots expected.length
  checkCreate p input rfl
  let expressions := prog.rows.toArray
  for (row, i) in expected.zipIdx do
    let changed := { row with c := { row.c with const := row.c.const + 1 } }
    if matchesAt expressions ρ cert (Ports.normalize changed, prefixLen + i) then
      throw (IO.userError s!"accepted changed binding row {i}")
  if Ports.checkPorts p (fun i => if i == 0 then ρ 1 else ρ i) slots then
    throw (IO.userError "accepted aliased pad column")
  if validateTemplate p ρ slots (cert.set! 42 0) then
    throw (IO.userError "accepted wrong logical equation")
  if validateTemplate p ρ slots (cert.set! prefixLen cert[prefixLen+1]!) then
    throw (IO.userError "accepted repeated binding index")
  let reversed := rows.extract 0 prefixLen ++ (rows.extract prefixLen rows.size).reverse
  let rebuilt ← application c reversed
  let ⟨_,p',map'⟩ ← IO.ofExcept (parseRows l c rebuilt reversed)
  let perm := indices reversed c.values.size
  let reordered := Ports.locate prefixLen expected reversed perm
  unless validateTemplate p' (fun i => (map'[i]?).getD 0) slots reordered do
    throw (IO.userError "failed to locate reordered binding rows")

#eval checkTyped

end JointBridge
