import Mapped
import scripts.Create.StarstreamSource

open CreateHistory CreateHistory.JointCircuit
open private indices matchesAt from scripts.Create.SourceEquations

namespace JointBridge

open private sourceRows checkCorrespondence from Mapped
open CreateHistory.JointCircuit.Lowering.Starstream
open private parseRows program from scripts.Create.Starstream
open private Source Source.mk placement from scripts.Create.StarstreamSource

private def data (α : Type) [Lean.FromJson α] (name : String) : IO α := do
  let some root ← IO.getEnv "CAPTURE_OUTPUT" | throw (IO.userError "missing CAPTURE_OUTPUT")
  let json ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile (root ++ "/" ++ name ++ ".json")))
  IO.ofExcept (Lean.fromJson? json)

private def checkTyped : IO Unit := do
  let c ← data Capture "input"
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
  unless checkCorrespondence prog ρ order do
    let expressions := prog.rows.toArray
    for entry in sourceRows.zipIdx do
      unless matchesAt expressions ρ order entry do
        throw (IO.userError s!"wrong row {entry.2} mapped to expression {order[entry.2]?}")
    throw (IO.userError "incorrect endpoint mapping")
  unless !checkCorrespondence prog ρ (order.set! 42 0) do
    throw (IO.userError "accepted wrong logical equation")
  IO.println s!"Lean matched {sourceRows.length} native rows in {prog.rows.length} logical equations with {n} power chains"

#eval checkTyped

end JointBridge
