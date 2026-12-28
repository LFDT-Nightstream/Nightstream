import scripts.Create.Counter

open ProtogaLattice.Exec Circuit Memory
open CreateHistory JointCircuit

namespace Counter

private def check (output marker : String) (size rows columns inputs : ℕ) : IO Unit := do
  let samples := (output.splitOn "\n").filter (·.startsWith marker)
  unless samples.length == 64 do throw (IO.userError s!"expected 64 {marker} witnesses")
  let circuit ← registration size
  unless circuit.defines.size == rows && circuit.spans.size + 9 == columns && circuit.inputs == inputs do
    throw (IO.userError s!"{marker} unexpected ordered registration dimensions")
  let mut chain := #[0,0,0,0]
  for line in samples, n in [:64] do
    let values : Array ℕ ← IO.ofExcept (Lean.Json.parse (line.drop marker.length).toString >>= Lean.fromJson?)
    let prior := values.extract 0 4
    let next := values.extract 4 8
    let witness := values.extract 8 values.size
    let z ← IO.ofExcept (circuit.execute prior witness)
    unless prior == chain && z.extract 5 9 == next && z.size == circuit.spans.size + 9 do
      throw (IO.userError s!"{marker} incorrect link at step {n}")
    chain := next
    for j in [0, 4, witness.size - 14, witness.size - 10, witness.size - 1] do
      if let .ok _ := circuit.execute prior (witness.modify j (· + 1)) then
        throw (IO.userError s!"{marker} accepted altered input {j} at step {n}")
    if let .ok _ := circuit.execute (prior.modify 0 (· + 1)) witness then
      throw (IO.userError s!"{marker} accepted altered root at step {n}")
  IO.println s!"{marker}{rows} rows, {columns} columns, {inputs} inputs, {samples.length} steps"

end Counter

def main : IO Unit := do
  Counter.checkImage
  let output ← (← IO.getStdin).readToEnd
  Counter.check output "JOINT_COUNTER " 2 2116 2070 541
  Counter.check output "JOINT_PRUNED " 8 2152 2106 570
