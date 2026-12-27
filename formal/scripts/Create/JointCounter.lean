import scripts.Create.Counter

open ProtogaLattice.Exec Circuit Memory
open CreateHistory JointCircuit

namespace Counter

private def check (output marker : String) (size rows columns inputs : ℕ) : IO Unit := do
  let samples := (output.splitOn "\n").filter (·.startsWith marker)
  unless samples.length == 64 do throw (IO.userError s!"expected 64 {marker} witnesses")
  let full ← registration .boundary size
  unless full.defines.size == rows && full.spans.size + 9 == columns && full.inputs == inputs do
    throw (IO.userError s!"{marker} got {full.defines.size} rows, {full.spans.size + 9} columns, {full.inputs} inputs")
  let committed ← registration .committedBoundary size
  let history ← registration .history size
  let plain ← roots "joint_memory"
  let hidden ← roots "joint_committed"
  let mut chain := #[0,0,0,0]
  for line in samples, n in [:64] do
    let values : Array ℕ ← IO.ofExcept (Lean.Json.parse (line.drop marker.length).toString >>= Lean.fromJson?)
    let prior := values.extract 0 4
    let next := values.extract 4 8
    let witness := values.extract 8 values.size
    let z ← IO.ofExcept (full.execute prior witness)
    unless z.extract 5 9 == next && z.size == columns do
      throw (IO.userError s!"{marker} incorrect boundary at step {n}")
    if size == 2 then
      unless prior == plain[n]! && next == plain[n+1]! do
        throw (IO.userError s!"incorrect fixture boundary at step {n}")
      let c ← IO.ofExcept (committed.execute hidden[n]! witness)
      unless c.extract 5 9 == hidden[n+1]! do
        throw (IO.userError s!"incorrect committed boundary at step {n}")
    let tx := #[n,0,1,2,3,4,5,6]
    let h ← IO.ofExcept (history.execute chain (witness ++ tx))
    let preimage := (chain ++ tx ++ prior ++ next).toList.map natWord
    chain := (Joint.digest JointProgram.Domain.history.tag preimage).toArray.map Fin.val
    unless h.extract 5 9 == chain do throw (IO.userError s!"incorrect history at step {n}")
    for j in [0, 4, witness.size - 1] do
      if let .ok _ := full.execute prior (witness.modify j (· + 1)) then
        throw (IO.userError s!"{marker} accepted altered input {j} at step {n}")
    if let .ok _ := full.execute (prior.modify 0 (· + 1)) witness then
      throw (IO.userError s!"{marker} accepted altered root at step {n}")
  IO.println s!"{marker}{rows} rows, {columns} columns, {inputs} inputs, {samples.length} steps"

end Counter

def main : IO Unit := do
  Counter.checkImage .boundary 460 453 7914 295
  Counter.checkImage .committedBoundary 1060 1053 21558 595
  Counter.checkImage .history 756 761 14860 291
  let output ← (← IO.getStdin).readToEnd
  Counter.check output "JOINT_COUNTER " 2 1201 1151 527
  Counter.check output "JOINT_PRUNED " 8 1237 1187 556
