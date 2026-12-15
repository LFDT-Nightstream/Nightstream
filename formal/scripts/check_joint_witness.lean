import ProtogaLattice.Implementation.Nebula.Circuit.JointBlock
import Lean.Data.Json

/-!
# DR-038 native witness cross-check

Read the public counter fixture from the Rust test. Translate active flags to padding
flags and expose the running counts. Check both the reference ROM and a wider ROM that prunes switches.
-/

open ProtogaLattice.Exec.Memory ProtogaLattice.Exec.Memory.Joint
open ProtogaLattice.Protocols.Memory

def geometry : Geometry := ⟨1, 1, 3, 5, 4, 1, 1⟩

def counters (geometry : Geometry) (slots : geometry.bOps = 5) : Program :=
  let port (i : Fin 5) := Layout.op geometry ⟨2,0⟩ (i.cast slots.symm)
  let lookup := port 0
  let inc := port 1
  let current := port 3
  let other := port 4
  let addr (s : SlotForm geometry) := Expr.bits s.address
  let read (s : SlotForm geometry) := Expr.bits s.read
  ⟨⟨2,0⟩, 0, [lookup.pad, inc.pad, (port 2).pad - 1, current.pad, other.pad,
    lookup.ram, addr lookup - Expr.var 0, inc.store - 1, addr inc - read lookup,
    Expr.bits inc.write - (read inc + 1), current.ram - 1, current.store, other.ram - 1,
    other.store, addr current - read lookup, addr other + read lookup - 1,
    Expr.var 2 - (1 - Expr.var 0), Expr.var 3 - (Expr.var 1 + read current + read other)]⟩

def counterWords (geometry : Geometry) (n : ℕ) (xs : Array F) : Array F := Id.run do
  let start := geometry.ramSize * 32
  let stride := Words.opWords geometry
  let finish := start + geometry.bOps * stride
  let bits := finish + geometry.ramSize * 32 + geometry.ramSize * geometry.wTs
  let mut words := xs.extract bits (bits + 2) ++ #[natWord ((n+1)%2), natWord (30*(n+1)+(n+1)*(n+2)/2)]
  let mut count : F := 0
  let mut counts := #[]
  for j in [:geometry.bOps] do
    let col := start + j * stride
    counts := counts.push count
    let active := xs[col]!
    words := (words.push (1 - active)) ++ xs.extract (col+1) (col+stride)
    count := count + active
  return words ++ counts ++ xs.extract 0 start ++ xs.extract finish bits ++
    xs.extract (bits+2) xs.size

open ProtogaLattice.Exec in
def accepts (ops : List (Circuit.Op fieldModulus)) (inputs : Array F) : Bool := Id.run do
  let mut columns := inputs
  for op in ops do
    let env := fun i => columns[i]?.getD 0
    match op with
    | .witness start count recipe =>
      if start != columns.size then return false
      let values := match recipe with
        | .perm params forms =>
          let sboxes := (Poseidon2.traceRun params (forms.map (·.eval env))).2.toArray
          Array.ofFn fun i : Fin count => sboxes[i.val]?.getD 0 ^ 7
        | .exprs _ => Array.ofFn fun i : Fin count => recipe.values env i.val
      columns := columns ++ values
    | .row row =>
      unless row.a.eval env * row.b.eval env + row.s.eval env ^ 7 == row.c.eval env do
        return false
  return true

def verify (geometry : Geometry) (n : ℕ) (values : Array ℕ) (roots : Array (Array ℕ))
    (ops : List (ProtogaLattice.Exec.Circuit.Op fieldModulus)) : IO Unit := do
  unless values.all (· < fieldModulus) && values.extract 0 4 == roots[n]! &&
      values.extract 4 8 == roots[n+1]! do
    throw (IO.userError s!"invalid counter boundary at step {n+1}")
  let words := counterWords geometry n ((values.extract 8 values.size).map natWord)
  unless words.size == Layout.compactCount geometry (⟨2, 0⟩ : AppShape) do
    throw (IO.userError s!"wrong private column count at step {n+1}")
  let columns := #[natWord 1] ++ (values.extract 0 8).map natWord ++ words
  unless accepts ops columns do
    throw (IO.userError s!"native witness violates a compiled Lean row at step {n+1}")
  for i in [1, 5, columns.size-1] do
    if accepts ops (columns.modify i (· + 1)) then
      throw (IO.userError s!"altered column {i} accepted at step {n+1}")

def wide : Geometry := ⟨3, 1, 3, 5, 4, 1, 1⟩

#guard prunedCount wide.bOps wide.romSize (wide.cells + wide.bOps) < switchCount 15

def wideBoundary (n : ℕ) : Array ℕ :=
  let app : Fin 2 → F := fun j =>
    natWord (if j.val = 0 then n % 2 else 30 * n + n * (n + 1) / 2)
  let cells := [1, 0, 0, 0, 0, 0, 0, 0, 10 + n / 2, 20 + (n + 1) / 2]
  (List.ofFn (boundary wide 0 (app, fun j => cells.getD j.val 0))).toArray.map Fin.val

def check (output marker : String) (geometry : Geometry) (slots : geometry.bOps = 5)
    (roots : Array (Array ℕ)) : IO Unit := do
  let samples := (output.splitOn "\n").filter (·.startsWith marker)
  unless samples.length == 64 do throw (IO.userError s!"expected 64 witnesses, got {samples.length}")
  let b := Layout.bundle geometry (counters geometry slots) (fun i => if i.val == 0 then 1 else 0)
  let ops := b.program.main.ops (9 + b.count)
  for line in samples, n in [:64] do
    let values ← IO.ofExcept (Lean.Json.parse (line.drop marker.length).toString >>= Lean.fromJson?)
    verify geometry n values roots ops
  IO.println s!"{marker}checked 64 native witnesses against {b.block.rows.length} compiled rows each and rejected 192 altered inputs."

def main : IO Unit := do
  let output ← (← IO.getStdin).readToEnd
  let data ← IO.FS.readFile "../vectors/joint_memory.json"
  let roots : Array (Array ℕ) ← IO.ofExcept (Lean.Json.parse data >>= Lean.fromJson?)
  unless roots.size == 65 do throw (IO.userError "expected 65 boundary digests")
  check output "JOINT_COUNTER " geometry rfl roots
  check output "JOINT_PRUNED " wide rfl ((List.range 65).toArray.map wideBoundary)
