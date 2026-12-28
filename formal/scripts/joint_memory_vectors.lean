import ProtogaLattice.Implementation.Nebula.Circuit.JointOrdered
import ProtogaLattice.Spec.Nebula.Memory.Reference

open ProtogaLattice.Protocols.Memory ProtogaLattice.Exec.Memory

def geometry : Geometry := ⟨1, 1, 3, 5, 4, 1, 1⟩

def main : IO Unit := do
  let rom : Joint.Rom geometry := fun i => if i.val == 0 then 1 else 0
  let initial := (List.ofFn rom).map Fin.val ++ [10, 20]
  let mut m : Machine := ⟨fun i => ⟨initial.getD i 0, 0⟩, 0⟩
  let mut total := 0
  let mut boundaries : Array Joint.Endpoints.Root := #[]
  let program : Joint.Program := ⟨⟨2, 0⟩, 0, []⟩
  for i in [:65] do
    let selector := i % 2
    let app : Fin 2 → F := fun j => if j.val = 0 then natWord selector else natWord total
    let root := Joint.Committed.commit program rom (app, Unified.image geometry m)
    boundaries := boundaries.push root
    if i == 64 then break
    let index := (m.memory selector).value
    let old := (m.memory (2 + index)).value
    let other := (m.memory (3 - index)).value
    let ports : List (Option PortAccess) := [
      some ⟨false, false, selector, index, index⟩,
      some ⟨true, true, index, old, old + 1⟩,
      none,
      some ⟨false, true, index, old + 1, old + 1⟩,
      some ⟨false, true, 1 - index, other, other⟩]
    let some next := accessAll geometry m (ports.filterMap id)
      | throw (IO.userError s!"invalid step {i}")
    total := total + old + 1 + other
    m := next
  let committed := boundaries.map fun root => toString ((List.ofFn root).map Fin.val)
  IO.FS.writeFile "../vectors/joint_committed.json" ("[\n  " ++ String.intercalate ",\n  " committed.toList ++ "\n]\n")
  let mut ordered := #[]
  for lengths in [[4, 1], [2, 2], [3, 2], [64]] do
    let mut prior : Joint.Endpoints.Root := fun _ => 0
    let mut links := #[]
    for n in lengths do
      prior := Joint.Ordered.link prior boundaries[0]! n boundaries[n]!
      links := links.push (toString ((List.ofFn prior).map Fin.val))
    ordered := ordered.push ("[" ++ toString lengths ++ ", [" ++ String.intercalate ", " links.toList ++ "]]")
  IO.FS.writeFile "../vectors/joint_ordered.json" ("[\n  " ++ String.intercalate ",\n  " ordered.toList ++ "\n]\n")
