import test_fixture

open test_fixture ProtogaLattice.Protocols.Memory.MemoryTrace

example : circuit.constraints.length = 65 := rfl
example : (circuit.constraints[63]?.map (fun r => r.row.a.terms)) = some [(2, 1)] := rfl
example : (circuit.constraints[64]?.map (fun r => r.row.a.terms)) = some [(1, 1)] := rfl
example : circuit.column? "bits" 3 = some 3 := rfl

private def witness : circuit.Assignment := fun i => if i.val = 2 then 9 else if i.val = 4 then 0 else 1

example : circuit.publicInputs witness = [1] := rfl
example : circuit.stateIn witness = [1] := rfl
example : circuit.stateOut witness = [9] := rfl
example : circuit.events witness = [.write 0 [1] 9 (some 1)] := rfl

private def satisfyingWitness : circuit.Assignment := ![1, 1, 0, -1, 0]

open ProtogaLattice.Exec.Circuit in
example : circuit.Sat satisfyingWitness := by
  refine ⟨rfl, ?_⟩
  simp only [circuit, rows0, rows1, List.flatten_cons, List.flatten_nil, List.cons_append,
    List.nil_append, List.map_cons, List.map_nil, rowsHold_cons, rowsHold_nil, Row.product_holds]
  repeat' constructor

example (env : ProtogaLattice.Exec.Circuit.Env ProtogaLattice.Params.v1Modulus) :
    let r := (rows1.head (by decide)).row
    r.Holds env ↔ r.a.eval env * r.b.eval env = r.c.eval env :=
  ProtogaLattice.Exec.Circuit.Row.product_holds _ _ _ _
