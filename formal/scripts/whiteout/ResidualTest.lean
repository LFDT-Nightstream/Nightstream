import tests.Whiteout.ResidualProof

namespace Whiteout.Residual.Example

open ProtogaLattice.Exec ProtogaLattice.Exec.Circuit

attribute [local instance] fact_nonSquare_v1
local notation "E" => Fq2 ProtogaLattice.Params.v1Modulus 2

private def draw (n : ℕ) : Draw E n := ⟨fun _ => 0, 11, 13, fun _ => 2⟩

private def inputs : Inputs E where
  wasm := draw 21
  interleaving := draw 20
  omega := 5
  mu := 3
  rho _ := 2
  offsets _ := ![7, 8, 9, 10]
  lane i := i.val + 1
  weights i j _ := if i = 0 ∧ j = 0 then 1 else 0

private def pads : Slots E := fun i => ⟨Fin.ofNat _ (i.val + 1), Fin.ofNat _ (i.val + 12)⟩

private def terminal (selector : E) : E :=
  selector * 2 * (2 ^ 2 - 1) + 11 * ((3 + 7) * (4 + 8) - (5 + 9) + (6 + 10) ^ 7)

private def witness : Values E where
  wasm i j := if i = 20 ∧ j = 0 then (terminal 1 + 13 * terminal 2) / 2 else 0
  interleaving i j := if i = 19 ∧ j = 0 then -(terminal 3 / 2) else 0
  named _ := ![2, 3, 4, 5, 6]
  quadratic _ _ := 0
  evaluation := (1 + 3 + 3 ^ 2) * (2 + 3 * 5 + 4 * 5 ^ 2 + 5 * 5 ^ 3 + 6 * 5 ^ 4) * 2 ^ 22

private def wire : Slots E :=
  pack witness (fun _ => ![4, 16 ^ 2, 16 ^ 4, 16 ^ 6]) + pads

private def test : IO Unit := do
  let eq : Fin 2 → E := ![-1, 1]
  let rel := build inputs eq 1 wire
  unless rel.check pads do
    throw (IO.userError "residual rows rejected a valid trace")
  for i in List.finRange 359 do
    let changed := Function.update pads i (pads i + 1)
    if rel.check changed then
      throw (IO.userError s!"residual rows accepted a changed pad at {i.val}")
  if check inputs ![1, 1] 1 pads wire || check inputs ![-1, -1] 1 pads wire ||
      check inputs eq 2 pads wire then
    throw (IO.userError "residual rows accepted a changed public coefficient")
  IO.println "v1 residual rows accepted the example and rejected 359 pad changes and 3 coefficient changes"

#eval test

end Whiteout.Residual.Example
