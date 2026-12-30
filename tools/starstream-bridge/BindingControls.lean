import HonestBinding
import BindingEquations

open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Protocols.Memory
open ProtogaLattice.Protocols.Memory.MemoryTrace

namespace JointBridge.Ports

open private Values Equation from BindingModel
open private validPlan from BindingPlan
open private bindingRows from Binding
open private checkSeparate from HonestBinding
open private verifyEquations from BindingEquations
open CreateHistory.JointCircuit.Lowering.Starstream
open private rawRow from scripts.Create.StarstreamSource

private def catalog (second : PortKind) (kind : MemoryKind := .ram) : List MemorySpec :=
  [⟨0, kind, [⟨[300,301], 302, .read, .when 303⟩, ⟨[300,301], 304, second, .when 305⟩]⟩]

private def regions (base : Nat := 16) (widths : List Nat := [2,1]) : Binding :=
  ⟨fun i => if i == 0 then some ⟨base, widths⟩ else none⟩

private def fixture (ops : List (Option PortAccess)) (words : List Nat) : Values := fun i =>
  if i < 112 * ops.length then
    let op := Memory.Joint.publicSlot (ops.getD (i / 112) none)
    (Memory.encodeOp ⟨9,13,16,896,8704,1,64⟩ op 0).word (i % 112)
  else Memory.natWord (words.getD (i - 300) 0)

private def accepts (cat : List MemorySpec) (slots : List (List Nat))
    (ops : List (Option PortAccess)) (words : List Nat) : Bool :=
  let z := fixture ops words
  ops.length == slots.length && validPlan cat (regions) slots &&
    (bindingRows cat cat (regions) slots).all fun row =>
      row.a.eval z * row.b.eval z + row.s.eval z ^ 7 == row.c.eval z

private def controls : IO Unit := do
  let cat := catalog (.write (some 306))
  let load : PortAccess := ⟨false, true, 22, 9, 9⟩
  let store : PortAccess := ⟨true, true, 22, 9, 42⟩
  let pair := [[0], [1]]
  let shared := [[0,1]]
  let both := [2,1,9,1,42,1,9]
  let readOnly := [2,1,9,1,42,0,9]
  let writeOnly := [2,1,9,0,42,1,9]
  let neither := [2,1,9,0,42,0,9]
  let readAt := fun a => accepts cat shared [some a] readOnly
  let writeAt := fun a => accepts cat shared [some a] writeOnly
  let row : Equation := .product (.var 0) (.var 303) 0
  let copy := rawRow id row
  let copies := verifyEquations [] [row, row] [copy, copy] id
  let positive := [
    ("equal products", copies #[1,0]),
    ("separate port columns", checkSeparate cat pair),
    ("read", readAt load), ("write", writeAt store),
    ("inactive", accepts cat shared [none] neither),
    ("ordered", accepts cat pair [some load, some store] both),
    ("inactive inversion", accepts cat pair.reverse [none, some load] readOnly),
    ("independent reads", accepts (catalog .read) pair.reverse
      [some load, some load] (both.set 4 9)),
    ("ROM", accepts (catalog .read .rom) shared [some { load with isRam := false }] readOnly),
    ("write without prior column", accepts (catalog (.write none)) shared
      [some { store with vr := 11 }] writeOnly)]
  let negative := [
    ("reused equation", copies #[0,0]),
    ("missing index", copies #[1]),
    ("outside index", copies #[1,2]),
    ("extra product", verifyEquations [] [row] [copy,copy] id #[0]),
    ("wrong constant", verifyEquations [] [{row with c := .ofConst 1}] [copy] id #[0]),
    ("aliased gate", checkSeparate [⟨0,.ram,[⟨[300,301],302,.read,.when 0⟩]⟩] [[0]]),
    ("missing", validPlan cat (regions) [[0]]),
    ("duplicate", validPlan cat (regions) [[0,0]]),
    ("unknown", validPlan cat (regions) [[0,2]]),
    ("unsupported activation", validPlan [⟨0,.ram,[⟨[300,301],302,.read,.always⟩]⟩] (regions) [[0]]),
    ("arity", validPlan cat (regions 16 [3]) pair),
    ("misaligned", validPlan cat (regions 17) pair),
    ("outside width", validPlan cat (regions 8192) pair),
    ("no high bits", validPlan cat (regions 0 [12,1]) pair),
    ("non-Boolean sum of one", accepts (catalog .read) shared [some load]
      [2,1,9,2,9,Params.v1Modulus-1,9]),
    ("two active", accepts (catalog .read) shared [some load] (both.set 4 9)),
    ("false padding", accepts cat shared [none] readOnly),
    ("orphan access", accepts cat shared [some load] neither),
    ("shifted access", accepts cat pair [none, some load] readOnly),
    ("write flag", readAt { load with isWrite := true }),
    ("namespace", readAt { load with isRam := false }),
    ("low address", readAt { load with addr := 21 }),
    ("region", readAt { load with addr := 14 }),
    ("out-of-range component", accepts cat shared [some load] [6,0,9,1,42,0,9]),
    ("read value", readAt { load with vr := 11, vw := 11 }),
    ("write value", writeAt { store with vw := 43 }),
    ("prior", writeAt { store with vr := 11 }),
    ("dependent inversion", accepts cat pair.reverse
      [some { store with vw := 9 }, some load] (both.set 4 9))]
  for (name, ok) in positive do
    unless ok do throw (IO.userError s!"rejected {name}")
  for (name, ok) in negative do
    if ok then throw (IO.userError s!"accepted {name}")
  IO.println s!"Binding controls passed ({positive.length} positive, {negative.length} negative)"

#eval controls

end JointBridge.Ports
