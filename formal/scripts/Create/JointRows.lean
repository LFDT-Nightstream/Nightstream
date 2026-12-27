import ProtogaLattice.Implementation.Circuits.Rows.Rows
import ProtogaLattice.Implementation.Nebula.Circuit.Joint
import Lean.Data.Json
import scripts.Create.Types

namespace CreateHistory

open ProtogaLattice.Exec Circuit Memory

structure Capture where
  name : String
  geometry : List ℕ
  circuit_rows : ℕ
  app_aux : ℕ × ℕ
  op_slots : ℕ × ℕ
  op_words : ℕ
  rom : Array ℕ
  ram : Array ℕ
  app_in : ℕ × ℕ
  app_out : ℕ × ℕ
  values : Array ℕ
  declared_boolean : Array Bool
  ops : Array (List ℕ)
  final_ts : ℕ
  deriving Lean.FromJson

abbrev Form := ℕ × List (ℕ × ℕ)
abbrev Rows := Array (List Form)

namespace JointCircuit

abbrev Linear := Lin fieldModulus
abbrev Gate := Row fieldModulus

structure Application where
  gates : Array Gate
  inputs : Array ℕ
  bits : ℕ

private def linear (f : Form) : Linear :=
  ⟨natWord f.1, f.2.map fun (i, a) => (i, natWord a)⟩

private def bitColumn (a b c : Form) : Option ℕ := do
  let (u, [(x, k)]) := a | none
  let (v, [(y, l)]) := b | none
  guard (x == y && c.2.all (·.1 == x))
  let q := natWord k * natWord l
  let m := c.2.headD (x, 0)
  guard (q != 0 && natWord u * natWord v == natWord c.1 &&
    q + natWord k * natWord v + natWord l * natWord u == natWord m.2)
  return x

-- DR-032, Row.pow7. Starstream emits x², x⁴, x⁶, x⁷ consecutively.
private def powerRow (rows : Rows) (i : ℕ) (aux : ℕ × ℕ) (refs : Array ℕ) :
    Option Gate := do
  let [x, x', (0, [(u, 1)])] ← rows[i]? | none
  let [a, b, (0, [(v, 1)])] ← rows[i+1]? | none
  let [c, d, (0, [(w, 1)])] ← rows[i+2]? | none
  let [e, f, (0, [(y, 1)])] ← rows[i+3]? | none
  let variableForm (j : ℕ) : Form := (0, [(j, 1)])
  guard (x == x' && a == variableForm u && b == a && c == variableForm v &&
    d == a && e == variableForm w && f == x)
  guard ([u, v, w].all fun j => aux.1 ≤ j && j < aux.2)
  guard (refs[u]! == 4 && refs[v]! == 2 && refs[w]! == 2)
  return .pow7 (linear x) (.var y)

private def inside (interval : ℕ × ℕ) (j : ℕ) : Bool :=
  interval.1 ≤ j && j < interval.2

private def checkLayout (c : Capture) : IO Unit := do
  let slots := 3 + (max c.rom.size c.ram.size).log2 + 64
  unless c.app_in.2 - c.app_in.1 == c.app_out.2 - c.app_out.1 &&
      c.op_words ≥ slots && c.op_slots.2 - c.op_slots.1 == c.ops.size * c.op_words do
    throw (IO.userError s!"invalid application widths for {c.name}")
  let mut endCol := 0
  for (lo, hi) in #[c.app_in, c.app_out, c.app_aux, c.op_slots].qsort (·.1 < ·.1) do
    unless endCol ≤ lo && lo ≤ hi && hi ≤ c.values.size do
      throw (IO.userError s!"invalid application range for {c.name}")
    endCol := hi

private def applicationRows (c : Capture) (rows : Rows) : IO (Array Gate × Array Bool) := do
  unless c.declared_boolean.size == c.values.size && c.circuit_rows == rows.size do
    throw (IO.userError s!"invalid application dimensions for {c.name}")
  checkLayout c
  let mut refs := Array.replicate c.values.size 0
  for row in rows do
    for (offset, terms) in row do
      unless offset < fieldModulus do throw (IO.userError "invalid application constant")
      let mut first := 0
      for (j, k) in terms do
        unless first ≤ j && j < refs.size && 0 < k && k < fieldModulus do
          throw (IO.userError "invalid application term")
        first := j + 1
        refs := refs.modify j (· + 1)
  let mut gates := Array.emptyWithCapacity rows.size
  let mut bits := Array.replicate c.values.size false
  let mut skip := 0
  for row in rows, i in [:rows.size] do
    if i < skip then continue
    if let some gate := powerRow rows i c.app_aux refs then
      gates := gates.push gate
      skip := i + 4
      continue
    let [a, b, d] := row | throw (IO.userError "expected three R1CS forms")
    if let some j := bitColumn a b d then
      if !bits[j]! then
        gates := gates.push (.bit (.var j))
        bits := bits.set! j true
    else if a.2.isEmpty || b.2.isEmpty then
      let (k, e) := if a.2.isEmpty then (a.1, b) else (b.1, a)
      let reduced := (linear d - Lin.smul (natWord k) (linear e)).compact
      let lhs : Linear := { reduced with terms := reduced.terms.filter (·.2 != 0) }
      if lhs.terms.isEmpty then
        unless lhs.const == 0 do throw (IO.userError s!"impossible row {i}")
      else
        gates := gates.push (.output lhs 0)
    else
      gates := gates.push (.product (linear a) (linear b) (linear d))
  return (gates, bits)

def application (c : Capture) (rows : Rows) : IO Application := do
  let (gates, bits) ← applicationRows c rows
  let portWidth := 3 + (max c.rom.size c.ram.size).log2 + 64
  let mut used := Array.replicate c.values.size false
  for row in gates do
    for f in [row.a, row.b, row.c, row.s] do
      for (j, _) in f.terms do
        unless inside c.app_in j || inside c.app_out j || inside c.app_aux j ||
            (inside c.op_slots j && (j - c.op_slots.1) % c.op_words < portWidth) do
          throw (IO.userError s!"unmapped application column {j}")
        used := used.set! j true
  let mut lanes := #[]
  let mut fields := #[]
  for j in [c.app_aux.1:c.app_aux.2] do
    if used[j]! then
      if bits[j]! || c.declared_boolean[j]! then lanes := lanes.push j
      else fields := fields.push j
  return ⟨gates, lanes ++ fields ++ (Array.range' c.app_out.1 (c.app_out.2 - c.app_out.1)), lanes.size⟩

end JointCircuit

def applicationWidth (c : Capture) (rows : Rows) : IO ℕ := do
  return (← JointCircuit.application c rows).inputs.size

end CreateHistory
