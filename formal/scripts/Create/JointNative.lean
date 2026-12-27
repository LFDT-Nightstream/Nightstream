import tests.Meta.AxiomAudit
import scripts.Create.Joint
import scripts.Create.JointRoutingProof

namespace CreateHistory.JointCircuit.Native

deriving instance DecidableEq for Cell
deriving instance DecidableEq for Registration

private def word (bytes : ByteArray) (i : ℕ) : ℕ := Id.run do
  let mut n := 0
  for j in [:8] do n := n * 256 + bytes[8*i+7-j]!.toNat
  return n

def decode (data trace : ByteArray) : Option (Registration × Array ℕ) := do
  guard (data.size ≥ 80)
  let rows := word data 8
  let spans := word data 9
  guard (8 * (10 + spans) ≤ data.size ∧ trace.size = 8 * (1 + rows + 9 + spans))
  let mut cursor := 10 + spans
  let mut matrices := #[]
  for _ in [:4] do
    guard (8 * (cursor + 1) ≤ data.size)
    let count := word data cursor
    guard (8 * (cursor + 1 + 3*count) ≤ data.size)
    let cells := Array.ofFn fun i : Fin count =>
      let k := cursor + 1 + 3*i.val
      (⟨word data k,word data (k+1),word data (k+2)⟩ : Cell)
    matrices := matrices.push cells
    cursor := cursor + 1 + 3*count
  guard (8 * cursor = data.size)
  let widths := Array.ofFn fun i : Fin spans => word data (10+i.val)
  let defs := Array.ofFn fun i : Fin rows =>
    match word trace (1+i.val) with
    | 0 => none
    | j+1 => some j
  let z := Array.ofFn fun i : Fin (9+spans) => word trace (1+rows+i.val)
  guard (z.extract 1 9 = Array.ofFn fun i : Fin 8 => word data i.val)
  return (⟨matrices,widths,defs,word trace 0⟩,z)

def checkRouting (l : Layout) : Bool :=
  (routingPlan l.slots l.rom l.ram).validate (l.rom+l.ram+l.slots) (l.slots+l.ram)

def validate (l : Layout) (app : Fragment) (rom : Vector ℕ l.rom) (prior inputs : Array ℕ)
    (data trace : ByteArray) : Option (Registration × Array ℕ) := do
  guard (checkRouting l)
  let (native,z) ← decode data trace
  let reference ← (registerTemplate l app rom).toOption
  guard (native = reference)
  let expected ← (reference.execute prior inputs).toOption
  guard (z = expected)
  return (native,z)

private theorem success {α : Type} (x : Except String α) (y : α) :
    x.toOption = some y ↔ x = .ok y := by cases x <;> simp [Except.toOption]

theorem validate_iff (l : Layout) (app : Fragment) (rom : Vector ℕ l.rom)
    (prior inputs : Array ℕ) (data trace : ByteArray) (r : Registration) (z : Array ℕ) :
    validate l app rom prior inputs data trace = some (r,z) ↔
      checkRouting l = true ∧ decode data trace = some (r,z) ∧ register l app rom = .ok r ∧
      r.execute prior inputs = .ok z := by
  simp [validate, registerTemplate_eq, Option.bind_eq_some_iff, guard, success]

end CreateHistory.JointCircuit.Native

#audit_axioms CreateHistory.JointCircuit.Native.validate_iff
