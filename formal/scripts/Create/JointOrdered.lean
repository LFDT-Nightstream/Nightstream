import Batteries.Tactic.OpenPrivate
import scripts.Create.Joint

namespace CreateHistory.JointCircuit

open ProtogaLattice.Exec Circuit Memory
open JointProgram
open private Builder Emit emit digest pack takeBits operations routeRows boundary checkGeometry
  inputColumn from scripts.Create.Joint

local instance : Inhabited Linear := ⟨0⟩

private def product (x y : Linear) : Emit Linear := do
  let col := Builder.next (← get)
  modify fun b => Builder.mk (col + 1) (Builder.bit b) (Builder.defines b) (Builder.a b)
    (Builder.b b) (Builder.c b) (Builder.s b) (Builder.gates b)
  emit (.product x y (.var col)) (some col)
  return .var col

private def orderedOutput (start : ℕ) (before after : Array Linear) : Emit (Array Linear) := do
  let prior := (Array.range 4).map fun i => Lin.var (start + i)
  let initial := (Array.range 4).map fun i => Lin.var (start + 4 + i)
  let bits := start + 8
  for i in [:indexBits] do emit (.bit (.var (bits + i)))
  let index := pack bits indexBits
  let one := Lin.ofConst (natWord 1)
  let mut first := one - Lin.var bits
  for i in [1:indexBits] do first ← product first (one - Lin.var (bits + i))
  let continuation ← digest Domain.link.tag (linkWords prior initial index before)
  for i in [:4] do
    let (lhs,rhs) := selection prior[i]! continuation[i]! (Lin.var (1 + i))
    emit (.product first lhs rhs)
    emit (.zeroProduct first (before[i]! - initial[i]!))
  digest Domain.link.tag (linkWords prior initial (index + one) after)

private def orderedBuild (l : Layout) (app : Fragment) (route : Routing) (image : Image Linear) :
    Emit Unit := do
  let state := (Array.range l.width).map fun i => Lin.var (l.stateCol + i)
  let ram ← (Array.range l.ram).mapM fun _ => takeBits 32
  let initial ← boundary .committedBoundary image.header ram state
  let (sources, targets, last) ← operations l image.sources ram
  unless Builder.bit (← get) == l.stateCol do throw "incorrect memory bit count"
  routeRows route l.switchCol sources targets
  for row in app.gates do emit row
  let terminal ← boundary .committedBoundary image.header last app.output
  let output ← orderedOutput (l.switchCol + route.switches.size) initial terminal
  for f in output, i in [:4] do emit (.output (.var (5+i)) f) (some (5+i))

private def orderedSpans (l : Layout) (switches computed : ℕ) : Array ℕ :=
  Array.replicate l.bitInputs 1 ++ Array.replicate l.width 41 ++ Array.replicate l.bits 1 ++
    Array.replicate (l.inputs - l.bits + switches + 8) 41 ++ Array.replicate indexBits 1 ++
    Array.replicate computed 41

private def orderedRegistration (l : Layout) (app : Fragment) (rom : Vector ℕ l.rom)
    (route : Routing) : Except String Registration := do
  let next := l.switchCol + route.switches.size + orderedWords
  let (_, b) ← (orderedBuild l app route (concrete l rom)).run
    (Builder.mk next 9 #[] #[] #[] #[] #[] (Erased.mk []))
  unless Builder.next b ≤ 2^30 && (Builder.defines b).size ≤ 2^30 do throw "joint circuit too large"
  let spans := orderedSpans l route.switches.size (Builder.next b - next)
  return ⟨#[Builder.a b,Builder.b b,Builder.c b,Builder.s b],spans,Builder.defines b,next - 9⟩

def registerOrdered (l : Layout) (app : Fragment) (rom : Vector ℕ l.rom) :
    Except String Registration := do
  checkGeometry l rom
  unless l.mode == .committedBoundary do throw "ordered circuits need committed boundaries"
  unless app.output.size == l.width && l.bits ≤ l.inputs do throw "invalid application widths"
  let valid (f : Linear) := f.terms.all fun (j, _) => inputColumn l j
  unless app.output.all valid && app.gates.all (fun g =>
      valid g.a && valid g.b && valid g.c && valid g.s) do throw "invalid application port"
  orderedRegistration l app rom (routingPlan l.slots l.rom l.ram)

end CreateHistory.JointCircuit
