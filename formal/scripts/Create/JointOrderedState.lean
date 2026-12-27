import scripts.Create.JointOrdered
import scripts.Create.JointComplete
import ProtogaLattice.Implementation.Nebula.Circuit.JointOrderedLink

namespace CreateHistory.JointCircuit.Lowering

open ProtogaLattice.Exec Circuit Memory
open private Wired from scripts.Create.JointReady
open private Bits accesses srcForms dstForms ramForms evalAll boundaryHash from scripts.Create.JointLoweringProof
open private value from scripts.Create.JointRefinement

private def orderedState (z : Memory.Env) (start : ℕ) (first last : List F) : Prop :=
  let P : Joint.Endpoints.Root := fun i => z (start + i.val)
  let A : Joint.Endpoints.Root := fun i => z (start + 4 + i.val)
  let k := value z (start + 8) 6
  Bits z (start + 8) 6 ∧
    ∃ x y : Joint.Endpoints.Root, first = List.ofFn x ∧ last = List.ofFn y ∧
      (k = 0 → x = A) ∧
      (fun i : Fin 4 => z (1 + i.val)) = Joint.Ordered.input P A k x ∧
      (fun i : Fin 4 => z (5 + i.val)) = Joint.Ordered.link P A (k + 1) y

private def orderedLimit (l : Layout) :=
  l.switchCol + (routingPlan l.slots l.rom l.ram).switches.size + 14

private def orderedRows (z : Memory.Env) (l : Layout) (app : Fragment) (data : Vector ℕ l.rom)
    (routes : Routing → List Linear → List Linear → Prop) : Prop :=
  let route := routingPlan l.slots l.rom l.ram
  let img := concrete l data
  let first := (ramForms 9 l.ram).toArray
  let ops := 9 + l.ram*32
  let fin := ops + l.slots*l.slotWidth
  let last := (ramForms fin l.ram).toArray
  let src := srcForms l img.sources first ops
  let dst := dstForms l last ops
  RowsHold z app.gates.toList ∧
  Bits z 9 (l.ram*32) ∧
  Joint.Checked l.geometry 0 (accesses z l ops 0 l.slots) ∧
  Bits z fin (l.ram*32) ∧
  Bits z (fin + l.ram*32) (l.ram*l.stampWidth) ∧
  routes route src dst ∧
  orderedState z (l.switchCol + route.switches.size)
    (boundaryHash l.mode (Endpoint.words z img.header) (Endpoint.words z first)
      (Endpoint.words z (Endpoint.columns l.stateCol l.width)))
    (boundaryHash l.mode (Endpoint.words z img.header) (Endpoint.words z last)
      (Endpoint.words z app.output))

private def OrderedReady (z : Memory.Env) (l : Layout) (app : Fragment) (data : Vector ℕ l.rom) : Prop :=
  orderedRows z l app data fun route src dst =>
    ∃ wire, Wired route (evalAll z src) (evalAll z dst) wire ∧
      ∀ i < route.switches.size, z (l.switchCol+i) = wire (src.length+2*i)

private def OrderedRelates (z : Memory.Env) (l : Layout) (app : Fragment) (data : Vector ℕ l.rom) : Prop :=
  orderedRows z l app data fun route src dst =>
    route.validate src.length dst.length → (evalAll z dst : Multiset F) ≤ evalAll z src

end CreateHistory.JointCircuit.Lowering
