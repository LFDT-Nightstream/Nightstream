import scripts.Create.JointRefinement
namespace CreateHistory.JointCircuit.Lowering

open ProtogaLattice.Exec Circuit Memory
open private equation Bits accesses srcForms dstForms ramForms evalAll boundaryHash StateRelation
  from scripts.Create.JointLoweringProof

private def Solved (z : Memory.Env) (r : Registration) : Prop :=
  ∃ a b c s, r.cells = #[a,b,c,s] ∧ ∀ i j, r.defines[i]? = some (some j) → 9 ≤ j → equation z a b c s i

private def Wired (r : Routing) (src dst : List F) (wire : ℕ → F) : Prop :=
  (List.range src.length).map wire = src ∧
  (∀ i : Fin r.switches.size,
    [wire (src.length+2*i.val),wire (src.length+2*i.val+1)].Perm
      [wire r.switches[i].first, wire r.switches[i].second]) ∧
  r.outputs.toList.map wire = dst

private def Ready (z : Memory.Env) (l : Layout) (app : Fragment) (data : Vector ℕ l.rom) : Prop :=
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
  (∃ wire, Wired route (evalAll z src) (evalAll z dst) wire ∧
    ∀ i < route.switches.size, z (l.switchCol+i) = wire (src.length+2*i)) ∧
  StateRelation z l route.switches.size
    (boundaryHash l.mode (Endpoint.words z img.header) (Endpoint.words z first)
      (Endpoint.words z (Endpoint.columns l.stateCol l.width)))
    (boundaryHash l.mode (Endpoint.words z img.header) (Endpoint.words z last)
      (Endpoint.words z app.output))

private def Routable (l : Layout) : Prop :=
  ∀ src dst : List F, src.length = l.rom+l.ram+l.slots → dst.length = l.slots+l.ram →
    (dst : Multiset F) ≤ src → ∃ wire, Wired (routingPlan l.slots l.rom l.ram) src dst wire

private def limit (l : Layout) := l.switchCol + (routingPlan l.slots l.rom l.ram).switches.size + l.mode.txWords

end CreateHistory.JointCircuit.Lowering
