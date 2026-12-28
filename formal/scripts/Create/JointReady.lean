import scripts.Create.JointRefinement

namespace CreateHistory.JointCircuit.Lowering

open ProtogaLattice.Exec Circuit Memory
open private equation from scripts.Create.JointLoweringProof

private def Solved (z : Memory.Env) (r : Registration) : Prop :=
  ∃ a b c s, r.cells = #[a,b,c,s] ∧ ∀ i j, r.defines[i]? = some (some j) → 9 ≤ j → equation z a b c s i

private def Wired (r : Routing) (src dst : List F) (wire : ℕ → F) : Prop :=
  (List.range src.length).map wire = src ∧
  (∀ i : Fin r.switches.size,
    [wire (src.length+2*i.val),wire (src.length+2*i.val+1)].Perm
      [wire r.switches[i].first, wire r.switches[i].second]) ∧
  r.outputs.toList.map wire = dst

private def Routable (l : Layout) : Prop :=
  ∀ src dst : List F, src.length = l.rom+l.ram+l.slots → dst.length = l.slots+l.ram →
    (dst : Multiset F) ≤ src → ∃ wire, Wired (routingPlan l.slots l.rom l.ram) src dst wire

end CreateHistory.JointCircuit.Lowering
