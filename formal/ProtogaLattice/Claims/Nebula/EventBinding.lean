import ProtogaLattice.Proofs.Nebula.Memory.EventBinding

/-! # Binding memory accesses to catalog events -/

namespace ProtogaLattice.Claims.Nebula

open ProtogaLattice.Protocols.Memory

variable {E Digest σ : Type} [CommRing E]

open MemoryTrace in
/-- If the bound accesses preserve dependent event order, replay of the catalog events agrees
with the final machine on every live mapped cell. Regions must be disjoint, addresses in range,
and the initial catalog state must match the plan's memory images. -/
theorem event_binding {q : ℕ} {catalog : List MemorySpec} {b : Binding} {p : Plan}
    {app : Application p.toGeometry σ} {s s' : σ} {final : Machine}
    {steps : List (List (Option PortAccess))} {initial : MemoryState}
    {rows : List (Witness q)} {order : List Event}
    (exec : Executes p.toGeometry app s (initialMachine p) steps s' final)
    (disjoint : b.Disjoint catalog)
    (inRange : ∀ e ∈ eventsForTrace catalog rows, b.InRange e.memory e.address)
    (start : b.Initial catalog p initial) (reorders : Reorders (eventsForTrace catalog rows) order)
    (bound : List.Forall₂ (b.Binds catalog) order (steps.flatMap fun ports => ports.filterMap id)) :
    ∃ state, Replay initial (eventsForTrace catalog rows) state ∧
      Agrees p.toGeometry catalog b state final.memory :=
  agrees_of_executes exec disjoint inRange start reorders bound

end ProtogaLattice.Claims.Nebula
