import ProtogaLattice.Implementation.Nebula.Circuit.PortApp

/-!
# The application with no rows

Decision record: `paper/decisions/DR-029-starstream-prover.md`, unit S3. Ported from SuperNeo at
`4630ccf`, `formal/nightstream-fprime/NightstreamFPrime/Lifecycle/Nebula/FreeApp.lean`
(Apache-2.0; see `NOTICE`). Only the names and the imports differ.

Owns the free application of a geometry (SuperNeo's SPEC.md section 7.6): any number of state
words, no private words, no rows, and a model that takes every step of `B_ops`
ports to any state. The memory rows are its only checks, so an execution of it
is a replay of its active ports (`MemoryTrace.executes_accessAll`), and with a
binding it gives `MemoryConsistent` for a catalog
(`MemoryTrace.memoryConsistent_of_executes`). It owns the free app's port coverage
and its half of completeness. -/

namespace ProtogaLattice.Exec.Memory

open ProtogaLattice.Protocols.Memory

/-- The free application with `width` state words. Its model does not check
port validity: the access rule of `Executes` does, and `PortApp.sound` gives
the model only rows O1, O3, and O7, not O5 and O6. -/
def freeApp (p : Geometry) (width : ℕ) (small : width < fieldModulus) : PortApp p where
  width := width
  aux := 0
  model := { Step := fun _ ports _ => ports.length = p.bOps, idle := fun _ => by simp [idlePorts] }
  rows := []
  width_lt := small
  portsLength := id
  sound := fun _ _ _ _ => List.length_ofFn
  complete := by
    intros
    exact ⟨Fin.elim0, by simp [ConstraintsHold]⟩

end ProtogaLattice.Exec.Memory
