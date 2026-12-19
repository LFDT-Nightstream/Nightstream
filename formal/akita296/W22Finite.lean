import W22Levels
import ProtogaLattice.Spec.Compression.Accumulator
import ProtogaLattice.Implementation.Nebula.Circuit.Basic

set_option autoImplicit false

namespace ProtogaLattice.Akita.W22

open Exec

theorem finiteData : Finite (Data (Fq2 Memory.fieldModulus 2)) := inferInstance

theorem finitePayload : Finite ((g : Fin 1) → (root.shape g).Payload) := inferInstance

end ProtogaLattice.Akita.W22

#audit_axioms ProtogaLattice.Akita.W22.finiteData
#audit_axioms ProtogaLattice.Akita.W22.finitePayload
