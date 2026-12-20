import K30Report

set_option autoImplicit false

namespace ProtogaLattice.Akita.K30

open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators

noncomputable def coordinates {n size : ℕ} (B : Batch (Fin n))
    (fits : ∑ g, (B.shape g).blocks ≤ size) : B.Block ↪ Fin size :=
  ((place fun g => (B.shape g).blocks).symm.toEmbedding).trans (Fin.castLEEmb fits)

end ProtogaLattice.Akita.K30

#audit_axioms ProtogaLattice.Akita.K30.coordinates
