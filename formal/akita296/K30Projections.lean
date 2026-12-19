import K30Challenges

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 720000

namespace ProtogaLattice.Akita.K30Challenges

open Exec
open ProtogaLattice.Compression.Verifier (Challenges)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
local notation "E" => Fq2 Memory.fieldModulus 2

def Projected (C : Type) [Fintype C] [Nonempty C] : Prop :=
  ∃ d : Projection Reply C, Fair d.decode ∧ sample Reply C = d.decode

theorem scalar_projection : Projected E :=
  sample_projection (Projection.scalar (n := 2047)) fair_scalar

theorem vector_projection {n : ℕ} (fit : n ≤ 2048) : Projected (Fin n → E) :=
  sample_projection (.vector fit) (fair_fields fit)

variable (P : ProtogaLattice.Compression.Verifier.Params Zq E)

theorem base_projection (fit : P.lookups ≤ 2048) : Projected (Fin P.lookups → Zq) :=
  sample_projection (.base (q := Memory.fieldModulus) (r := 2) fit) (fair_base P fit)

theorem lookup_projection (fit : width P ≤ 2048) : Projected (Challenges P) :=
  sample_projection (.lookup (l := P.lookups) (c := P.claims) (s := P.spanVars) fit)
    (fair_challenges P fit)

theorem projections (lookups : P.lookups = 4) (claims : P.claims ≤ 32) (span : P.spanVars ≤ 30) :
    Projected E ∧ (∀ n ≤ 2048, Projected (Fin n → E)) ∧
      Projected (Fin P.lookups → Zq) ∧ Projected (Challenges P) :=
  ⟨scalar_projection, fun _ h => vector_projection h, base_projection P (by omega),
    lookup_projection P (by unfold width; omega)⟩

end ProtogaLattice.Akita.K30Challenges

#audit_axioms ProtogaLattice.Akita.K30Challenges.scalar_projection
#audit_axioms ProtogaLattice.Akita.K30Challenges.vector_projection
#audit_axioms ProtogaLattice.Akita.K30Challenges.base_projection
#audit_axioms ProtogaLattice.Akita.K30Challenges.lookup_projection
#audit_axioms ProtogaLattice.Akita.K30Challenges.projections
