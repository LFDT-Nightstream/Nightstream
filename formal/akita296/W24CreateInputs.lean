import W24CreateWire
import W24CreateEvents

set_option autoImplicit false
set_option maxRecDepth 16000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire

def bindInputs (st : Compact.Statement) (u : Inputs) : Compact.Statement := ⟨st.1, u⟩

def proofInputs (joint : ByteArray) : Option Inputs :=
  (Factored.decode .compact joint (fun _ => 4) (fun _ => 7)).map fun a => a.inputs

theorem bindInputs_claims (st : Compact.Statement) (u : Inputs) :
    (bindInputs st u).claims = st.claims := rfl

theorem bindInputs_registered (st : Compact.Statement) (u : Inputs) :
    (bindInputs st u).registered = ⟨st.registered.1, st.registered.geometry, u⟩ := rfl

theorem bindInputs_endpoints (st : Compact.Statement) (u : Inputs) :
    smallEndpoints (bindInputs st u).registered = smallEndpoints st.registered := rfl

theorem bindInputs_header (st : Compact.Statement) (u : Inputs) (c : Fin 3) :
    let h := (bindInputs st u).rows.header c
    (∀ j : Fin 4, h.state (Fin.castAdd 4 j) = u c j) ∧
      (fun j : Fin 4 => h.state (Fin.natAdd 4 j)) =
        st.rows.link c (st.claims.claim c).z0 (st.claims.claim c).zn :=
  ⟨((bindInputs st u).header c).2.2, ((bindInputs st u).rows.header c).binds⟩

variable {raw : ByteArray} {body : Factored.Argument raw (fun _ => 4) (fun _ => 7)}

theorem compact_bindInputs_iff (st : Compact.Statement) (u : Inputs) :
    Factored.Small.compact (bindInputs st u) raw = some body ↔
      Factored.decode .compact raw (fun _ => 4) (fun _ => 7) = some body ∧ body.inputs = u :=
  (Factored.Small.compact_iff (bindInputs st u)).trans (and_congr Iff.rfl eq_comm)

theorem proofInputs_of_compact {st : Compact.Statement}
    (parsed : Factored.Small.compact st raw = some body) :
    proofInputs raw = some st.input := by
  obtain ⟨decoded, inputs⟩ := (Factored.Small.compact_iff st).mp parsed
  exact Option.map_eq_some_iff.mpr ⟨body, decoded, inputs.symm⟩

theorem proofInputs_iff (st : Compact.Statement) {u : Inputs} :
    proofInputs raw = some u ↔ ∃ a, Factored.Small.compact (bindInputs st u) raw = some a := by
  unfold proofInputs
  rw [Option.map_eq_some_iff]
  exact exists_congr fun _ => (compact_bindInputs_iff st u).symm

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.bindInputs_claims
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.bindInputs_registered
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.bindInputs_endpoints
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.bindInputs_header
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.compact_bindInputs_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.proofInputs_of_compact
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.proofInputs_iff

end ProtogaLattice.Akita.Fresh24.Transaction.Wire
