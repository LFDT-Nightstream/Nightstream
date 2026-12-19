import W24CreateWire
import W24LinkedVerifier

set_option autoImplicit false
set_option maxRecDepth 16384

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium

open Pieces.V2

def proofInputs (joint : ByteArray) : Option (Fin 5 → Root) :=
  (Linked.decode joint (fun _ => 4)).map fun a => a.inputs

theorem proofInputs_iff (r : Registered) {raw : ByteArray} :
    proofInputs raw = some r.input ↔ ∃ a, Linked.compact r raw = some a := by
  erw [proofInputs, Option.map_eq_some_iff]
  exact exists_congr fun _ => (and_congr Iff.rfl eq_comm).trans (Linked.compact_iff r).symm

theorem empty_rejected {Id : Type} (cfg : Linked.Verifier.Protocol Id) (e : Id) :
    Linked.Verifier.verify cfg ⟨e, ByteArray.empty⟩ = .done none := by
  have bad : Linked.compact (cfg.registry e) ByteArray.empty = none := rfl
  unfold Linked.Verifier.verify Linked.Verifier.parse
  rw [bad]
  rfl

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.proofInputs_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.empty_rejected
