import K30JointShape
import K30Presentation

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Joint.Public

open Exec Exec.IVC Exec.IVC.Lane
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader Address Prefix transcript)
open Fresh24.Transaction
open Protocols.Memory.Unified (image)
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
local notation "E" => Fq2 Memory.fieldModulus 2

noncomputable section

variable (d : Deployment) {bytes : ℕ}

abbrev Outputs := ∀ c, (d.run c).Output

def endpoints (o : Outputs d) : Endpoints :=
  ⟨fun c => List.ofFn (d.run c).initial, fun c => List.ofFn (o c).final⟩

def initialDigest (c : Fin 3) :=
  let r := d.run c
  Memory.Joint.boundary r.geometry r.program.inputWidth (r.initial, image r.geometry r.memory)

def finalDigest (o : Outputs d) (c : Fin 3) :=
  let r := d.run c
  Memory.Joint.boundary r.geometry r.program.inputWidth ((o c).final, fun i => (r.values (o c) i).val)

def present (o : Outputs d) (running : ∀ c, (d.lane c).types.Running)
    (fresh : ∀ c, (d.lane c).types.Fresh)
    (data : Fin 2049 → Readers.Message d.row E × Body bytes) : Proof d bytes where
  state := {
    steps := fun c => UInt32.ofNatLT (d.steps c) (lt_of_le_of_lt (d.legal c).2 (by decide))
    output := o
    header := fun c => ⟨initialDigest d c, finalDigest d o c, running c, fresh c⟩
  }
  data := data

variable (o : Outputs d) (running : ∀ c, (d.lane c).types.Running)
  (fresh : ∀ c, (d.lane c).types.Fresh)
  (data : Fin 2049 → Readers.Message d.row E × Body bytes)
  (parse : Reader (Body bytes)) (s : Supply) (p : Proof d bytes) (oracle : Oracle d bytes)

theorem pre_present :
    (present d o running fresh data).state.Pre ↔ check d.tx (endpoints d o) = true :=
  and_iff_right (fun _ => ⟨rfl, rfl, rfl⟩)

theorem verify_present (checked : check d.tx (endpoints d o) = true) :
    let proof := present d o running fresh data
    verify d parse s proof oracle ↔ (∀ c, (proof.state.names c).stateLink) ∧
      (packet d parse s).Accepted s (stream d proof) oracle :=
  and_iff_right ((pre_present d o running fresh data).mpr checked)

theorem reject_steps (c : Fin 3) (wrong : (p.state.steps c).toNat ≠ d.steps c) :
    ¬ verify d parse s p oracle :=
  fun accepted => wrong (accepted.1.1 c).1

theorem reject_initial (c : Fin 3) (wrong : (p.state.header c).initial ≠ initialDigest d c) :
    ¬ verify d parse s p oracle :=
  fun accepted => wrong (accepted.1.1 c).2.1

theorem reject_final (c : Fin 3) (wrong : (p.state.header c).final ≠ finalDigest d p.state.output c) :
    ¬ verify d parse s p oracle :=
  fun accepted => wrong (accepted.1.1 c).2.2

theorem reject_endpoints (wrong : check d.tx p.state.endpoints = false) :
    ¬ verify d parse s p oracle :=
  fun accepted => Bool.noConfusion (wrong.symm.trans accepted.1.2)

theorem reject_transaction {roots : Roots} {io : Root}
    (boundary : Boundary p.state.endpoints roots io) (wrong : io ≠ commitment d.tx roots) :
    ¬ verify d parse s p oracle :=
  fun accepted => wrong ((check_at_boundary boundary).mp accepted.1.2)

def challengeAddress (k : ℕ) :=
  ((transcript maxStages ((packet d parse s).Accept s)).path (stream d p) oracle k).address

theorem address_ne (q : Proof d bytes) (other : Oracle d bytes) (k l : ℕ)
    (changed : signals d p.state ≠ signals d q.state) :
    challengeAddress d parse s p oracle k ≠ challengeAddress d parse s q other l := by
  intro same
  have first := congrArg Address.first same
  simp only [challengeAddress, Prefix.address, K30.Public.path_first] at first
  exact changed (congrArg (·.state) first)

end
end ProtogaLattice.Akita.K30.Joint.Public

#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.pre_present
#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.verify_present
#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.reject_steps
#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.reject_initial
#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.reject_final
#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.reject_transaction
#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.address_ne
#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.reject_endpoints
