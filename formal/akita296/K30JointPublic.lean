import K30JointPacket
import K30TerminalShape

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Joint.Public

open Exec Exec.IVC Exec.IVC.Lane
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
local notation "E" => Fq2 Memory.fieldModulus 2

noncomputable section

abbrev Body (bytes : ℕ) := Fin bytes → UInt8

variable (d : Deployment) {bytes : ℕ}

abbrev Proof (bytes : ℕ) := Submission d (Body bytes)
abbrev Oracle (bytes : ℕ) := Joint.Key d (Body bytes) → Packet.Word E
abbrev Prover (bytes : ℕ) := Joint.Prover d (Body bytes)
abbrev Family (bytes : ℕ) (Tape : Type) := Joint.Family d (Body bytes) Tape

def read (w : ℕ → Word d (Body bytes)) (i : Fin 2049) :=
  ((w i).opening, (w i).body)

theorem readback (proof : Proof d bytes) : read d (stream d proof) = proof.data := by
  funext i
  simp only [read, stream, dite_eq_left i.isLt]

theorem stream_iff (p q : Proof d bytes) :
    stream d p = stream d q ↔ signals d p.state = signals d q.state ∧ p.data = q.data := by
  constructor
  · intro same
    refine ⟨congrArg Envelope.state (congrFun same 0), ?_⟩
    rw [← readback d p, ← readback d q, same]
  · rintro ⟨h, e⟩
    funext k
    simp only [stream, h, e]

theorem finite (bytes : ℕ) : Finite (Proof d bytes) :=
  Finite.of_injective (fun p => (p.state, p.data)) (by
    rintro ⟨a, x⟩ ⟨b, y⟩ h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj h
    rfl)

def verify (parse : Reader (Body bytes)) (s : Supply) (proof : Proof d bytes)
    (oracle : Oracle d bytes) : Prop :=
  proof.state.Pre ∧ (∀ c, (proof.state.names c).stateLink) ∧
    (packet d parse s).Accepted s (stream d proof) oracle

theorem accepted_iff (parse : Reader (Body bytes)) (s : Supply) (p : Prover d bytes)
    (t : Coins d (Body bytes)) :
    Joint.Accepted d parse s p t ↔ verify d parse s (p.run t.1) t.1 := Iff.rfl

end
end ProtogaLattice.Akita.K30.Joint.Public

#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.readback
#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.stream_iff
#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.finite
#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.accepted_iff
