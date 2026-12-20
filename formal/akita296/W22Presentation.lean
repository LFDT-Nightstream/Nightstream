import W22Admission
import W22Signals
import W22Finite
import W22Packet

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1800000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.W22.Public

open NightstreamFPrime.Spec (fieldModulus)
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
open Exec Exec.IVC Exec.IVC.Lane.JointHistory
open Fresh24.Transaction
open K30 (retries queries)
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Memory.fieldModulus 2

noncomputable section

variable (r : Early.Registered) (h : Early.Shape (Early.describe r))

def words (o : Output r) (u : Input r) : Early.Signals r :=
  fun c => (header r o u c).state

theorem describe (o : Output r) (u : Input r) :
    Early.ofSignals r (words r o u) = Early.describe (register r o u) := by
  rw [← Early.ofSignals_signals]
  rfl

abbrev Body (bytes : ℕ) := Fin bytes → UInt8
abbrev Payload := (g : Fin 1) → (root.shape g).Payload

structure Slot (bytes : ℕ) where
  commitment : Payload
  point : Fin 22 → E
  value : E
  data : Data E
  body : Body bytes

instance {bytes : ℕ} : Finite (Slot bytes) :=
  Finite.of_injective (fun x => (x.commitment, x.point, x.value, x.data, x.body)) (by
    intro x y h
    cases x
    cases y
    simp_all)

abbrev Wire (bytes : ℕ) := Early.Signals r × Slot bytes

structure Proof (bytes : ℕ) where
  output : Output r
  input : Input r
  data : Fin 508 → Slot bytes

variable {bytes : ℕ} (parse : Reader (Body bytes))

def stream (proof : Proof r bytes) (k : ℕ) : Wire r bytes :=
  let i : Fin 508 := if ok : k < 508 then ⟨k, ok⟩ else 0
  (words r proof.output proof.input, proof.data i)

theorem readback (proof : Proof r bytes) (i : Fin 508) :
    (stream r proof i).2 = proof.data i := by
  simp only [stream, dite_eq_left i.isLt]

def format : Format (Wire r bytes) where
  read := {
    message := fun M _ a idx => parse.message M a.2.body idx
    nonce := fun a => parse.nonce a.2.body
  }
  registered w := Early.ofSignals r w.1
  shape w := (Early.shape_ofSignals r w.1).mpr h
  data w := w.2.data
  payload w := w.2.commitment
  value w _ := w.2.value
  point w _ := List.ofFn w.2.point

theorem registration (proof : Proof r bytes) :
    (format r h parse).registered (stream r proof 0) =
      Early.describe (register r proof.output proof.input) :=
  describe r proof.output proof.input

end
end ProtogaLattice.Akita.W22.Public

#audit_axioms ProtogaLattice.Akita.W22.Public.describe
#audit_axioms ProtogaLattice.Akita.W22.Public.readback
#audit_axioms ProtogaLattice.Akita.W22.Public.registration
