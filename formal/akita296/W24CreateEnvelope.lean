import W24CreateWire

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire

open Exec.IVC.PieceWire (Bytes Header InnerProof fixedArrayStart fixedArrayEnd readDigest)
open Exec.IVC.PieceInner (Decoder readFixed readU8 readU32 readVec)
open Exec.IVC.CarryInner (readInner)
open Exec.Memory (fieldModulus)

def readOutput : Decoder (UInt32 × List Method) := fun bs => do
  let (indef, bs) ← fixedArrayStart 2 bs
  let (index, bs) ← readU32 bs
  let (methods, bs) ← readVec (readFixed 8 readU32) bs
  let bs ← fixedArrayEnd indef bs
  pure ((index, methods), bs)

structure CreateEnvelope where
  contract : Fin 32 → UInt8
  arguments : Root
  outputs : List (UInt32 × List Method)
  proof : InnerProof fieldModulus

/-- Read Starstream's `SubmittedProof<EncodedPglProof>` with literal CBOR text `create`,
no automatic shape or extensions, and no trailing bytes. -/
def readEnvelope (bs : ByteArray) : Option CreateEnvelope := do
  let (indef, bs) ← fixedArrayStart 5 bs.data.toList
  let (contract, bs) ← readFixed 32 readU8 bs
  let script := 0x66 :: "create".toUTF8.data.toList
  guard (bs.take script.length = script)
  let (arguments, bs) ← readDigest fieldModulus (bs.drop script.length)
  let (outputs, bs) ← readVec readOutput bs
  let (proof, bs) ← readInner fieldModulus (fun _ => none) bs
  let rest ← fixedArrayEnd indef bs
  guard (rest = [])
  pure ⟨contract, arguments, outputs, proof⟩

def Registered (l : Ledger) (e : CreateEnvelope) : Prop :=
  e.contract = l.contract ∧ e.arguments = l.tx.arguments ∧
  e.outputs = [(0, l.tx.methods)] ∧
  e.proof.headers = [l.headers 0, l.headers 1] ∧
  (l.headers 0).coroutine = 2 ∧ (l.headers 1).coroutine = 1 ∧
  (l.headers 0).profile = 1 ∧ (l.headers 1).profile = 1 ∧
  e.proof.methods = l.methods ∧ e.proof.standalone = []

private instance : DecidableEq (Header fieldModulus) := by
  rintro ⟨_, _, _, _⟩ ⟨_, _, _, _⟩
  simp only [Header.mk.injEq]
  infer_instance

private instance (l : Ledger) (e : CreateEnvelope) : Decidable (Registered l e) := by
  unfold Registered
  infer_instance

/-- Decode only the registered Small create. The caller must verify the claims and joint proof. -/
def decode (l : Ledger) (bs : ByteArray) : Option Submission := do
  let e ← readEnvelope bs
  if Registered l e then
    match e.proof.runs with
    | [c, u, i] => some ⟨![c, u, i], ⟨e.proof.joint.toArray⟩⟩
    | _ => none
  else none

def Parsed (l : Ledger) (bs : ByteArray) (packet : Submission) : Prop :=
  ∃ e, readEnvelope bs = some e ∧ Registered l e ∧
    e.proof.runs = [packet.claims 0, packet.claims 1, packet.claims 2] ∧
    packet.joint = ⟨e.proof.joint.toArray⟩

theorem decode_some_iff (l : Ledger) (bs : ByteArray) (packet : Submission) :
    decode l bs = some packet ↔ Parsed l bs packet := by
  rcases packet with ⟨claims, joint⟩
  simp only [decode, Parsed, Option.bind_eq_bind, Option.bind_eq_some_iff]
  apply exists_congr
  intro e
  apply and_congr_right
  intro _
  by_cases h : Registered l e
  · rw [ite_eq_left h, and_iff_right h]
    split
    · rename_i runs
      simp [runs, funext_iff, Fin.forall_fin_succ, eq_comm]
    · rename_i miss
      simp [show e.proof.runs ≠ [claims 0, claims 1, claims 2] from miss _ _ _]
  · simp [h]

end ProtogaLattice.Akita.Fresh24.Transaction.Wire
