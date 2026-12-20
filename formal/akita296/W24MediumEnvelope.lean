import W24CreateWire
import ProtogaLattice.Implementation.Compression.Piecewise.CarryMetadata

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium

open Exec.IVC.PieceMetadata (Metadata readMetadata)
open Exec.IVC.CarryMetadata (decodeExpected expected_consumes)
open Exec.IVC.PieceWire (Header InnerProof readArray readUInt readMidpoints finishArray)
open Exec.IVC.PieceInner (readVec readFixed readU32 readHeader readByteString)
open Exec.IVC.CarryInner (readClaim readInner_fields readInnerRaw_fields)
open Exec.Memory (fieldModulus)

structure Packet extends Submission where
  midpoints : Fin 2 → Root

def metadata (l : Ledger) : Metadata where
  contract := List.ofFn l.contract
  arguments := List.ofFn fun i => (l.tx.arguments i).val.toUInt64
  outputs := [⟨0, l.tx.methods.map List.ofFn⟩]

def Registered (l : Ledger) (proof : InnerProof fieldModulus) : Prop :=
  proof.headers = [l.headers 0, l.headers 1] ∧
  (l.headers 0).coroutine = 2 ∧ (l.headers 1).coroutine = 1 ∧
  (l.headers 0).profile = 2 ∧ (l.headers 1).profile = 2 ∧
  proof.methods = l.methods

private instance : DecidableEq (Header fieldModulus) := by
  rintro ⟨_, _, _, _⟩ ⟨_, _, _, _⟩
  simp only [Header.mk.injEq]
  infer_instance

private instance (l : Ledger) (proof : InnerProof fieldModulus) :
    Decidable (Registered l proof) := by
  unfold Registered
  infer_instance

/-- Decode a registered Medium create. The caller must verify the claims, links and joint proof. -/
def decode (l : Ledger) (raw : ByteArray) : Option Packet := do
  let e ← decodeExpected fieldModulus (fun _ => none) (metadata l) raw.data.toList
  if Registered l e.envelope.inner then
    match e.envelope.inner.runs with
    | [c, u, i] => some ⟨⟨![c, u, i], ⟨e.envelope.inner.joint.toArray⟩⟩,
        ![e.envelope.midpoint0, e.envelope.midpoint1]⟩
    | _ => none
  else none

def Parsed (l : Ledger) (raw : ByteArray) (p : Packet) : Prop :=
  ∃ e, decodeExpected fieldModulus (fun _ => none) (metadata l) raw.data.toList = some e ∧
    Registered l e.envelope.inner ∧
    e.envelope.inner.runs = [p.claims 0, p.claims 1, p.claims 2] ∧
    p.joint = ⟨e.envelope.inner.joint.toArray⟩ ∧
    p.midpoints = ![e.envelope.midpoint0, e.envelope.midpoint1]

theorem decode_iff (l : Ledger) (raw : ByteArray) (p : Packet) :
    decode l raw = some p ↔ Parsed l raw p := by
  rcases p with ⟨⟨claims, joint⟩, midpoints⟩
  simp only [decode, Parsed, Option.bind_eq_bind, Option.bind_eq_some_iff]
  apply exists_congr
  intro e
  apply and_congr_right
  intro _
  by_cases h : Registered l e.envelope.inner
  · rw [ite_eq_left h, and_iff_right h]
    split
    · rename_i runs
      simp [runs, funext_iff, Fin.forall_fin_succ, eq_comm, and_assoc]
    · rename_i miss
      simp [show e.envelope.inner.runs ≠ [claims 0, claims 1, claims 2] from miss _ _ _]
  · simp [h]

theorem Parsed.consumes {l : Ledger} {raw : ByteArray} {p : Packet} (h : Parsed l raw p) :
    ∃ outer piece inner b0 b1 b2 b3 b4 b5 b6 i0 i1 i2 i3 i4 i5,
      readArray raw.data.toList = some (outer, b0) ∧
      readMetadata b0 = some (metadata l, b1) ∧
      readArray b1 = some (piece, b2) ∧ readUInt b2 = some (1, b3) ∧
      readArray b3 = some (inner, i0) ∧
      readVec (readHeader fieldModulus (fun _ => none)) i0 =
        some ([l.headers 0, l.headers 1], i1) ∧
      readVec (readFixed 8 readU32) i1 = some (l.methods, i2) ∧
      readVec (readClaim fieldModulus (fun _ => none)) i2 =
        some ([p.claims 0, p.claims 1, p.claims 2], i3) ∧
      readByteString i3 = some (p.joint.data.toList, i4) ∧
      readVec readByteString i4 = some ([], i5) ∧
      finishArray (fun _ => none) inner 5 i5 = some b4 ∧
      readMidpoints fieldModulus b4 = some ((p.midpoints 0, p.midpoints 1), b5) ∧
      finishArray (fun _ => none) piece 3 b5 = some b6 ∧
      finishArray (fun _ => none) outer 5 b6 = some [] := by
  obtain ⟨e, _, ⟨headers, _, _, _, _, methods⟩, runs, joint, midpoints⟩ := h
  obtain ⟨outer, b0, b1, piece, b2, b3, b4, b5, b6, ho, hm, hp, hv, hi, hd, hf, he⟩ :=
    expected_consumes e
  obtain ⟨inner, i0, i1, i2, i3, i4, i5, ha, hh, ht, hr, hj, hs, hn⟩ :=
    readInnerRaw_fields _ _ _ _ _ (readInner_fields _ _ _ _ _ hi).2.2
  have empty : e.envelope.inner.standalone = [] :=
    Exec.IVC.PieceWire.Envelope.noStandaloneProofs e.envelope
  rw [headers] at hh
  rw [methods] at ht
  rw [runs] at hr
  rw [empty] at hs
  refine ⟨outer, piece, inner, b0, b1, b2, b3, b4, b5, b6, i0, i1, i2, i3, i4, i5,
    ho, hm, hp, hv, ha, hh, ht, hr, ?_, hs, hn, ?_, hf, he⟩
  · simpa [joint] using hj
  · rw [midpoints]
    exact hd

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium
