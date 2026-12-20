import ProtogaLattice.Implementation.Compression.Piecewise.CarryInner
import ProtogaLattice.Implementation.Compression.Piecewise.Metadata

/-! # Binding create metadata to the terminal carry -/

namespace ProtogaLattice.Exec.IVC.CarryMetadata

open PieceWire CarryInner
open PieceMetadata (Metadata readMetadata)

def createCodec (q : ℕ) (skip : Skip) : Interfaces Metadata (InnerProof q) :=
  codec q readMetadata skip

/-- A decoded envelope is accepted only if its four metadata fields match the expected values. -/
structure ExpectedEnvelope (q : ℕ) (skip : Skip) (expected : Metadata) (bs : Bytes) where
  envelope : Envelope Metadata (InnerProof q) (createCodec q skip) q
  decoded : decodeEnvelopeFor 1 (createCodec q skip) q bs = some envelope
  equalExpected : envelope.ledger = expected

def decodeExpected (q : ℕ) (skip : Skip) (expected : Metadata) (bs : Bytes) :
    Option (ExpectedEnvelope q skip expected bs) := by
  exact match h : decodeEnvelopeFor 1 (createCodec q skip) q bs with
    | none => none
    | some env => if he : env.ledger = expected then some ⟨env, h, he⟩ else none

/-- An expected-metadata acceptance consumes the entire supplied envelope. -/
theorem expected_consumes {q : ℕ} {skip : Skip} {expected : Metadata} {bs : Bytes}
    (e : ExpectedEnvelope q skip expected bs) :
    ∃ outer b0 b1 piece b2 b3 b4 b5 b6,
      readArray bs = some (outer, b0) ∧ readMetadata b0 = some (expected, b1) ∧
      readArray b1 = some (piece, b2) ∧ readUInt b2 = some (1, b3) ∧
      readInner q skip b3 = some (e.envelope.inner, b4) ∧
      readMidpoints q b4 = some ((e.envelope.midpoint0, e.envelope.midpoint1), b5) ∧
      finishArray skip piece 3 b5 = some b6 ∧ finishArray skip outer 5 b6 = some [] := by
  have h := decodeEnvelopeFor_consumes 1 (createCodec q skip) q bs e.envelope e.decoded
  simpa [createCodec, codec, proofInterfaces, e.equalExpected] using h

end ProtogaLattice.Exec.IVC.CarryMetadata
