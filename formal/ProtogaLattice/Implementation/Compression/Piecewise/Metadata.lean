import ProtogaLattice.Implementation.Compression.Piecewise.Inner

/-!
# Canonical create metadata for the piecewise envelope

The metadata comprises a 32-element unsigned byte array, the definite UTF-8 text `create`,
four unsigned arguments, and output tuples with method hashes. The Rust tuple decoder requires
a definite output pair. Its vectors and fixed arrays also accept indefinite CBOR forms. Unknown
envelope fields remain under the supplied skip interface.
Contract storage and the meaning of the public output values are external to this decoder.
-/

namespace ProtogaLattice.Exec.IVC.PieceMetadata

open PieceWire RunWire PieceInner

structure Output where
  utxo : UInt32
  methods : List (List UInt32)
  deriving DecidableEq

structure Metadata where
  contract : List UInt8
  arguments : List UInt64
  outputs : List Output
  deriving DecidableEq

/-- The canonical create route is the only accepted script text. -/
def readCreate : Decoder Unit
  | [] => none
  | b :: bs => do
    if 96 ≤ b.toNat ∧ b.toNat < 124 then
      let (len, rest) ← readArg (b.toNat - 96) bs
      if len = 6 ∧ rest.take len = [99, 114, 101, 97, 116, 101] then
        some ((), rest.drop len)
      else none
    else none

/-- `SubmittedProof.outputs` uses minicbor's `(u32, Vec<[u32; 8]>)` tuple decoder. -/
def readOutput : Decoder Output := fun bs => do
  let (len, bs) ← readArray bs
  if len ≠ .definite 2 then none else do
    let (utxo, bs) ← readU32 bs
    let (methods, bs) ← readVec (readFixed 8 readU32) bs
    pure (⟨utxo, methods.map List.ofFn⟩, bs)

theorem readOutput_fields (bs rest : Bytes) (output : Output)
    (h : readOutput bs = some (output, rest)) :
    ∃ b0 b1 methods,
      readArray bs = some (.definite 2, b0) ∧ readU32 b0 = some (output.utxo, b1) ∧
      readVec (readFixed 8 readU32) b1 = some (methods, rest) ∧
      output.methods = methods.map List.ofFn := by
  unfold readOutput at h
  obtain ⟨⟨len, b0⟩, header, h⟩ := Option.bind_eq_some_iff.mp h
  by_cases pair : len = .definite 2
  · subst len
    simp only [ne_eq, not_true_eq_false, ite_false] at h
    obtain ⟨⟨utxo, b1⟩, idRead, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨⟨methods, b2⟩, methodsRead, h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    exact ⟨b0, b1, methods, header, idRead, methodsRead, rfl⟩
  · simp [pair] at h

theorem readOutput_method_widths (bs rest : Bytes) (output : Output)
    (h : readOutput bs = some (output, rest)) : ∀ method ∈ output.methods, method.length = 8 := by
  obtain ⟨_, _, methods, _, _, _, hm⟩ := readOutput_fields bs rest output h
  rw [hm]
  intro method hmem
  obtain ⟨f, _, rfl⟩ := List.mem_map.mp hmem
  simp

def readMetadata : Decoder Metadata := fun bs => do
  let (contract, bs) ← readFixed 32 readU8 bs
  let (_, bs) ← readCreate bs
  let (arguments, bs) ← readFixed 4 readU64 bs
  let (outputs, bs) ← readVec readOutput bs
  pure (⟨List.ofFn contract, List.ofFn arguments, outputs⟩, bs)

set_option maxHeartbeats 1000000 in
/-- Metadata fields occur in the ledger's declared order, ending at the proof field. -/
theorem readMetadata_fields (bs rest : Bytes) (metadata : Metadata)
    (h : readMetadata bs = some (metadata, rest)) :
    ∃ contract arguments b1 b2 b3,
      readFixed 32 readU8 bs = some (contract, b1) ∧ metadata.contract = List.ofFn contract ∧
      readCreate b1 = some ((), b2) ∧ readFixed 4 readU64 b2 = some (arguments, b3) ∧
      metadata.arguments = List.ofFn arguments ∧ readVec readOutput b3 = some (metadata.outputs, rest) := by
  unfold readMetadata at h
  cases h0 : readFixed 32 readU8 bs with
  | none => simp [h0] at h
  | some p0 =>
    rcases p0 with ⟨contract, b1⟩
    cases h1 : readCreate b1 with
    | none => simp [h0, h1] at h
    | some p1 =>
      rcases p1 with ⟨⟨⟩, b2⟩
      cases h2 : readFixed 4 readU64 b2 with
      | none => simp [h0, h1, h2] at h
      | some p2 =>
        rcases p2 with ⟨arguments, b3⟩
        cases h3 : readVec readOutput b3 with
        | none => simp [h0, h1, h2, h3] at h
        | some p3 =>
          rcases p3 with ⟨outputs, b4⟩
          simp [h0, h1, h2, h3] at h
          rcases h with ⟨rfl, rfl⟩
          refine ⟨contract, arguments, b1, b2, b3, ?_, ?_, ?_, ?_, ?_, ?_⟩
          all_goals first | rfl | assumption

def createCodec (q : ℕ) (skip : Skip) : Interfaces Metadata (InnerProof q) :=
  codec q readMetadata skip

/-- A decoded envelope is accepted only if its four metadata fields match the expected values. -/
structure ExpectedEnvelope (q : ℕ) (skip : Skip) (expected : Metadata) (bs : Bytes) where
  envelope : Envelope Metadata (InnerProof q) (createCodec q skip) q
  decoded : decodeEnvelope (createCodec q skip) q bs = some envelope
  equalExpected : envelope.ledger = expected

def decodeExpected (q : ℕ) (skip : Skip) (expected : Metadata) (bs : Bytes) :
    Option (ExpectedEnvelope q skip expected bs) := by
  exact match h : decodeEnvelope (createCodec q skip) q bs with
    | none => none
    | some env => if he : env.ledger = expected then some ⟨env, h, he⟩ else none

/-- An expected-metadata acceptance consumes the entire supplied envelope. -/
theorem expected_consumes {q : ℕ} {skip : Skip} {expected : Metadata} {bs : Bytes}
    (e : ExpectedEnvelope q skip expected bs) :
    ∃ outer b0 b1 piece b2 b3 b4 b5 b6,
      readArray bs = some (outer, b0) ∧ readMetadata b0 = some (expected, b1) ∧
      readArray b1 = some (piece, b2) ∧ readUInt b2 = some (2, b3) ∧
      readInner q skip b3 = some (e.envelope.inner, b4) ∧
      readMidpoints q b4 = some ((e.envelope.midpoint0, e.envelope.midpoint1), b5) ∧
      finishArray skip piece 3 b5 = some b6 ∧ finishArray skip outer 5 b6 = some [] := by
  have h := decodeEnvelope_consumes (createCodec q skip) q bs e.envelope e.decoded
  simpa [createCodec, codec, proofInterfaces, e.equalExpected] using h


/-- Expected contract and argument widths follow from the actual byte decoders. -/
theorem expected_widths {q : ℕ} {skip : Skip} {expected : Metadata} {bs : Bytes}
    (e : ExpectedEnvelope q skip expected bs) : expected.contract.length = 32 ∧ expected.arguments.length = 4 := by
  obtain ⟨_, b0, b1, _, _, _, _, _, _, _, hm, _, _, _, _, _, _⟩ := expected_consumes e
  obtain ⟨contract, arguments, _, _, _, _, hc, _, _, ha, _⟩ := readMetadata_fields b0 b1 expected hm
  rw [hc, ha]
  simp


/-- When the verifier accepts, its expected metadata is the concrete byte-decoded metadata. -/
theorem verified_expected_metadata {Key : Type} {q : ℕ} {skip : Skip} {expected : Metadata} {bs : Bytes}
    {ctx : Context Metadata Key q} (v : VerifiedBytes (createCodec q skip) ctx bs)
    (he : v.envelope.ledger = expected) :
    (∃ outer b0 b1, readArray bs = some (outer, b0) ∧ readMetadata b0 = some (expected, b1)) ∧
      ctx.verifyJoint v.checked.statements v.envelope.inner.joint = true := by
  let e : ExpectedEnvelope q skip expected bs := ⟨v.envelope, v.fromBytes, he⟩
  obtain ⟨outer, b0, b1, _, _, _, _, _, _, h0, h1, _⟩ := expected_consumes e
  exact ⟨⟨outer, b0, b1, h0, h1⟩, v.jointAccepted⟩

end ProtogaLattice.Exec.IVC.PieceMetadata
