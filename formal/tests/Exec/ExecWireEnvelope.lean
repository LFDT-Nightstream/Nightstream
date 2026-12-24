import ProtogaLattice.Proofs.IVC.WireEnvelopeCodecs
import tests.Meta.AxiomAudit

/-! # Process-boundary wire envelopes: the header, kind 3 and kind 13 -/

namespace ProtogaLattice.Tests.ExecWireEnvelope

open Exec.WireEnvelope

/-- The `PGL ‖ kind ‖ version` header reads back at every active kind and separates kinds,
versions and bodies. No header of a retired kind, kind 16 among them, decodes. The kind 3 and
kind 13 decoders accept exactly the canonical encodings: they reject another length, another kind
or version, and a word at or above `q`. -/
def WireEnvelopeCanonical : Prop :=
  (∀ (kind : Kind) (version : UInt8) (body : List UInt8), kind.takes version = true →
    decodeEnvelope (encodeEnvelope kind version body) = some (kind, version, body)) ∧
  (∀ (k₁ k₂ : Kind) (v₁ v₂ : UInt8) (b₁ b₂ : List UInt8),
    encodeEnvelope k₁ v₁ b₁ = encodeEnvelope k₂ v₂ b₂ → k₁ = k₂ ∧ v₁ = v₂ ∧ b₁ = b₂) ∧
  (∀ (m₀ m₁ m₂ v : UInt8) (body : List UInt8),
    decodeEnvelope (m₀ :: m₁ :: m₂ :: 16 :: v :: body) = none) ∧
  (∀ k ∈ Kind.retired, ∀ (m₀ m₁ m₂ v : UInt8) (body : List UInt8),
    decodeEnvelope (m₀ :: m₁ :: m₂ :: k :: v :: body) = none) ∧
  (∀ bs : List UInt8, bs.take 3 ≠ magic ∨ bs.length < 5 → decodeEnvelope bs = none) ∧
  (∀ (κ : ℕ) (bs : List UInt8) (cm : Commitment κ),
    decodeCommitment κ bs = some cm ↔ bs = encodeCommitment cm) ∧
  (∀ (κ : ℕ) (cm : Commitment κ), decodeCommitment κ (encodeCommitment cm) = some cm) ∧
  (∀ (κ : ℕ) (bs : List UInt8), bs.length ≠ κ * (8 * 64) + 5 → decodeCommitment κ bs = none) ∧
  (∀ (κ : ℕ) (found : Kind) (v : UInt8) (body : List UInt8),
    found ≠ Kind.commitment ∨ v ≠ 1 →
    decodeCommitment κ (encodeEnvelope found v body) = none) ∧
  (∀ (κ : ℕ) (body : List UInt8) (j : Fin κ) (i : Fin 64),
    Params.v1Modulus ≤ Exec.wordValue
      ((((body.drop (j.val * (8 * 64))).take (8 * 64)).drop (i.val * 8)).take 8) →
    decodeCommitment κ (encodeEnvelope Kind.commitment 1 body) = none) ∧
  (∀ (w κ proofLen : ℕ) (version : UInt8) (bs : List UInt8) (bundle : Bundle w κ proofLen),
    decodeLaneBundle w κ proofLen version bs = some bundle ↔
      bs = encodeLaneBundle version bundle) ∧
  (∀ (w κ proofLen : ℕ) (version : UInt8) (bundle : Bundle w κ proofLen),
    decodeLaneBundle w κ proofLen version (encodeLaneBundle version bundle) = some bundle) ∧
  (∀ (w κ proofLen : ℕ) (version : UInt8) (bs : List UInt8),
    bs.length ≠ w * 8 + (κ * (8 * 64) + proofLen) + 5 →
    decodeLaneBundle w κ proofLen version bs = none) ∧
  (∀ (w κ proofLen : ℕ) (version : UInt8) (found : Kind) (v : UInt8) (body : List UInt8),
    found ≠ Kind.laneBundle ∨ v ≠ version →
    decodeLaneBundle w κ proofLen version (encodeEnvelope found v body) = none) ∧
  (∀ (w κ proofLen : ℕ) (version : UInt8) (body : List UInt8) (i : Fin w),
    Params.v1Modulus ≤ Exec.wordValue (((body.take (w * 8)).drop (i.val * 8)).take 8) →
    decodeLaneBundle w κ proofLen version (encodeEnvelope Kind.laneBundle version body) = none) ∧
  ∀ (w κ proofLen : ℕ) (version : UInt8) (body : List UInt8) (j : Fin κ) (i : Fin 64),
    Params.v1Modulus ≤ Exec.wordValue
      ((((((body.drop (w * 8)).take (κ * (8 * 64))).drop (j.val * (8 * 64))).take (8 * 64)).drop
        (i.val * 8)).take 8) →
    decodeLaneBundle w κ proofLen version (encodeEnvelope Kind.laneBundle version body) = none

theorem wireEnvelopeCanonical : WireEnvelopeCanonical :=
  ⟨decodeEnvelope_encodeEnvelope,
    fun _ _ _ _ _ _ => envelope_disjoint_kinds,
    fun m₀ m₁ m₂ v body => decodeEnvelope_rejects_retired.1 16 (by decide) m₀ m₁ m₂ v body,
    decodeEnvelope_rejects_retired.1,
    fun bs bad => bad.elim (decodeEnvelope_rejects_retired.2.1 bs)
      (decodeEnvelope_rejects_retired.2.2 bs),
    decodeCommitment_exact,
    fun _ cm => decodeCommitment_encodeCommitment cm,
    fun κ _ wrong => decodeCommitment_wrong_length κ wrong,
    fun κ _ _ body wrong => decodeCommitment_wrong_header κ body wrong,
    fun κ _ j i big => decodeCommitment_noncanonical κ (commitmentBody_decode_eq_none j i big),
    decodeLaneBundle_exact,
    fun _ _ _ version bundle => decodeLaneBundle_encodeLaneBundle version bundle,
    fun w κ proofLen version _ wrong => decodeLaneBundle_wrong_length w κ proofLen version wrong,
    fun w κ proofLen version _ _ body wrong =>
      decodeLaneBundle_wrong_header w κ proofLen version body wrong,
    fun w κ proofLen version _ i big =>
      decodeLaneBundle_noncanonical_state w κ proofLen version (stateWords_decode_eq_none i big),
    fun w κ proofLen version _ j i big =>
      decodeLaneBundle_noncanonical_fresh w κ proofLen version
        (commitmentBody_decode_eq_none j i big)⟩

private def element (seed : ℕ) : RingElement :=
  Exec.RqC.ofFn fun i => Fin.ofNat _ (seed + 64 * i.val)

private def commitment : Commitment 2 := fun j => element (j.val + 1)

private def bundle : Bundle 2 2 8 :=
  (fun i => Fin.ofNat _ (i.val + 5), commitment, ⟨[255, 255, 255, 255, 255, 255, 255, 255], rfl⟩)

private def errorOf {α : Type} : Except FormatError α → Option FormatError
  | .error e => some e
  | .ok _ => none

private def modulusWord : List UInt8 := Exec.wordBytes 8 Params.v1Modulus

private def commitmentChecks : Bool :=
  let bs := encodeCommitment commitment
  let fails := fun (wire : List UInt8) (e : FormatError) =>
    errorOf (parseCommitment 2 wire) == some e
  bs.take 5 == [80, 71, 76, 3, 1] && bs.length == 2 * (8 * 64) + 5 &&
    (decodeCommitment 2 bs).any (encodeCommitment · == bs) &&
    fails [] .header && fails (bs.take 4) .header && fails (bs.set 0 81) .header &&
    fails (bs.set 3 13) .header && fails (bs.set 3 16) .header &&
    fails (bs.set 4 0) (.version 0) && fails (bs.set 4 2) (.version 2) &&
    fails (bs.take 5) .length && fails bs.dropLast .length && fails (bs ++ [0]) .length &&
    errorOf (parseCommitment 3 bs) == some FormatError.length &&
    fails (bs.take 5 ++ modulusWord ++ bs.drop 13) .nonCanonical &&
    fails (bs.take (bs.length - 8) ++ modulusWord) .nonCanonical

private def bundleChecks (v : UInt8) : Bool :=
  let bs := encodeLaneBundle v bundle
  let fails := fun (wire : List UInt8) (e : FormatError) =>
    errorOf (parseLaneBundle 2 2 8 v wire) == some e
  let state := bs.take 5 ++ modulusWord ++ bs.drop 13
  bs.take 5 == [80, 71, 76, 13, v] && bs.length == 2 * 8 + (2 * (8 * 64) + 8) + 5 &&
    (decodeLaneBundle 2 2 8 v bs).any (encodeLaneBundle v · == bs) &&
    fails (bs.set 0 81) .header && fails (bs.set 3 16) .header &&
    fails (encodeCommitment commitment) .header &&
    errorOf (parseCommitment 2 bs) == some FormatError.header &&
    fails (bs.set 4 3) (.version 3) && fails (bs.set 4 0) (.version 0) &&
    errorOf (parseLaneBundle 2 2 8 (3 - v) bs) == some (FormatError.version v) &&
    fails bs.dropLast .length && fails (bs ++ [0]) .length &&
    fails state .nonCanonical && fails state.dropLast .nonCanonical &&
    fails (bs.take 21 ++ modulusWord ++ bs.drop 29) .nonCanonical

#guard commitmentChecks
#guard bundleChecks 1
#guard bundleChecks 2

#guard Kind.retired.all fun b => (Kind.ofByte b).isNone
#guard (List.range 256).all fun n =>
  (Kind.ofByte (UInt8.ofNat n)).isSome == [3, 11, 12, 13, 14, 15, 17].contains n
#guard Kind.active.all fun kind =>
  decodeEnvelope (encodeEnvelope kind 1 [9]) == some (kind, 1, [9])
#guard Kind.retired.all fun k => (decodeEnvelope [80, 71, 76, k, 1]).isNone
#guard (decodeEnvelope [80, 71, 76, 3, 2]).isNone && (decodeEnvelope [80, 71, 76, 11, 4]).isSome &&
  (decodeEnvelope [80, 71, 76, 11, 5]).isNone && (decodeEnvelope [80, 71, 76, 13, 2]).isSome &&
  (decodeEnvelope [80, 71, 76, 13, 3]).isNone && (decodeEnvelope [80, 71, 76, 17, 2]).isSome

section CodecAlignment
open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.CompressedArgument

/-- All five modeled active readers (`LaneKey` kind 11, `Kind14File` kind 14, `Key28File` and
`CompressedPrefix` kind 15 version 1, and `DirectFile` kind 17) open with `WireEnvelope` headers,
decode and open at their own kind and version, and reject envelopes of other kinds/versions as well
as every retired kind (including retired kind 16). -/
def WireEnvelopeCodecAlignment : Prop :=
  (∀ protocol bounded,
    LaneKey.header protocol bounded =
      encodeEnvelope Kind.laneKey (LaneKey.version protocol bounded) []) ∧
  Kind14File.header = encodeEnvelope Kind.laneFinalProof 1 [] ∧
  Key28File.header = encodeEnvelope Kind.compressedFinalProof 1 [] ∧
  CompressedPrefix.header = encodeEnvelope Kind.compressedFinalProof 1 [] ∧
  DirectFile.header = encodeEnvelope Kind.factoredFreshProof 1 [] ∧
  (∀ protocol key,
    let bounded := decide (key.opBound ≠ 128)
    let body := LaneKey.profile.encode (key.kappa, key.ncB, key.maxFolds) ++
      ((if bounded then LaneKey.u64.encode key.opBound else []) ++
        LaneKey.payload.encode (key.ell1, key.ellz, key.summary, key.pp))
    decodeEnvelope (LaneKey.encode protocol key) =
      some (Kind.laneKey, LaneKey.version protocol bounded, body) ∧
    openEnvelope Kind.laneKey (LaneKey.version protocol bounded) (LaneKey.encode protocol key) =
      Except.ok body) ∧
  (∀ {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
      (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (hq : q ≤ 2^64) (live : Fin (2^ℓ₁ + 1))
      (p : Kind14File.Proof X),
    let body := (Kind14File.body X hq live).encode (Kind14File.fields X live p)
    decodeEnvelope (Kind14File.encode X hq live p) = some (Kind.laneFinalProof, 1, body) ∧
    openEnvelope Kind.laneFinalProof 1 (Kind14File.encode X hq live p) = Except.ok body) ∧
  (∀ {k : ℕ} {st : Fin k → Key28File.Statement} (f : Key28File.File st),
    let body := (Key28File.codec st).encode f
    decodeEnvelope (Key28File.encode f) = some (Kind.compressedFinalProof, 1, body) ∧
    openEnvelope Kind.compressedFinalProof 1 (Key28File.encode f) = Except.ok body) ∧
  (∀ {k : ℕ} (steps : Fin k → ℕ) (ps : Fin k → CompressedPrefix.Part) (tail : Bytes),
    let body := CompressedPrefix.bytes k steps ps ++ tail
    decodeEnvelope (CompressedPrefix.header ++ CompressedPrefix.bytes k steps ps ++ tail) =
      some (Kind.compressedFinalProof, 1, body) ∧
    openEnvelope Kind.compressedFinalProof 1
      (CompressedPrefix.header ++ CompressedPrefix.bytes k steps ps ++ tail) = Except.ok body) ∧
  (∀ {k : ℕ} {p : DirectFile.Profile} {valid : Bytes → Bool} (f : DirectFile.File k p valid),
    let body := (DirectFile.codec k p valid).encode f
    decodeEnvelope (DirectFile.header ++ body) = some (Kind.factoredFreshProof, 1, body) ∧
    openEnvelope Kind.factoredFreshProof 1 (DirectFile.header ++ body) = Except.ok body) ∧
  (∀ {kind : Kind} {v : UInt8} (body : Bytes),
    (kind ≠ Kind.laneKey → ∀ protocol, LaneKey.decode protocol (encodeEnvelope kind v body) = none) ∧
    (kind ≠ Kind.laneFinalProof ∨ v ≠ 1 →
      ∀ {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
        (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (hq : q ≤ 2^64) (live : Fin (2^ℓ₁ + 1)),
        Kind14File.read X hq live (encodeEnvelope kind v body) = none) ∧
    (kind ≠ Kind.compressedFinalProof ∨ v ≠ 1 →
      (∀ {k : ℕ} (st : Fin k → Key28File.Statement) (key : Key28File.Key) (vkBytes : Bytes)
        (ranks : Fin k → ℕ) (pp : Fin k → Key28File.State),
        Key28File.read st key vkBytes ranks pp (encodeEnvelope kind v body) = none) ∧
      (∀ {k : ℕ} (steps : Fin k → ℕ),
        CompressedPrefix.read steps (encodeEnvelope kind v body) = none)) ∧
    (kind ≠ Kind.factoredFreshProof ∨ v ≠ 1 →
      ∀ {k : ℕ} (p : DirectFile.Profile) (valid : Bytes → Bool)
        (st : Fin k → CompressedPrefix.Statement),
        DirectFile.read p valid st (encodeEnvelope kind v body) = none)) ∧
  (∀ b ∈ Kind.retired, ∀ (v : UInt8) (body : Bytes),
    (∀ protocol, LaneKey.decode protocol (80 :: 71 :: 76 :: b :: v :: body) = none) ∧
    (∀ {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
      (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (hq : q ≤ 2^64) (live : Fin (2^ℓ₁ + 1)),
      Kind14File.read X hq live (80 :: 71 :: 76 :: b :: v :: body) = none) ∧
    (∀ {k : ℕ} (st : Fin k → Key28File.Statement) (key : Key28File.Key) (vkBytes : Bytes)
      (ranks : Fin k → ℕ) (pp : Fin k → Key28File.State),
      Key28File.read st key vkBytes ranks pp (80 :: 71 :: 76 :: b :: v :: body) = none) ∧
    (∀ {k : ℕ} (steps : Fin k → ℕ),
      CompressedPrefix.read steps (80 :: 71 :: 76 :: b :: v :: body) = none) ∧
    (∀ {k : ℕ} (p : DirectFile.Profile) (valid : Bytes → Bool)
      (st : Fin k → CompressedPrefix.Statement),
      DirectFile.read p valid st (80 :: 71 :: 76 :: b :: v :: body) = none))

theorem wireEnvelopeCodecAlignment : WireEnvelopeCodecAlignment := by
  refine ⟨laneKey_header, kind14_header, key28_header, compressedPrefix_header, directFile_header,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro protocol key
    exact ⟨decodeEnvelope_laneKey_encode protocol key, openEnvelope_laneKey_encode protocol key⟩
  · intro q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t _ X hq live p
    exact ⟨decodeEnvelope_kind14_encode X hq live p, openEnvelope_kind14_encode X hq live p⟩
  · intro k st f
    exact ⟨decodeEnvelope_key28_encode f, openEnvelope_key28_encode f⟩
  · intro k steps ps tail
    exact ⟨decodeEnvelope_compressedPrefix_encode steps ps tail,
      openEnvelope_compressedPrefix_encode steps ps tail⟩
  · intro k p valid f
    exact ⟨decodeEnvelope_directFile_encode f, openEnvelope_directFile_encode f⟩
  · intro kind v body
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro wrong protocol
      exact laneKey_decode_rejects_envelope_of_ne protocol body wrong
    · intro wrong q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t _ X hq live
      exact kind14_read_rejects_envelope_of_ne X hq live body wrong
    · intro wrong
      exact ⟨fun st key vkBytes ranks pp =>
          key28_read_rejects_envelope_of_ne st key vkBytes ranks pp body wrong,
        fun steps => compressedPrefix_read_rejects_envelope_of_ne steps body wrong⟩
    · intro wrong k p valid st
      exact directFile_read_rejects_envelope_of_ne p valid st body wrong
  · intro b ret v body
    exact active_codecs_reject_retired ret v body

end CodecAlignment

end ProtogaLattice.Tests.ExecWireEnvelope

#audit_axioms ProtogaLattice.Exec.WireEnvelope.kind14_header
#audit_axioms ProtogaLattice.Exec.WireEnvelope.key28_header
#audit_axioms ProtogaLattice.Exec.WireEnvelope.compressedPrefix_header
#audit_axioms ProtogaLattice.Exec.WireEnvelope.directFile_header
#audit_axioms ProtogaLattice.Exec.WireEnvelope.active_codec_versions_taken
#audit_axioms ProtogaLattice.Exec.WireEnvelope.encodeEnvelope_append_nil
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeEnvelope_laneKey_encode
#audit_axioms ProtogaLattice.Exec.WireEnvelope.openEnvelope_laneKey_encode
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeEnvelope_kind14_encode
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeEnvelope_key28_encode
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeEnvelope_compressedPrefix_encode
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeEnvelope_directFile_encode
#audit_axioms ProtogaLattice.Exec.WireEnvelope.openEnvelope_kind14_encode
#audit_axioms ProtogaLattice.Exec.WireEnvelope.openEnvelope_key28_encode
#audit_axioms ProtogaLattice.Exec.WireEnvelope.openEnvelope_compressedPrefix_encode
#audit_axioms ProtogaLattice.Exec.WireEnvelope.openEnvelope_directFile_encode
#audit_axioms ProtogaLattice.Exec.WireEnvelope.header5_ne
#audit_axioms ProtogaLattice.Exec.WireEnvelope.key28_read_rejects_other_header
#audit_axioms ProtogaLattice.Exec.WireEnvelope.key28_read_rejects_envelope_of_ne
#audit_axioms ProtogaLattice.Exec.WireEnvelope.kind14_read_rejects_other_header
#audit_axioms ProtogaLattice.Exec.WireEnvelope.kind14_read_rejects_envelope_of_ne
#audit_axioms ProtogaLattice.Exec.WireEnvelope.directFile_read_rejects_other_header
#audit_axioms ProtogaLattice.Exec.WireEnvelope.directFile_read_rejects_envelope_of_ne
#audit_axioms ProtogaLattice.Exec.WireEnvelope.compressedPrefix_read_rejects_other_header
#audit_axioms ProtogaLattice.Exec.WireEnvelope.compressedPrefix_read_rejects_envelope_of_ne
#audit_axioms ProtogaLattice.Exec.WireEnvelope.laneKey_decode_rejects_other_kind
#audit_axioms ProtogaLattice.Exec.WireEnvelope.laneKey_decode_rejects_envelope_of_ne
#audit_axioms ProtogaLattice.Exec.WireEnvelope.retired_kind_byte_ne_active
#audit_axioms ProtogaLattice.Exec.WireEnvelope.active_codecs_reject_retired
#audit_axioms ProtogaLattice.Tests.ExecWireEnvelope.wireEnvelopeCodecAlignment

#audit_axioms ProtogaLattice.Exec.WireEnvelope.Kind.ofByte_byte
#audit_axioms ProtogaLattice.Exec.WireEnvelope.Kind.byte_of_ofByte
#audit_axioms ProtogaLattice.Exec.WireEnvelope.Kind.byte_injective
#audit_axioms ProtogaLattice.Exec.WireEnvelope.Kind.ofByte_retired
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeEnvelope_cons
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeEnvelope_short
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeEnvelope_bad_magic
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeEnvelope_unknown_kind
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeEnvelope_eq_some_iff
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeEnvelope_encodeEnvelope
#audit_axioms ProtogaLattice.Exec.WireEnvelope.envelope_disjoint_kinds
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeEnvelope_rejects_retired
#audit_axioms ProtogaLattice.Exec.WireEnvelope.length_encodeEnvelope
#audit_axioms ProtogaLattice.Exec.WireEnvelope.bind_eq_ok_iff
#audit_axioms ProtogaLattice.Exec.WireEnvelope.toOption_eq_some_iff
#audit_axioms ProtogaLattice.Exec.WireEnvelope.openEnvelope_cons
#audit_axioms ProtogaLattice.Exec.WireEnvelope.openEnvelope_eq_ok_iff
#audit_axioms ProtogaLattice.Exec.WireEnvelope.openEnvelope_iff_decodeEnvelope
#audit_axioms ProtogaLattice.Exec.WireEnvelope.canonicalOr_eq_ok_iff
#audit_axioms ProtogaLattice.Exec.WireEnvelope.canonicalOr_eq_error_iff
#audit_axioms ProtogaLattice.Exec.WireEnvelope.readCanonical_eq_ok_iff
#audit_axioms ProtogaLattice.Exec.WireEnvelope.readCanonical_eq_error_iff
#audit_axioms ProtogaLattice.Exec.WireEnvelope.finish_eq_ok_iff
#audit_axioms ProtogaLattice.Exec.WireEnvelope.parseWith_eq_ok_iff
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeWith_eq_some_iff
#audit_axioms ProtogaLattice.Exec.WireEnvelope.length_encodeWith
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeWith_wrong_length
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeWith_wrong_header
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeCoeff_eq_none
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeFn_eq_none
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeOpaque_eq_some_iff
#audit_axioms ProtogaLattice.Exec.WireEnvelope.commitmentBody_encode
#audit_axioms ProtogaLattice.Exec.WireEnvelope.stateWords_decode_eq_none
#audit_axioms ProtogaLattice.Exec.WireEnvelope.commitmentBody_decode_eq_none
#audit_axioms ProtogaLattice.Exec.WireEnvelope.encodeCommitment_eq
#audit_axioms ProtogaLattice.Exec.WireEnvelope.encodeLaneBundle_eq
#audit_axioms ProtogaLattice.Exec.WireEnvelope.parseCommitment_eq_ok_iff
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeCommitment_exact
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeCommitment_encodeCommitment
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeCommitment_wrong_length
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeCommitment_wrong_header
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeCommitment_noncanonical
#audit_axioms ProtogaLattice.Exec.WireEnvelope.parseLaneBundle_eq_ok_iff
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeLaneBundle_exact
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeLaneBundle_encodeLaneBundle
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeLaneBundle_wrong_length
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeLaneBundle_wrong_header
#audit_axioms ProtogaLattice.Exec.WireEnvelope.laneBundle_body
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeLaneBundle_noncanonical_state
#audit_axioms ProtogaLattice.Exec.WireEnvelope.decodeLaneBundle_noncanonical_fresh
#audit_axioms ProtogaLattice.Exec.WireEnvelope.laneKey_header
#audit_axioms ProtogaLattice.Exec.WireEnvelope.laneKey_version_taken
#audit_axioms ProtogaLattice.Tests.ExecWireEnvelope.wireEnvelopeCanonical
