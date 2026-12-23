import ProtogaLattice.Proofs.IVC.WireEnvelope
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

end ProtogaLattice.Tests.ExecWireEnvelope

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
