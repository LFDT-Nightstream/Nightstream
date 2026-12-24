import ProtogaLattice.Implementation.Compression.Files.Direct
import ProtogaLattice.Implementation.Compression.Files.Key28File
import ProtogaLattice.Implementation.IVC.Verifier.ClearFile.File
import ProtogaLattice.Proofs.IVC.WireEnvelope

/-!
# Alignment of active file codecs with process-boundary wire envelopes

Connects the five active file and key readers (`LaneKey` kind 11, `Kind14File` kind 14,
`Key28File` and `CompressedPrefix` kind 15 version 1, and `DirectFile` kind 17) to `WireEnvelope`:

* every modeled codec's header is `encodeEnvelope kind version []`;
* every encoded artifact (including `CompressedPrefix`'s `header ++ bytes ++ tail`) decodes under
  `decodeEnvelope` and opens under `openEnvelope` at its own active kind and version;
* each of the five modeled readers rejects envelopes carrying a different kind/version or any
  retired wire kind (including retired kind 16). (`Key28File` and `CompressedPrefix` intentionally
  share kind 15 version 1; kind 12 is not modeled as a file decoder here.)
-/

namespace ProtogaLattice.Exec.WireEnvelope

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.Lane
open ProtogaLattice.Exec.IVC.Lane.CompressedArgument (Bytes)

/-! ## Header equalities -/

theorem kind14_header :
    Kind14File.header = encodeEnvelope Kind.laneFinalProof 1 [] :=
  rfl

theorem key28_header :
    Key28File.header = encodeEnvelope Kind.compressedFinalProof 1 [] :=
  rfl

theorem compressedPrefix_header :
    CompressedPrefix.header = encodeEnvelope Kind.compressedFinalProof 1 [] :=
  rfl

theorem directFile_header :
    DirectFile.header = encodeEnvelope Kind.factoredFreshProof 1 [] :=
  rfl

theorem active_codec_versions_taken :
    Kind.laneFinalProof.takes 1 = true ∧
    Kind.compressedFinalProof.takes 1 = true ∧
    Kind.factoredFreshProof.takes 1 = true := by
  decide

/-! ## Encoded files decode and open under `WireEnvelope` -/

theorem encodeEnvelope_append_nil (kind : Kind) (version : UInt8) (body : Bytes) :
    encodeEnvelope kind version [] ++ body = encodeEnvelope kind version body :=
  rfl

theorem decodeEnvelope_laneKey_encode (protocol : LaneKey.Protocol) (key : LaneKey.Key) :
    let bounded := decide (key.opBound ≠ 128)
    let body := LaneKey.profile.encode (key.kappa, key.ncB, key.maxFolds) ++
      ((if bounded then LaneKey.u64.encode key.opBound else []) ++
        LaneKey.payload.encode (key.ell1, key.ellz, key.summary, key.pp))
    decodeEnvelope (LaneKey.encode protocol key) =
      some (Kind.laneKey, LaneKey.version protocol bounded, body) := by
  dsimp only [LaneKey.encode]
  rw [laneKey_header, encodeEnvelope_append_nil]
  exact decodeEnvelope_encodeEnvelope Kind.laneKey _ _ (laneKey_version_taken protocol _)

theorem openEnvelope_laneKey_encode (protocol : LaneKey.Protocol) (key : LaneKey.Key) :
    let bounded := decide (key.opBound ≠ 128)
    let body := LaneKey.profile.encode (key.kappa, key.ncB, key.maxFolds) ++
      ((if bounded then LaneKey.u64.encode key.opBound else []) ++
        LaneKey.payload.encode (key.ell1, key.ellz, key.summary, key.pp))
    openEnvelope Kind.laneKey (LaneKey.version protocol bounded) (LaneKey.encode protocol key) =
      Except.ok body := by
  dsimp only [LaneKey.encode]
  rw [laneKey_header, encodeEnvelope_append_nil]
  exact (openEnvelope_eq_ok_iff Kind.laneKey _ _ _).mpr rfl

theorem decodeEnvelope_kind14_encode {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (hq : q ≤ 2^64) (live : Fin (2^ℓ₁ + 1))
    (p : Kind14File.Proof X) :
    decodeEnvelope (Kind14File.encode X hq live p) =
      some (Kind.laneFinalProof, 1, (Kind14File.body X hq live).encode (Kind14File.fields X live p)) := by
  rw [Kind14File.encode, kind14_header, encodeEnvelope_append_nil]
  exact decodeEnvelope_encodeEnvelope Kind.laneFinalProof 1 _ active_codec_versions_taken.1

theorem decodeEnvelope_key28_encode {k : ℕ} {st : Fin k → Key28File.Statement}
    (f : Key28File.File st) :
    decodeEnvelope (Key28File.encode f) =
      some (Kind.compressedFinalProof, 1, (Key28File.codec st).encode f) := by
  rw [Key28File.encode, key28_header, encodeEnvelope_append_nil]
  exact decodeEnvelope_encodeEnvelope Kind.compressedFinalProof 1 _ active_codec_versions_taken.2.1

theorem decodeEnvelope_compressedPrefix_encode {k : ℕ} (steps : Fin k → ℕ)
    (ps : Fin k → CompressedPrefix.Part) (tail : Bytes) :
    decodeEnvelope (CompressedPrefix.header ++ CompressedPrefix.bytes k steps ps ++ tail) =
      some (Kind.compressedFinalProof, 1, CompressedPrefix.bytes k steps ps ++ tail) := by
  rw [List.append_assoc, compressedPrefix_header, encodeEnvelope_append_nil]
  exact decodeEnvelope_encodeEnvelope Kind.compressedFinalProof 1 _ active_codec_versions_taken.2.1

theorem decodeEnvelope_directFile_encode {k : ℕ} {p : DirectFile.Profile}
    {valid : Bytes → Bool} (f : DirectFile.File k p valid) :
    decodeEnvelope (DirectFile.header ++ (DirectFile.codec k p valid).encode f) =
      some (Kind.factoredFreshProof, 1, (DirectFile.codec k p valid).encode f) := by
  rw [directFile_header, encodeEnvelope_append_nil]
  exact decodeEnvelope_encodeEnvelope Kind.factoredFreshProof 1 _ active_codec_versions_taken.2.2

theorem openEnvelope_kind14_encode {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (hq : q ≤ 2^64) (live : Fin (2^ℓ₁ + 1))
    (p : Kind14File.Proof X) :
    openEnvelope Kind.laneFinalProof 1 (Kind14File.encode X hq live p) =
      Except.ok ((Kind14File.body X hq live).encode (Kind14File.fields X live p)) := by
  rw [Kind14File.encode, kind14_header, encodeEnvelope_append_nil]
  exact (openEnvelope_eq_ok_iff Kind.laneFinalProof 1 _ _).mpr rfl

theorem openEnvelope_key28_encode {k : ℕ} {st : Fin k → Key28File.Statement}
    (f : Key28File.File st) :
    openEnvelope Kind.compressedFinalProof 1 (Key28File.encode f) =
      Except.ok ((Key28File.codec st).encode f) := by
  rw [Key28File.encode, key28_header, encodeEnvelope_append_nil]
  exact (openEnvelope_eq_ok_iff Kind.compressedFinalProof 1 _ _).mpr rfl

theorem openEnvelope_compressedPrefix_encode {k : ℕ} (steps : Fin k → ℕ)
    (ps : Fin k → CompressedPrefix.Part) (tail : Bytes) :
    openEnvelope Kind.compressedFinalProof 1
      (CompressedPrefix.header ++ CompressedPrefix.bytes k steps ps ++ tail) =
      Except.ok (CompressedPrefix.bytes k steps ps ++ tail) := by
  rw [List.append_assoc, compressedPrefix_header, encodeEnvelope_append_nil]
  exact (openEnvelope_eq_ok_iff Kind.compressedFinalProof 1 _ _).mpr rfl

theorem openEnvelope_directFile_encode {k : ℕ} {p : DirectFile.Profile}
    {valid : Bytes → Bool} (f : DirectFile.File k p valid) :
    openEnvelope Kind.factoredFreshProof 1
      (DirectFile.header ++ (DirectFile.codec k p valid).encode f) =
      Except.ok ((DirectFile.codec k p valid).encode f) := by
  rw [directFile_header, encodeEnvelope_append_nil]
  exact (openEnvelope_eq_ok_iff Kind.factoredFreshProof 1 _ _).mpr rfl

/-! ## Cross-kind and retired-kind rejection across all five modeled readers -/

theorem header5_ne {k₁ k₂ v₁ v₂ : UInt8} (wrong : k₁ ≠ k₂ ∨ v₁ ≠ v₂) :
    ([80, 71, 76, k₁, v₁] : Bytes) ≠ [80, 71, 76, k₂, v₂] := by
  intro eq
  simp only [List.cons.injEq, true_and, and_true] at eq
  exact wrong.elim (fun h => h eq.1) (fun h => h eq.2)

theorem key28_read_rejects_other_header {k : ℕ} (st : Fin k → Key28File.Statement)
    (key : Key28File.Key) (vkBytes : Bytes) (ranks : Fin k → ℕ) (pp : Fin k → Key28File.State)
    {kb v : UInt8} (body : Bytes) (wrong : kb ≠ Kind.compressedFinalProof.byte ∨ v ≠ 1) :
    Key28File.read st key vkBytes ranks pp (80 :: 71 :: 76 :: kb :: v :: body) = none := by
  unfold Key28File.read Key28File.header
  by_cases hk : kb = 15
  · subst hk
    have hv : v ≠ 1 := wrong.resolve_left (not_not.mpr rfl)
    simp [List.dropPrefix?, hv]
  · simp [List.dropPrefix?, hk]

theorem key28_read_rejects_envelope_of_ne {k : ℕ} (st : Fin k → Key28File.Statement)
    (key : Key28File.Key) (vkBytes : Bytes) (ranks : Fin k → ℕ) (pp : Fin k → Key28File.State)
    {kind : Kind} {v : UInt8} (body : Bytes)
    (wrong : kind ≠ Kind.compressedFinalProof ∨ v ≠ 1) :
    Key28File.read st key vkBytes ranks pp (encodeEnvelope kind v body) = none :=
  key28_read_rejects_other_header st key vkBytes ranks pp body
    (wrong.elim (fun h => Or.inl fun hb => h (Kind.byte_injective hb)) Or.inr)

theorem kind14_read_rejects_other_header {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (hq : q ≤ 2^64) (live : Fin (2^ℓ₁ + 1))
    {kb v : UInt8} (body : Bytes) (wrong : kb ≠ Kind.laneFinalProof.byte ∨ v ≠ 1) :
    Kind14File.read X hq live (80 :: 71 :: 76 :: kb :: v :: body) = none := by
  unfold Kind14File.read Kind14File.header
  exact ite_eq_right (header5_ne wrong)

theorem kind14_read_rejects_envelope_of_ne {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (hq : q ≤ 2^64) (live : Fin (2^ℓ₁ + 1))
    {kind : Kind} {v : UInt8} (body : Bytes)
    (wrong : kind ≠ Kind.laneFinalProof ∨ v ≠ 1) :
    Kind14File.read X hq live (encodeEnvelope kind v body) = none :=
  kind14_read_rejects_other_header X hq live body
    (wrong.elim (fun h => Or.inl fun hb => h (Kind.byte_injective hb)) Or.inr)

theorem directFile_read_rejects_other_header {k : ℕ} (p : DirectFile.Profile)
    (valid : Bytes → Bool) (st : Fin k → CompressedPrefix.Statement)
    {kb v : UInt8} (body : Bytes) (wrong : kb ≠ Kind.factoredFreshProof.byte ∨ v ≠ 1) :
    DirectFile.read p valid st (80 :: 71 :: 76 :: kb :: v :: body) = none := by
  unfold DirectFile.read DirectFile.header
  have hbeq : (([80, 71, 76, kb, v] : Bytes) == [80, 71, 76, 17, 1]) = false :=
    beq_eq_false_iff_ne.mpr (header5_ne wrong)
  change (guard (([80, 71, 76, kb, v] : Bytes) == [80, 71, 76, 17, 1]) >>= _) = none
  rw [hbeq]
  rfl

theorem directFile_read_rejects_envelope_of_ne {k : ℕ} (p : DirectFile.Profile)
    (valid : Bytes → Bool) (st : Fin k → CompressedPrefix.Statement)
    {kind : Kind} {v : UInt8} (body : Bytes)
    (wrong : kind ≠ Kind.factoredFreshProof ∨ v ≠ 1) :
    DirectFile.read p valid st (encodeEnvelope kind v body) = none :=
  directFile_read_rejects_other_header p valid st body
    (wrong.elim (fun h => Or.inl fun hb => h (Kind.byte_injective hb)) Or.inr)

theorem compressedPrefix_read_rejects_other_header {k : ℕ} (steps : Fin k → ℕ)
    {kb v : UInt8} (body : Bytes) (wrong : kb ≠ Kind.compressedFinalProof.byte ∨ v ≠ 1) :
    CompressedPrefix.read steps (80 :: 71 :: 76 :: kb :: v :: body) = none := by
  unfold CompressedPrefix.read CompressedPrefix.header
  exact ite_eq_right (header5_ne wrong)

theorem compressedPrefix_read_rejects_envelope_of_ne {k : ℕ} (steps : Fin k → ℕ)
    {kind : Kind} {v : UInt8} (body : Bytes)
    (wrong : kind ≠ Kind.compressedFinalProof ∨ v ≠ 1) :
    CompressedPrefix.read steps (encodeEnvelope kind v body) = none :=
  compressedPrefix_read_rejects_other_header steps body
    (wrong.elim (fun h => Or.inl fun hb => h (Kind.byte_injective hb)) Or.inr)

theorem laneKey_decode_rejects_other_kind (protocol : LaneKey.Protocol)
    {kb v : UInt8} (body : Bytes) (wrong : kb ≠ Kind.laneKey.byte) :
    LaneKey.decode protocol (80 :: 71 :: 76 :: kb :: v :: body) = none := by
  unfold LaneKey.decode
  split
  · rename_i h
    simp only [List.cons.injEq] at h
    exact absurd h.2.2.2.1 wrong
  · rfl

theorem laneKey_decode_rejects_envelope_of_ne (protocol : LaneKey.Protocol)
    {kind : Kind} {v : UInt8} (body : Bytes) (wrong : kind ≠ Kind.laneKey) :
    LaneKey.decode protocol (encodeEnvelope kind v body) = none :=
  laneKey_decode_rejects_other_kind protocol body fun hb => wrong (Kind.byte_injective hb)

theorem retired_kind_byte_ne_active {b : UInt8} (ret : b ∈ Kind.retired) (kind : Kind) :
    b ≠ kind.byte := by
  intro same
  have h1 := Kind.ofByte_retired b ret
  rw [same, Kind.ofByte_byte] at h1
  cases h1

/-- All five modeled active readers (`LaneKey`, `Kind14File`, `Key28File`, `CompressedPrefix`, and
`DirectFile`) reject every retired wire kind (including retired kind 16) regardless of version byte
or body. -/
theorem active_codecs_reject_retired {b : UInt8} (ret : b ∈ Kind.retired) (v : UInt8)
    (body : Bytes) :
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
      DirectFile.read p valid st (80 :: 71 :: 76 :: b :: v :: body) = none) :=
  ⟨fun protocol => laneKey_decode_rejects_other_kind protocol body (retired_kind_byte_ne_active ret _),
   fun X hq live =>
     kind14_read_rejects_other_header X hq live body
       (Or.inl (retired_kind_byte_ne_active ret _)),
   fun st key vkBytes ranks pp =>
     key28_read_rejects_other_header st key vkBytes ranks pp body
       (Or.inl (retired_kind_byte_ne_active ret _)),
   fun steps =>
     compressedPrefix_read_rejects_other_header steps body
       (Or.inl (retired_kind_byte_ne_active ret _)),
   fun p valid st =>
     directFile_read_rejects_other_header p valid st body
       (Or.inl (retired_kind_byte_ne_active ret _))⟩

end ProtogaLattice.Exec.WireEnvelope
