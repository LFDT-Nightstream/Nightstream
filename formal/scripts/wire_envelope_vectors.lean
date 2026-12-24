import ProtogaLattice.Proofs.IVC.WireEnvelope
import ProtogaLattice.Implementation.Export.Vectors.Vectors

/-! # Wire envelope vectors: kinds 3 and 13 with their rejections -/

namespace WireEnvelopeVectors

open Lean (Json)
open ProtogaLattice ProtogaLattice.Exec.WireEnvelope

local notation "Q" => Params.v1Modulus

/-- The sizes `Commitment::from_bytes` and `LaneBundle::from_bytes` read from a `LaneKey`. -/
structure Sizes where
  profile : String
  version : UInt8
  w : ℕ
  κ : ℕ
  proofLen : ℕ

/-- `Profile::V1` under `LaneProtocol::V1` on the lane CCS of `tests/wire_envelope_vectors.rs`
(`ℓ₀ = 6`, `ℓ₁ = 2`, state width 4, degree 7): the proof is `encodeStackProof` at `kl = kh`. -/
def v1 : Sizes :=
  ⟨"v1", 1, 4, 17, Exec.stackProofLen 64 6 2 (Exec.mergedKh 2 7) (Exec.mergedKh 2 7) 6 1⟩

/-- `Profile::V2_RADIX7_KEY28` under `LaneProtocol::CompactV2` on the same CCS: four DR-047 nonce
words follow the proof. -/
def key28 : Sizes :=
  ⟨"key28", 2, 4, 16, Exec.stackProofLen 64 6 2 (Exec.mergedKh 4 7) (Exec.mergedKh 4 7) 6 1 + 32⟩

def mix (salt j i : ℕ) : ℕ :=
  (salt + 1) * 6364136223846793005 + (j + 1) * 1442695040888963407 +
    (i + 1) * (i + 3) * 2862933555777941757

def coefficient (salt j i : ℕ) : ℕ :=
  if j = 0 then
    match i % 3 with
    | 0 => 0
    | 1 => 1
    | _ => Q - 1
  else if i = 63 then Q - 1
  else mix salt j i

def ringOf (f : ℕ → ℕ) : RingElement :=
  Exec.RqC.ofFn fun i => Fin.ofNat _ (f i.val)

def commitmentOf (κ : ℕ) (f : ℕ → ℕ → ℕ) : Commitment κ :=
  fun j => ringOf (f j.val)

def edges (κ salt : ℕ) : Commitment κ :=
  commitmentOf κ (coefficient salt)

def uniform (κ c : ℕ) : Commitment κ :=
  commitmentOf κ fun _ _ => c

def stateOf (w salt : ℕ) : Fin w → Word :=
  fun i => Fin.ofNat _ (if i.val = 0 then Q - 1 else if i.val = 1 then 1 else mix salt i.val 7)

def proofBytes (n : ℕ) : List UInt8 :=
  List.replicate 8 255 ++ (List.range (n - 8)).map fun k => UInt8.ofNat (k * 37 + 11)

def check (ok : Bool) (what : String) : IO Unit :=
  unless ok do throw <| IO.userError what

def opaqueOf (n : ℕ) (bs : List UInt8) : IO (Opaque n) :=
  match decodeOpaque n bs with
  | some p => pure p
  | none => throw <| IO.userError s!"proof bytes: expected {n}, found {bs.length}"

def bundleOf (s : Sizes) (salt : ℕ) : IO (Bundle s.w s.κ s.proofLen) := do
  let proof ← opaqueOf s.proofLen (proofBytes s.proofLen)
  return (stateOf s.w salt, edges s.κ salt, proof)

def element (x : RingElement) : Json :=
  Json.arr (List.ofFn fun i => Json.str (toString (x.coeff i).val)).toArray

def elements {κ : ℕ} (cm : Commitment κ) : Json :=
  Json.arr (List.ofFn fun j => element (cm j)).toArray

def sizeFields (s : Sizes) : List (String × Json) :=
  [("profile", Json.str s.profile), ("version", Lean.toJson s.version.toNat),
    ("state_width", Lean.toJson s.w), ("kappa", Lean.toJson s.κ),
    ("proof_len", Lean.toJson s.proofLen)]

def commitmentCase (name : String) (s : Sizes) (cm : Commitment s.κ) : IO Json := do
  let bytes := encodeCommitment cm
  check ((decodeCommitment s.κ bytes).any fun back => List.ofFn back == List.ofFn cm)
    s!"{name}: the commitment does not read back"
  return Json.mkObj [("name", Json.str name), ("profile", Json.str s.profile),
    ("kappa", Lean.toJson s.κ), ("elements", elements cm), ("bytes", Json.str (Export.hex bytes))]

def bundleCase (name : String) (s : Sizes) (bundle : Bundle s.w s.κ s.proofLen) : IO Json := do
  let bytes := encodeLaneBundle s.version bundle
  check ((decodeLaneBundle s.w s.κ s.proofLen s.version bytes).any fun back =>
      List.ofFn back.1 == List.ofFn bundle.1 && List.ofFn back.2.1 == List.ofFn bundle.2.1 &&
        back.2.2.val == bundle.2.2.val)
    s!"{name}: the bundle does not read back"
  return Json.mkObj ([("name", Json.str name)] ++ sizeFields s ++
    [("output_state",
        Json.arr (List.ofFn fun i => Json.str (toString (bundle.1 i).val)).toArray),
      ("commitment", elements bundle.2.1), ("proof", Json.str (Export.hex bundle.2.2.val)),
      ("bytes", Json.str (Export.hex bytes))])

structure Rejection where
  name : String
  bundle : Bool
  key : Sizes
  bytes : List UInt8
  expected : FormatError

def errorOf {α : Type} : Except FormatError α → Option FormatError
  | .error e => some e
  | .ok _ => none

def errorFields : FormatError → List (String × Json)
  | .header => [("error", Json.str "Header")]
  | .version found => [("error", Json.str "Version"), ("found", Lean.toJson found.toNat)]
  | .length => [("error", Json.str "Length")]
  | .nonCanonical => [("error", Json.str "NonCanonical")]

def rejectCase (r : Rejection) : IO Json := do
  let s := r.key
  let found :=
    if r.bundle then errorOf (parseLaneBundle s.w s.κ s.proofLen s.version r.bytes)
    else errorOf (parseCommitment s.κ r.bytes)
  match found with
  | none => throw <| IO.userError s!"{r.name}: the decoder accepts"
  | some e =>
    check (e == r.expected) s!"{r.name}: the decoder returns another error"
    return Json.mkObj ([("name", Json.str r.name),
      ("decoder", Json.str (if r.bundle then "bundle" else "commitment"))] ++ sizeFields s ++
      [("bytes", Json.str (Export.hex r.bytes))] ++ errorFields e)

def putWord (offset value : ℕ) (bs : List UInt8) : List UInt8 :=
  bs.take offset ++ Exec.wordBytes 8 value ++ bs.drop (offset + 8)

def commitmentRejections (cm17 cm16 bundle : List UInt8) : List Rejection :=
  let on := fun (name : String) (bytes : List UInt8) (expected : FormatError) =>
    Rejection.mk name false v1 bytes expected
  [on "commitment_empty" [] .header,
    on "commitment_short_header" (cm17.take 4) .header,
    on "commitment_bad_magic" (cm17.set 0 81) .header] ++
  (([1, 2, 4, 10, 16] : List UInt8).map fun k =>
    on s!"commitment_retired_kind_{k}" (cm17.set 3 k) .header) ++
  [on "commitment_kind_byte_13" (cm17.set 3 13) .header,
    on "commitment_reads_bundle" bundle .header,
    on "commitment_version_0" (cm17.set 4 0) (.version 0),
    on "commitment_version_2" (cm17.set 4 2) (.version 2),
    on "commitment_header_only" (cm17.take 5) .length,
    on "commitment_truncated" cm17.dropLast .length,
    on "commitment_trailing_byte" (cm17 ++ [0]) .length,
    on "commitment_kappa_16_under_v1" cm16 .length,
    Rejection.mk "commitment_kappa_17_under_key28" false key28 cm17 .length,
    on "commitment_first_word_q" (putWord 5 Q cm17) .nonCanonical,
    on "commitment_last_word_q" (putWord (cm17.length - 8) Q cm17) .nonCanonical,
    on "commitment_word_max" (putWord (5 + 8 * 700) (2 ^ 64 - 1) cm17) .nonCanonical]

def bundleRejections (b1 b2 cm17 : List UInt8) : List Rejection :=
  let on := fun (name : String) (bytes : List UInt8) (expected : FormatError) =>
    Rejection.mk name true v1 bytes expected
  let on28 := fun (name : String) (bytes : List UInt8) (expected : FormatError) =>
    Rejection.mk name true key28 bytes expected
  let state := putWord (5 + 8) Q b1
  [on "bundle_bad_magic" (b1.set 1 72) .header,
    on "bundle_retired_kind_16" (b1.set 3 16) .header,
    on "bundle_kind_byte_12" (b1.set 3 12) .header,
    on "bundle_reads_commitment" cm17 .header,
    on "bundle_version_0" (b1.set 4 0) (.version 0),
    on "bundle_version_3" (b1.set 4 3) (.version 3),
    on "bundle_version_2_under_v1" (b1.set 4 2) (.version 2),
    on "bundle_key28_under_v1" b2 (.version 2),
    on28 "bundle_version_1_under_key28" (b2.set 4 1) (.version 1),
    on28 "bundle_v1_under_key28" b1 (.version 1),
    on "bundle_truncated" b1.dropLast .length,
    on "bundle_trailing_byte" (b1 ++ [0]) .length,
    on "bundle_truncated_in_state" (b1.take 20) .length,
    on "bundle_truncated_in_commitment" (b1.take 1000) .length,
    on28 "bundle_key28_truncated" b2.dropLast .length,
    on "bundle_state_word_q" state .nonCanonical,
    on "bundle_state_word_q_truncated" state.dropLast .nonCanonical,
    on "bundle_commitment_word_q" (putWord (5 + 32 + 8 * 70) Q b1) .nonCanonical,
    on28 "bundle_key28_state_word_max" (putWord 5 (2 ^ 64 - 1) b2) .nonCanonical,
    on28 "bundle_key28_last_commitment_word_q"
      (putWord (5 + 32 + 16 * (8 * 64) - 8) Q b2) .nonCanonical]

def theorems : List Lean.Name :=
  [``decodeEnvelope_encodeEnvelope, ``envelope_disjoint_kinds, ``decodeEnvelope_rejects_retired,
    ``parseCommitment_eq_ok_iff, ``decodeCommitment_exact, ``decodeCommitment_encodeCommitment,
    ``parseLaneBundle_eq_ok_iff, ``decodeLaneBundle_exact, ``decodeLaneBundle_encodeLaneBundle]

def run : IO Unit := do
  let cm17 := edges v1.κ 3
  let cm16 := edges key28.κ 5
  let bundle1 ← bundleOf v1 7
  let bundle2 ← bundleOf key28 9
  let commitments := #[
    ← commitmentCase "v1_edges" v1 cm17,
    ← commitmentCase "key28_edges" key28 cm16,
    ← commitmentCase "v1_top" v1 (uniform v1.κ (Q - 1)),
    ← commitmentCase "key28_zero" key28 (uniform key28.κ 0)]
  let bundles := #[← bundleCase "v1" v1 bundle1, ← bundleCase "key28" key28 bundle2]
  let cm17Bytes := encodeCommitment cm17
  let b1 := encodeLaneBundle v1.version bundle1
  let b2 := encodeLaneBundle key28.version bundle2
  let rejects ← (commitmentRejections cm17Bytes (encodeCommitment cm16) b1 ++
    bundleRejections b1 b2 cm17Bytes).mapM rejectCase
  let data := Json.mkObj [
    ("schema", Json.str "pgl-vectors/wire_envelope/v1"),
    ("theorems", Lean.toJson (theorems.map toString)),
    ("q", Json.str (toString Q)),
    ("commitment_cases", Json.arr commitments),
    ("bundle_cases", Json.arr bundles),
    ("reject_cases", Json.arr rejects.toArray)]
  let dir : System.FilePath := "../vectors/wire_envelope"
  IO.FS.createDirAll dir
  IO.FS.writeFile (dir / "envelopes.json") (data.compress ++ "\n")

end WireEnvelopeVectors

def main : IO Unit :=
  WireEnvelopeVectors.run
