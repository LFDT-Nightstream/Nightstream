import ProtogaLattice.Implementation.Transcript.Hash.Keccak

/-!
# SHA3-256 of an Akita group's canonical commitment bytes

Akita d50f700, `akita-transcript/src/proof_stream.rs::CommitmentDigest::of_canonical_bytes`
and Jolt 25d87ba, `jolt-transcript/src/digest_hash.rs`. The default digest suite uses
FIPS 202 SHA3-256 on the zero-padded 32-byte tag followed by the serialized group.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaCommitmentDigest

def sha3_256 (input : List UInt8) : List UInt8 :=
  let rate := 136
  let remaining := rate - input.length % rate
  let padded := (input.toArray.push 0x06 ++ Array.replicate (remaining - 1) 0).modify
    (input.length + remaining - 1) (· ||| 0x80)
  let result := (List.range (padded.size / rate)).foldl
    (fun state i => Keccak.absorbBlock rate state padded (i * rate)) (Array.replicate 25 0)
  Keccak.rateBytes 32 result

def tag : List UInt8 :=
  let label := "akita-pcs/commitment-digest/v8".toUTF8.data.toList
  label ++ List.replicate (32 - label.length) 0

def digest (canonical : List UInt8) : List UInt8 := sha3_256 (tag ++ canonical)

theorem digest_length (canonical : List UInt8) : (digest canonical).length = 32 := by
  simp only [digest, sha3_256, Keccak.rateBytes, List.length_map, List.length_range]

end ProtogaLattice.Exec.IVC.Lane.AkitaCommitmentDigest
