import W24LinkedVerifier
import W24ShortDigestSHA

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.Result

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer W24Terminal
open Factored.Small.Ideal.Short (Job Hash DigestValue terminalInputs terminal_congr
  digest digest_e digest_t byteHash encode_t shaHash array_tag sha_size tag)
attribute [local irreducible] Bytes.array

noncomputable section

variable {Id : Type} {cfg : Protocol Id} (v : Result cfg)

private theorem sameInputs {p : Public} {zMax rice : ℕ}
    (layout : p.layout = layout24 zMax rice) (proof : ByteArray) (f : ByteArray → ByteArray) :
    terminalInputs (p.withDigest f) proof = terminalInputs p proof := by
  have ly : p.sealed.layout = layout24 zMax rice := layout
  rw [terminalInputs, Public.withDigest_sealed, messages_withDigest, before_withDigest ly]
  rfl

private theorem reading_inputs :
    v.reading.blocks = terminalInputs
      (v.reading.job.publicFor v.replies v.reading.opening) v.reading.job.proof := by
  let p := v.reading.job.publicFor v.replies v.reading.opening
  let plan := v.reading.job.plan
  have ly : p.layout = layout24 plan.zMax plan.rice := rfl
  exact sameInputs ly v.reading.job.proof Keccak.sha3_256

theorem verify_digest_iff (hash : Hash) (h : v.queried hash) :
    let p := v.reading.job.publicFor v.replies v.reading.opening
    let proof := v.reading.job.proof
    verifyProof p proof = .verdict .accept ↔
      verifyProof (p.withDigest (digest hash)) proof = .verdict .accept := by
  intro p proof
  let plan := v.reading.job.plan
  have ly : p.layout = layout24 plan.zMax plan.rice := rfl
  apply terminal_congr ly
  intro b eq
  unfold Result.queried at h
  rw [reading_inputs, eq] at h
  change v.replies _ = _ ∧ v.replies _ = _
  rw [digest_e, digest_t, Result.replies, Job.replies, Job.replies, size_eInput, size_tInput,
    ite_eq_left (by decide), ite_eq_right (by decide), h.1, h.2]
  exact ⟨rfl, rfl⟩

theorem verify_bytes_iff (f : ByteArray → DigestValue) (h : v.queried (byteHash f)) :
    let p := v.reading.job.publicFor v.replies v.reading.opening
    let proof := v.reading.job.proof
    verifyProof p proof = .verdict .accept ↔
      verifyProof (p.withDigest (fun x => Bytes.array (f x))) proof = .verdict .accept := by
  intro p proof
  refine (verify_digest_iff v _ h).trans ?_
  let plan := v.reading.job.plan
  have ly : (p.withDigest (digest (byteHash f))).layout = layout24 plan.zMax plan.rice := rfl
  refine terminal_congr ly proof (fun x => Bytes.array (f x)) ?_
  intro b _
  rw [Public.withDigest_digest, digest_e, digest_t]
  exact ⟨rfl, congrArg (fun x => Bytes.array (f x)) (encode_t b.t)⟩

theorem verify_sha_iff (h : v.queried shaHash) :
    let p := v.reading.job.publicFor v.replies v.reading.opening
    let proof := v.reading.job.proof
    verifyProof p proof = .verdict .accept ↔
      verifyProof (p.withDigest Keccak.sha3_256) proof = .verdict .accept := by
  have eq : (fun x => Bytes.array (tag (Keccak.sha3_256 x))) = Keccak.sha3_256 :=
    funext fun x => array_tag _ (sha_size x)
  have ok := verify_bytes_iff v (fun x => tag (Keccak.sha3_256 x)) h
  rw [eq] at ok
  exact ok

#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.Result.verify_digest_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.Result.verify_bytes_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.Result.verify_sha_iff

end
end ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.Result
