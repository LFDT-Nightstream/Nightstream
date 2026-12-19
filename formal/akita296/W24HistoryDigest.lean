import W24HistoryBundle
import W24HistoryCalls
import W24ShortDigestSHA

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.Fresh24.History

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer W24Terminal
open Factored.Small.Ideal
open Pieces.V2.Linked.Verifier (Oracle Experiment)
open Factored.Small.Ideal.Short (Job Hash DigestValue terminalInputs terminal_congr
  digest digest_e digest_t byteHash encode_t shaHash array_tag sha_size tag)
attribute [local irreducible] Bytes.array Factored.Small.read

noncomputable section

variable {Id A : Type} [Starstream.Registration A]

namespace Result

variable {cfg : Config Id A} (v : Result cfg)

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

end Result

def ReadsWith (cfg : Config Id A) (p : Raw.Packet Id) (fs : Oracle Id)
    (f : ByteArray → ByteArray) : Prop :=
  ∃ body, Factored.Small.read .compact (cfg.rows p.entry) p.bytes = some body ∧
    let x : Packet cfg := ⟨p.entry, p.bytes, body⟩
    let d := W24Link.PrefixLaw.decode ((first x).run fs)
    let y := (second x d).run fs
    body.Checked (cfg.rows p.entry) d ∧
      verifyProof ((x.job d).publicFor f y) (x.job d).proof = .verdict .accept

def ReadsBytes (cfg : Config Id A) (p : Raw.Packet Id) (fs : Oracle Id)
    (hash : ByteArray → DigestValue) : Prop :=
  ReadsWith cfg p fs (fun x => Bytes.array (hash x))

def ReadsSHA (cfg : Config Id A) (p : Raw.Packet Id) (fs : Oracle Id) : Prop :=
  ReadsWith cfg p fs Keccak.sha3_256

theorem verify_bytes_iff (cfg : Config Id A) (p : Raw.Packet Id) (fs : Oracle Id)
    (hash : ByteArray → DigestValue) :
    (∃ v, (verify cfg p).eval fs (byteHash hash) = some v ∧ v.Accepted) ↔ ReadsBytes cfg p fs hash := by
  unfold ReadsBytes ReadsWith verify parse
  cases parsed : Factored.Small.read .compact (cfg.rows p.entry) p.bytes with
  | none => simp [Digest.Run.eval]
  | some body =>
    let x : Packet cfg := ⟨p.entry, p.bytes, body⟩
    let d := W24Link.PrefixLaw.decode ((first x).run fs)
    let r : Reading cfg := ⟨x, (first x).run fs, (second x d).run fs⟩
    let v : Result cfg := ⟨r, (byteHash hash) (.inl r.blocks.1), (byteHash hash) (.inr r.blocks.2)⟩
    have queried : v.queried (byteHash hash) := ⟨rfl, rfl⟩
    change (∃ w, ((inspect x).challenges.follow ask).eval fs (byteHash hash) = some w ∧ w.Accepted) ↔ _
    rw [Digest.Run.eval_follow, Adaptive.Run.eval_challenges, inspected]
    change (∃ w, some v = some w ∧ w.Accepted) ↔ _
    simp only [Option.some.injEq, exists_eq_left']
    unfold Result.Accepted
    have terminal := v.verify_bytes_iff hash queried
    dsimp only at terminal ⊢
    rw [terminal]
    exact and_iff_right_of_imp (fun _ => parsed)

theorem verify_sha_iff (cfg : Config Id A) (p : Raw.Packet Id) (fs : Oracle Id) :
    (∃ v, (verify cfg p).eval fs shaHash = some v ∧ v.Accepted) ↔ ReadsSHA cfg p fs := by
  have eq : (fun x => Bytes.array (tag (Keccak.sha3_256 x))) = Keccak.sha3_256 :=
    funext fun x => array_tag _ (sha_size x)
  have ok := verify_bytes_iff cfg p fs (fun x => tag (Keccak.sha3_256 x))
  unfold ReadsBytes at ok
  rw [eq] at ok
  exact ok

section

variable {n : ℕ} (cfg : Policy Id n) (p : Experiment (SlotId Id n) (Bundle Id n)) (fs : Oracle (SlotId Id n))

theorem slot_sha_iff (i : Fin n) {v : Result cfg.config}
    (found : ((check cfg p).eval fs shaHash).readings i = some v) :
    v.reading.packet.entry = ((p.eval fs shaHash).entry, i) ∧
    v.reading.packet.raw = (p.eval fs shaHash).proof i ∧
    v.reading = (inspect v.reading.packet).run fs ∧
    (verifyProof (v.reading.job.publicFor v.replies v.reading.opening) v.reading.job.proof =
        .verdict .accept ↔
      verifyProof (v.reading.job.publicFor Keccak.sha3_256 v.reading.opening) v.reading.job.proof =
        .verdict .accept) := by
  rw [checked] at found
  obtain ⟨entry, raw, reading, queried⟩ :=
    original_packet cfg.config ((p.eval fs shaHash).piece i) fs shaHash found
  exact ⟨entry, raw, reading, v.verify_sha_iff queried⟩

theorem check_sha_iff :
    ((check cfg p).eval fs shaHash).Accepted ↔
      ∀ i, ReadsSHA cfg.config ((p.eval fs shaHash).piece i) fs := by
  rw [checked]
  exact forall_congr' fun i => verify_sha_iff cfg.config ((p.eval fs shaHash).piece i) fs

end
end
end ProtogaLattice.Akita.Fresh24.History

#audit_axioms ProtogaLattice.Akita.Fresh24.History.Result.verify_digest_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Result.verify_bytes_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Result.verify_sha_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.History.verify_bytes_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.History.verify_sha_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.History.slot_sha_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.History.check_sha_iff
