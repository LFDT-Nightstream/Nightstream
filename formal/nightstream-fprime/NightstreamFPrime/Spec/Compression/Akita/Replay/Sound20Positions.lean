import NightstreamFPrime.Spec.Compression.Akita.Replay.Sound20Closed
import NightstreamFPrime.Spec.Compression.Akita.Replay.Sound20Digest
import NightstreamFPrime.Spec.Compression.Akita.Replay.StageDigest
import NightstreamFPrime.Spec.Compression.Akita.Replay.Sound20Wire
import NightstreamFPrime.Spec.Compression.Akita.Replay.SoundPositions

/-! The digest positions of a sponge key of `key20.aks` (Akita, ePrint 2026/1983, revision of
2026-11-23, Lemma 10.47, the paragraphs "Simulation" and "Acceptance", with (213);
`docs/akita-work/w22/design.md`, the section "The assembly"). Each theorem is the theorem of
`Replay/SoundPositions.lean` for the instances `table20` and `pages20` of
`Replay/VerifierRun20.lean`.

- `positions20 pub fs`: the digest positions of a query for the table `fs` of the sponge. A key
  with the events of a stage `k` has the digest of the last block of `t` for `379 ≤ k` and the
  digest of the last block of `e` for `472 ≤ k`. `length_positions20`: at most two strings.
  `positions20_local`, `positions20_alike`: the hypotheses of `Digest.Run.closed_alike` and of
  `Simulate.oracleDeps_closed_bad_le`.
- `stage20_of_accepted`, `digestAt20_hash`, `positions20_hit`: for an accepted proof, the key
  of each stage has the stage of the proof, and the digests of the table `hash` for the last
  blocks `Last20` are in its digest positions.
- `record20_of_fresh`: the hypotheses `tListed` and `eListed` of `resolveWith20_eq` for the
  record of the digest queries before the query of the key of a stage. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open Sponge (answerOf spongeOf)
open Replayer

section Positions

variable {L B C S D : ℕ} {pub : Public} {proof : ByteArray} {messages : Array Message}

/-- The strings in the digest positions of the key of the stage `k` of a proof: the digest of
the last block of `t` for `379 ≤ k`, then the digest of the last block of `e` for `472 ≤ k`. -/
noncomputable def stageDigests20 (pub : Public) (proof : ByteArray) (messages : Array Message)
    (k : ℕ) : List (Bytes 32) :=
  (if 379 ≤ k then bytes32 (tDigestAt pub proof messages k) else []) ++
    if 472 ≤ k then bytes32 (eDigestAt pub proof messages k) else []

theorem length_stageDigests20 (pub : Public) (proof : ByteArray) (messages : Array Message)
    (k : ℕ) : (stageDigests20 pub proof messages k).length ≤ 2 :=
  table20.length_stageDigests pub proof messages k

open scoped Classical in
/-- The strings in the digest positions of the key `base` for the table `fs`: those of a chosen
stage and proof with the events of `base`, and no string when no such stage exists. -/
noncomputable def keyDigests20 (pub : Public) (fs : Sponge.Base L B C → Sponge.Y S C)
    (base : Sponge.Base L B C) : List (Bytes 32) :=
  if found : ∃ stage : ℕ × ByteArray × Array Message,
      Stage20 (pub.reideal (some (answerOf fs))) base.events stage.1 stage.2.1 stage.2.2 then
    stageDigests20 (pub.reideal (some (answerOf fs))) (Classical.choose found).2.1
      (Classical.choose found).2.2 (Classical.choose found).1
  else []

/-- The strings in the digest positions of a query, for the table `fs` of the sponge (Akita
Lemma 10.47, `V_o = 2` in (213)): `keyDigests20` for a key, and no string for a digest
query. -/
noncomputable def positions20 (pub : Public) (fs : Sponge.Base L B C → Sponge.Y S C) :
    Sponge.Base L B C ⊕ Sponge.Str D → List (Bytes 32) :=
  Sum.elim (keyDigests20 pub fs) fun _ => []

theorem positions20_inr (pub : Public) (fs : Sponge.Base L B C → Sponge.Y S C)
    (message : Sponge.Str D) : positions20 pub fs (.inr message) = [] :=
  table20.positions_inr pub fs message

theorem length_positions20 (pub : Public) (fs : Sponge.Base L B C → Sponge.Y S C)
    (base : Sponge.Base L B C) : (positions20 (D := D) pub fs (.inl base)).length ≤ 2 :=
  table20.length_positions pub fs base

/-- With a work bit or more in each stage, the digest positions of a key with the events of a
stage of a proof have the digests of this stage and this proof. -/
theorem positions20_stage (bits : Bits20 pub) {fs : Sponge.Base L B C → Sponge.Y S C}
    {base : Sponge.Base L B C} {k : ℕ}
    (stage : Stage20 (pub.reideal (some (answerOf fs))) base.events k proof messages) :
    positions20 (D := D) pub fs (.inl base) =
      stageDigests20 (pub.reideal (some (answerOf fs))) proof messages k :=
  table20.positions_stage bits stage

/-- The digest positions of a key read the table of the sponge only at the keys of `deps20`. -/
theorem positions20_local (bits : Bits20 pub) {fs other : Sponge.Base L B C → Sponge.Y S C}
    {base : Sponge.Base L B C} (same : ∀ key ∈ deps20 S base, fs key = other key) :
    positions20 (D := D) pub fs (.inl base) = positions20 (D := D) pub other (.inl base) :=
  table20.positions_local bits same

/-- The hypothesis `alike` of `Simulate.oracleDeps_closed_bad_le` for `positions20` and each
closed run. -/
theorem positions20_alike {Output : Type} (bits : Bits20 pub)
    (run : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) Output) :
    ∀ (fs other : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32),
      (run.closed (deps20 S)).answered fs hash = (run.closed (deps20 S)).answered other hash →
      ∀ query ∈ (run.closed (deps20 S)).trace fs hash,
        positions20 pub fs query = positions20 pub other query :=
  table20.positions_alike bits run

end Positions

section Hit

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {L B C S D : ℕ} {zMax rice : ℕ}
  {pubV : Public} {proof : ByteArray} {messages : Array Message}
  {fs : Sponge.Base L B C → Sponge.Y S C} {hash : Sponge.Str D → Bytes 32}
  {tLast : ℕ → Rq Key20.terminal.innerDegree} {eLast : Rq Key20.terminal.innerDegree}

/-- For an accepted proof of `layout20`: the public input of `resolveAt` has the work bits of
the model, and the events before the squeeze of the work of each stage `k < 473` of the run of
the verifier are the events of the stage `k` of the proof for the answers of the table `fs`. -/
theorem stage20_of_accepted (layout : pubV.layout = layout20 zMax rice)
    (accepted : verifyProof (pubV.withOracles fs hash) proof = .verdict .accept) {rest : ℕ}
    (decoded : decode (pubV.withOracles fs hash).sealed.ops proof = .ok (messages, rest))
    {k : ℕ} (inside : k < 473) :
    Bits20 (pubV.withSponge Duplex.empty).sealed ∧
      Stage20 ((pubV.withSponge Duplex.empty).sealed.reideal (some (answerOf fs)))
        (eventsAt20 (pubV.withOracles fs hash).sealed proof messages k) k proof messages :=
  table20.stage_of_accepted ⟨zMax, rice, layout⟩ accepted decoded inside

/-- For an accepted proof of `layout20` and last blocks `Last20`: the digest in the state before
the work of each stage `k ≥ 379` has the bytes of the table `hash` at the digest input of the
last block of `t`, and the digest of each stage `k ≥ 472` has those at the digest input of the
last block of `e`. -/
theorem digestAt20_hash (layout : pubV.layout = layout20 zMax rice)
    (accepted : verifyProof (pubV.withOracles fs hash) proof = .verdict .accept)
    (fits : 4128 ≤ D)
    (last : Last20 (E := E) (pubV.withOracles fs hash).sealed proof messages tLast eLast) :
    (∀ k, 379 ≤ k →
      tDigestAt ((pubV.withSponge Duplex.empty).sealed.reideal (some (answerOf fs))) proof
          messages k =
        Bytes.array (hash (strOf (tInput Key20.terminal tLast)
          ((size_tInput20 tLast).trans_le fits)))) ∧
      ∀ k, 472 ≤ k →
        eDigestAt ((pubV.withSponge Duplex.empty).sealed.reideal (some (answerOf fs))) proof
            messages k =
          Bytes.array (hash (strOf (eInput eLast)
            ((size_eInput20 eLast).trans_le (Nat.le_trans (by decide) fits)))) :=
  (pages20 E).digestAt_hash ⟨zMax, rice, layout⟩ accepted fits last

/-- For an accepted proof of `layout20` and last blocks `Last20`: the answer of the digest
oracle for the last block of `t` is in the digest positions of the key of each stage
`379 ≤ k < 473`, and the answer for the last block of `e` is in those of the key of the stage
472. -/
theorem positions20_hit (layout : pubV.layout = layout20 zMax rice)
    (accepted : verifyProof (pubV.withOracles fs hash) proof = .verdict .accept) {rest : ℕ}
    (decoded : decode (pubV.withOracles fs hash).sealed.ops proof = .ok (messages, rest))
    (fits : 4128 ≤ D)
    (last : Last20 (E := E) (pubV.withOracles fs hash).sealed proof messages tLast eLast)
    {k : ℕ} (inside : k < 473) {base : Sponge.Base L B C}
    (events : base.events = eventsAt20 (pubV.withOracles fs hash).sealed proof messages k) :
    (379 ≤ k →
      hash (strOf (tInput Key20.terminal tLast) ((size_tInput20 tLast).trans_le fits)) ∈
        positions20 (D := D) (pubV.withSponge Duplex.empty).sealed fs (.inl base)) ∧
      (472 ≤ k →
        hash (strOf (eInput eLast)
            ((size_eInput20 eLast).trans_le (Nat.le_trans (by decide) fits))) ∈
          positions20 (D := D) (pubV.withSponge Duplex.empty).sealed fs (.inl base)) :=
  (pages20 E).positions_hit ⟨zMax, rice, layout⟩ accepted decoded fits last inside events

/-- The hypotheses `tListed` and `eListed` of `resolveWith20_eq` for the key of a stage of an
accepted proof, with the record of the digest queries before a query of this key: with no bad
event for `positions20`, the record has the digest input of the last block of `t` for
`379 ≤ k` and that of the last block of `e` for `472 ≤ k`, each with the digest of the proof,
and no other input with this digest. -/
theorem record20_of_fresh {Output : Type} (layout : pubV.layout = layout20 zMax rice)
    (accepted : verifyProof (pubV.withOracles fs hash) proof = .verdict .accept) {rest : ℕ}
    (decoded : decode (pubV.withOracles fs hash).sealed.ops proof = .ok (messages, rest))
    (fits : 4128 ≤ D)
    (last : Last20 (E := E) (pubV.withOracles fs hash).sealed proof messages tLast eLast)
    {k : ℕ} (inside : k < 473) {base : Sponge.Base L B C}
    (events : base.events = eventsAt20 (pubV.withOracles fs hash).sealed proof messages k)
    {run : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) Output}
    (unique : ¬ Digest.Run.Collided fs hash run)
    (fresh : ¬ Digest.Run.Guessed fs (positions20 (pubV.withSponge Duplex.empty).sealed fs)
      hash run)
    (tAsked : Sum.inr (strOf (tInput Key20.terminal tLast)
      ((size_tInput20 tLast).trans_le fits)) ∈ run.trace fs hash)
    (eAsked : Sum.inr (strOf (eInput eLast)
      ((size_eInput20 eLast).trans_le (Nat.le_trans (by decide) fits))) ∈ run.trace fs hash)
    {pre post : List (Sponge.Base L B C ⊕ Sponge.Str D)}
    (parts : run.trace fs hash = pre ++ Sum.inl base :: post) :
    (379 ≤ k →
      (tInput Key20.terminal tLast,
          tDigestAt ((pubV.withSponge Duplex.empty).sealed.reideal (some (answerOf fs))) proof
            messages k) ∈ recordOf (Simulate.recorded hash pre) ∧
        ∀ input,
          (input, tDigestAt ((pubV.withSponge Duplex.empty).sealed.reideal
            (some (answerOf fs))) proof messages k) ∈ recordOf (Simulate.recorded hash pre) →
          input = tInput Key20.terminal tLast) ∧
      (472 ≤ k →
        (eInput eLast,
            eDigestAt ((pubV.withSponge Duplex.empty).sealed.reideal (some (answerOf fs))) proof
              messages k) ∈ recordOf (Simulate.recorded hash pre) ∧
          ∀ input,
            (input, eDigestAt ((pubV.withSponge Duplex.empty).sealed.reideal
              (some (answerOf fs))) proof messages k) ∈ recordOf (Simulate.recorded hash pre) →
            input = eInput eLast) :=
  (pages20 E).record_of_fresh ⟨zMax, rice, layout⟩ accepted decoded fits last inside events unique
    fresh tAsked eAsked parts

end Hit

end NightstreamFPrime.Spec.Compression.Akita.Replay
