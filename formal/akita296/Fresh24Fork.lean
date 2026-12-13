import Fresh24Queries
import NightstreamFPrime.Spec.Compression.Akita.Replay.SpongeFree

/-! W24 fork addresses under replay with a second oracle, using SuperNeo #296
`Replay.SpongeFree.stateBefore_reideal` (Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24

open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Compression.Lib
open Replayer

variable {L B C S D zMax rice : ℕ} (pub : Public)
  (fs fs' : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32)
  {proof other : ByteArray} {messages messages' : Array Message} {rest rest' : ℕ}

theorem forkQuery (layout : pub.layout = layout24 zMax rice) (k : Fin 493)
    (left : verifyProof (pub.withOracles fs hash) proof = .verdict .accept)
    (right : verifyProof (pub.withOracles fs' hash) other = .verdict .accept)
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (decoded' : decode pub.ops other = .ok (messages', rest'))
    (pages : ∀ j ≤ k.val, stagePage pub proof messages j = stagePage pub other messages' j)
    (earlier : AgreeOn (stageEvents (pub.withOracles fs hash).sealed proof messages k)
      (Sponge.answerOf fs) (Sponge.answerOf fs')) :
    ∃ base : Sponge.Base L B C,
      base.events = stageEvents (pub.withOracles fs hash).sealed proof messages k ∧
      base.events = stageEvents (pub.withOracles fs' hash).sealed other messages' k ∧
      Sum.inl base ∈ (verifierRun pub proof).trace fs hash ∧
      Sum.inl base ∈ (verifierRun pub other).trace fs' hash := by
  let p := (pub.withOracles fs hash).sealed
  let p' := (pub.withOracles fs' hash).sealed
  have ranBefore (table : Sponge.Base L B C → Sponge.Y S C) (bytes : ByteArray)
      (ms : Array Message) (n : ℕ) (acc : verifyProof (pub.withOracles table hash) bytes = .verdict .accept)
      (dec : decode pub.ops bytes = .ok (ms, n)) :=
    runFrom_take_ok _ bytes ms _ (stageCut k) _
      ((replay_none_iff _ _ _ _).mp (replay_of_accepted pub bytes table hash acc dec).2.2)
  have before := stateBefore_reideal (pub := p) proof messages (a := Sponge.answerOf fs)
    rfl (stageCut k) (ranBefore fs proof messages rest left decoded)
    (earlier.suffix (List.suffix_append _ _))
  have moved : stageEvents p' proof messages k = stageEvents p proof messages k := by
    unfold stageEvents
    have ev := congrArg (fun s : Replayer => s.sponge.events) before.2
    exact congrArg (fun events => _ ++ events) ev
  have same := prefixDeterminesStage (pub := p') k.isLt
    (ReadsFrom.take _ 0 _ (decode_from decoded)) (ReadsFrom.take _ 0 _ (decode_from decoded'))
    before.1 (ranBefore fs' other messages' rest' right decoded') pages
  obtain ⟨b, hb, asked⟩ := stageWasQueried pub proof fs hash layout left decoded k.isLt
  obtain ⟨b', hb', asked'⟩ := stageWasQueried pub other fs' hash layout right decoded' k.isLt
  have eqEvents := hb.trans (moved.symm.trans same.2)
  have eq := Sponge.Base.events_injective (eqEvents.trans hb'.symm)
  exact ⟨b, hb, eqEvents, asked, eq ▸ asked'⟩

theorem forkAtQuery (layout : pub.layout = layout24 zMax rice) (k : Fin 493)
    (base : Sponge.Base L B C) (address : base.events =
      stageEvents (pub.withOracles fs hash).sealed proof messages k)
    (elsewhere : ∀ b, b ≠ base → fs b = fs' b)
    (left : verifyProof (pub.withOracles fs hash) proof = .verdict .accept)
    (right : verifyProof (pub.withOracles fs' hash) other = .verdict .accept)
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (decoded' : decode pub.ops other = .ok (messages', rest'))
    (pages : ∀ j ≤ k.val, stagePage pub proof messages j = stagePage pub other messages' j) :
    base.events = stageEvents (pub.withOracles fs' hash).sealed other messages' k ∧
      Sum.inl base ∈ (verifierRun pub proof).trace fs hash ∧
      Sum.inl base ∈ (verifierRun pub other).trace fs' hash := by
  obtain ⟨queried, first, second, asks, asks'⟩ :=
    forkQuery pub fs fs' hash layout k left right decoded decoded' pages (by
      rw [← address]
      apply agreeOn_answerOf
      intro before count b sub history split
      apply elsewhere b
      rintro rfl
      have h := List.IsSuffix.length_le history
      rw [(Sponge.split_eq_some.mp split).1] at h
      simp at h)
  obtain rfl := Sponge.Base.events_injective (first.trans address.symm)
  exact ⟨second, asks, asks'⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.forkQuery
#audit_axioms ProtogaLattice.Akita.Fresh24.forkAtQuery
end ProtogaLattice.Akita.Fresh24
