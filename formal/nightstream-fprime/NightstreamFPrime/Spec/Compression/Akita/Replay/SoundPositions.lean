import NightstreamFPrime.Spec.Compression.Akita.Replay.SoundWire

/-! The digest positions of a sponge key of a schedule, and the record facts that follow from "no
bad event" (Akita, ePrint 2026/1983, revision of 2026-11-23, Lemma 10.47, the paragraphs
"Simulation" and "Acceptance", with (213); `docs/akita-work/w22/design.md`, the section "The
assembly"; `Akita/Digest.lean`, `Replay/SoundModel.lean`, `Replay/SoundFree.lean`,
`Replay/SoundGame.lean`, `Replay/SoundClosed.lean`, `Replay/SoundDigest.lean`).

- `Simulate.recorded_of_unique`: with no collision, the record of all the digest queries has one
  input for the answer of each digest query.
- `Simulate.recorded_of_fresh`: with no bad event, a digest query whose answer is in a digest
  position of a sponge query is in the record of the digest queries before this sponge query,
  and the record has no other input with this answer.
- `Script.positions pub fs`: the digest positions of a query for the table `fs` of the sponge. A
  key with the events of a stage `k` has the digest of the last block of `t` for `tFirst ≤ k` and
  the digest of the last block of `e` for `n - 1 ≤ k`. `Script.length_positions`: at most two
  strings. `Script.positions_local` is the hypothesis `local_` of `Digest.Run.closed_alike`, and
  `Script.positions_alike` is the hypothesis `alike` of `Simulate.oracleDeps_closed_bad_le`
  (`Replay/SoundCount.lean`).
- `Script.stage_of_accepted`, `Paged.digestAt_hash`, `Paged.positions_hit`: for an accepted proof,
  the key of each stage has the stage of the proof, and the digests of the table `hash` for the
  last blocks `Last` are in its digest positions.
- `Paged.record_of_fresh`: the hypotheses `tListed` and `eListed` of `resolveWith_eq` for the
  record of the digest queries before the query of the key of a stage.
- `Script.positionsOf key`: the digest positions for a public input of the events of the key.
  `positionsOf_alike`, `Paged.positionsOf_hit`, `Paged.record_of_freshOf` are the facts above for
  the members `Paged.Members`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate

open NightstreamFPrime.Spec.Compression.Akita

variable {Fs Y Msg Dig Output : Type}

theorem mem_recorded {hash : Msg → Dig} {queries : List (Fs ⊕ Msg)} {message : Msg}
    {digest : Dig} :
    (message, digest) ∈ recorded hash queries ↔
      Sum.inr message ∈ queries ∧ digest = hash message := by
  unfold recorded
  rw [List.mem_reverse, List.mem_filterMap]
  constructor
  · rintro ⟨query, member, mapped⟩
    cases query with
    | inl point => simp at mapped
    | inr asked =>
        have pair : (asked, hash asked) = (message, digest) := Option.some.inj mapped
        obtain ⟨first, second⟩ := Prod.mk.inj pair
        rw [← first, ← second]
        exact ⟨member, rfl⟩
  · rintro ⟨member, value⟩
    rw [value]
    exact ⟨Sum.inr message, member, rfl⟩

/-- With no collision, the record of all the digest queries has one input for the answer of each
digest query. -/
theorem recorded_of_unique [DecidableEq Msg] {fs : Fs → Y} {hash : Msg → Dig}
    {run : Digest.Run Fs Y Msg Dig Output} (unique : ¬ Digest.Run.Collided fs hash run)
    {message : Msg} (opened : Sum.inr message ∈ run.trace fs hash) :
    (message, hash message) ∈ recorded hash (run.trace fs hash) ∧
      ∀ other, (other, hash message) ∈ recorded hash (run.trace fs hash) → other = message := by
  refine ⟨mem_recorded.mpr ⟨opened, rfl⟩, fun other listed => ?_⟩
  obtain ⟨member, same⟩ := mem_recorded.mp listed
  by_contra different
  exact unique ⟨other, member, message, opened, different, same.symm⟩

/-- With no bad event, a digest query `message` whose answer is in a digest position of a query
`point` to `H_FS` is in the record of the digest queries before `point`, and this record has no
other input with this answer (Akita Lemma 10.47, the paragraph "Acceptance"). -/
theorem recorded_of_fresh [DecidableEq Msg] {fs : Fs → Y} {hash : Msg → Dig}
    {run : Digest.Run Fs Y Msg Dig Output} (positions : Fs ⊕ Msg → List Dig)
    (unique : ¬ Digest.Run.Collided fs hash run)
    (fresh : ¬ Digest.Run.Guessed fs positions hash run) {message : Msg}
    (opened : Sum.inr message ∈ run.trace fs hash) {pre post : List (Fs ⊕ Msg)} {point : Fs}
    (parts : run.trace fs hash = pre ++ Sum.inl point :: post)
    (hit : hash message ∈ positions (.inl point)) :
    (message, hash message) ∈ recorded hash pre ∧
      ∀ other, (other, hash message) ∈ recorded hash pre → other = message := by
  obtain ⟨single, later, split, asked, clean⟩ :=
    Digest.Run.preimage fs positions unique fresh opened
  have early : run.upTo fs hash message <+: pre := by
    refine List.prefix_of_prefix_length_le ⟨later, split.symm⟩ ⟨_, parts.symm⟩ ?_
    by_contra long
    have next : pre ++ [Sum.inl point] <+: run.upTo fs hash message :=
      List.prefix_of_prefix_length_le
        ⟨post, by rw [parts, List.append_assoc, List.singleton_append]⟩ ⟨later, split.symm⟩
        (by rw [List.length_append, List.length_singleton]; omega)
    exact clean (Sum.inl point) (next.subset (by simp)) hit
  refine ⟨mem_recorded.mpr ⟨early.subset asked, rfl⟩, fun other listed => ?_⟩
  obtain ⟨member, same⟩ := mem_recorded.mp listed
  exact single other (by rw [parts]; exact List.mem_append_left _ member) same.symm

end NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open Sponge (answerOf spongeOf)
open Replayer

section Bytes

open scoped Classical in
/-- The string of 32 bytes with the bytes `digest`, and no string when `digest` does not have
32 bytes. -/
noncomputable def bytes32 (digest : ByteArray) : List (Bytes 32) :=
  if found : ∃ u : Bytes 32, Bytes.array u = digest then [Classical.choose found] else []

theorem bytes32_array (u : Bytes 32) : bytes32 (Bytes.array u) = [u] := by
  have found : ∃ v : Bytes 32, Bytes.array v = Bytes.array u := ⟨u, rfl⟩
  unfold bytes32
  rw [dite_eq_left found]
  exact congrArg (fun v => [v]) (Bytes.array_injective (Classical.choose_spec found))

theorem length_bytes32 (digest : ByteArray) : (bytes32 digest).length ≤ 1 := by
  unfold bytes32
  split
  · exact Nat.le_refl 1
  · exact Nat.zero_le 1

end Bytes

section Record

variable {D : ℕ}

/-- A record with one input for a digest, as byte arrays. -/
theorem recordOf_single {record : List (Sponge.Str D × Bytes 32)} {message : Sponge.Str D}
    {digest : Bytes 32} (listed : (message, digest) ∈ record)
    (single : ∀ other, (other, digest) ∈ record → other = message) :
    (message.array, Bytes.array digest) ∈ recordOf record ∧
      ∀ input, (input, Bytes.array digest) ∈ recordOf record → input = message.array := by
  refine ⟨List.mem_map.mpr ⟨(message, digest), listed, rfl⟩, fun input member => ?_⟩
  obtain ⟨⟨other, value⟩, inside, mapped⟩ := List.mem_map.mp member
  obtain ⟨first, second⟩ := Prod.mk.inj mapped
  have equal : value = digest := Bytes.array_injective second
  rw [equal] at inside
  exact first.symm.trans (congrArg Sponge.Str.array (single other inside))

end Record

namespace Script

variable (M : Script)

section Positions

variable {L B C S D : ℕ} {pub : Public} {proof : ByteArray} {messages : Array Message}

/-- The strings in the digest positions of the key of the stage `k` of a proof: the digest of
the last block of `t` for `tFirst ≤ k`, then the digest of the last block of `e` for `(n - 1) ≤ k`. -/
noncomputable def stageDigests (pub : Public) (proof : ByteArray) (messages : Array Message)
    (k : ℕ) : List (Bytes 32) :=
  (if M.tFirst ≤ k then bytes32 (M.tDigestAt pub proof messages k) else []) ++
    if (M.n - 1) ≤ k then bytes32 (M.eDigestAt pub proof messages k) else []

theorem length_stageDigests (pub : Public) (proof : ByteArray) (messages : Array Message)
    (k : ℕ) : (M.stageDigests pub proof messages k).length ≤ 2 := by
  have first :
      (if M.tFirst ≤ k then bytes32 (M.tDigestAt pub proof messages k) else []).length ≤ 1 := by
    split
    · exact length_bytes32 _
    · exact Nat.zero_le 1
  have second :
      (if (M.n - 1) ≤ k then bytes32 (M.eDigestAt pub proof messages k) else []).length ≤ 1 := by
    split
    · exact length_bytes32 _
    · exact Nat.zero_le 1
  unfold Script.stageDigests
  rw [List.length_append]
  omega

open scoped Classical in
/-- The strings in the digest positions of the key `base` for the table `fs`: those of a chosen
stage and proof with the events of `base`, and no string when no such stage exists. -/
noncomputable def keyDigests (pub : Public) (fs : Sponge.Base L B C → Sponge.Y S C)
    (base : Sponge.Base L B C) : List (Bytes 32) :=
  if found : ∃ stage : ℕ × ByteArray × Array Message,
      M.Stage (pub.reideal (some (answerOf fs))) base.events stage.1 stage.2.1 stage.2.2 then
    M.stageDigests (pub.reideal (some (answerOf fs))) (Classical.choose found).2.1
      (Classical.choose found).2.2 (Classical.choose found).1
  else []

/-- The strings in the digest positions of a query, for the table `fs` of the sponge (Akita
Lemma 10.47, `V_o = 2` in (213)): `keyDigests` for a key, and no string for a digest
query. -/
noncomputable def positions (pub : Public) (fs : Sponge.Base L B C → Sponge.Y S C) :
    Sponge.Base L B C ⊕ Sponge.Str D → List (Bytes 32) :=
  Sum.elim (M.keyDigests pub fs) fun _ => []

theorem positions_inr (pub : Public) (fs : Sponge.Base L B C → Sponge.Y S C)
    (message : Sponge.Str D) : M.positions pub fs (.inr message) = [] := rfl

theorem length_positions (pub : Public) (fs : Sponge.Base L B C → Sponge.Y S C)
    (base : Sponge.Base L B C) : (M.positions (D := D) pub fs (.inl base)).length ≤ 2 := by
  show (M.keyDigests pub fs base).length ≤ 2
  unfold Script.keyDigests
  split
  · exact M.length_stageDigests _ _ _ _
  · exact Nat.zero_le 2

/-- With a work bit or more in each stage, the digest positions of a key with the events of a
stage of a proof have the digests of this stage and this proof. -/
theorem positions_stage (bits : M.Bits pub) {fs : Sponge.Base L B C → Sponge.Y S C}
    {base : Sponge.Base L B C} {k : ℕ}
    (stage : M.Stage (pub.reideal (some (answerOf fs))) base.events k proof messages) :
    M.positions (D := D) pub fs (.inl base) =
      M.stageDigests (pub.reideal (some (answerOf fs))) proof messages k := by
  have found : ∃ stage : ℕ × ByteArray × Array Message,
      M.Stage (pub.reideal (some (answerOf fs))) base.events stage.1 stage.2.1 stage.2.2 :=
    ⟨(k, proof, messages), stage⟩
  have chosen := Classical.choose_spec found
  have bits' : M.Bits (pub.reideal (some (answerOf fs))) := bits
  have index : (Classical.choose found).1 = k := M.stage_unique bits' chosen stage
  show M.keyDigests pub fs base = _
  unfold Script.keyDigests
  rw [dite_eq_left found]
  generalize Classical.choose found = w at chosen index ⊢
  obtain ⟨k', proof', messages'⟩ := w
  dsimp only at chosen index ⊢
  subst index
  obtain ⟨t, e⟩ := M.digest_causal chosen stage
  unfold Script.stageDigests
  rw [t, e]

/-- The digest positions of a key read the table of the sponge only at the keys of `deps`. -/
theorem positions_local (bits : M.Bits pub) {fs other : Sponge.Base L B C → Sponge.Y S C}
    {base : Sponge.Base L B C} (same : ∀ key ∈ deps S base, fs key = other key) :
    M.positions (D := D) pub fs (.inl base) = M.positions (D := D) pub other (.inl base) := by
  have agree : AgreeOn base.events (answerOf fs) (answerOf other) :=
    agreeOn_answerOf fun before count key sub inside found =>
      same key (mem_depsOf S inside found)
  have ideal : (pub.reideal (some (answerOf fs))).sponge.ideal = some (answerOf fs) := rfl
  by_cases found : ∃ stage : ℕ × ByteArray × Array Message,
      M.Stage (pub.reideal (some (answerOf fs))) base.events stage.1 stage.2.1 stage.2.2
  · obtain ⟨⟨k, proof, messages⟩, staged⟩ := found
    have stage : M.Stage (pub.reideal (some (answerOf fs))) base.events k proof messages := staged
    have moved : M.Stage (pub.reideal (some (answerOf other))) base.events k proof messages :=
      M.stage_reideal (pub := pub.reideal (some (answerOf fs))) ideal agree stage
    rw [M.positions_stage bits stage, M.positions_stage bits moved]
    obtain ⟨inside, -, ran, events⟩ := stage
    have suffix := M.stateBefore_suffix (pub.reideal (some (answerOf fs))) proof messages
      (Nat.le_refl k) inside ran
    rw [events] at suffix
    have digests := M.digestAt_reideal (pub := pub.reideal (some (answerOf fs))) ideal ran
      (agree.suffix suffix)
    have t : M.tDigestAt (pub.reideal (some (answerOf other))) proof messages k =
        M.tDigestAt (pub.reideal (some (answerOf fs))) proof messages k := digests.1
    have e : M.eDigestAt (pub.reideal (some (answerOf other))) proof messages k =
        M.eDigestAt (pub.reideal (some (answerOf fs))) proof messages k := digests.2
    unfold Script.stageDigests
    rw [t, e]
  · have missing : ¬∃ stage : ℕ × ByteArray × Array Message,
        M.Stage (pub.reideal (some (answerOf other))) base.events stage.1 stage.2.1 stage.2.2 := by
      rintro ⟨⟨k, proof, messages⟩, stage⟩
      exact found ⟨(k, proof, messages),
        M.stage_of_reideal (pub := pub.reideal (some (answerOf fs))) ideal agree stage⟩
    show M.keyDigests pub fs base = M.keyDigests pub other base
    unfold Script.keyDigests
    rw [dite_eq_right found, dite_eq_right missing]

/-- The digest positions of a query for a public input `key events` that is a function of the
events of the key: `positions` of `key base.events` for a key `base`. -/
noncomputable def positionsOf (key : List Duplex.Event → Public)
    (fs : Sponge.Base L B C → Sponge.Y S C) : Sponge.Base L B C ⊕ Sponge.Str D → List (Bytes 32) :=
  Sum.elim (fun base => M.keyDigests (key base.events) fs base) fun _ => []

theorem positions_eq_positionsOf (pub : Public) :
    M.positions (L := L) (B := B) (C := C) (S := S) (D := D) pub =
      M.positionsOf (fun _ => pub) :=
  rfl

theorem positionsOf_inl (key : List Duplex.Event → Public) (fs : Sponge.Base L B C → Sponge.Y S C)
    (base : Sponge.Base L B C) :
    M.positionsOf (D := D) key fs (.inl base) =
      M.positions (D := D) (key base.events) fs (.inl base) := by
  unfold Script.positionsOf Script.positions
  rw [Sum.elim_inl, Sum.elim_inl]

/-- The hypothesis `alike` of `Simulate.oracleDeps_closed_bad_le` for `positionsOf` and each
closed run. -/
theorem positionsOf_alike {Output : Type} {key : List Duplex.Event → Public}
    (bits : ∀ events, M.Bits (key events))
    (run : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) Output) :
    ∀ (fs other : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32),
      (run.closed (deps S)).answered fs hash = (run.closed (deps S)).answered other hash →
      ∀ query ∈ (run.closed (deps S)).trace fs hash,
        M.positionsOf key fs query = M.positionsOf key other query :=
  fun fs other hash same =>
    Digest.Run.closed_alike (deps S) (deps_closed S) (M.positionsOf key)
      (fun fs' other' point equal => (M.positionsOf_inl key fs' point).trans
        ((M.positions_local (pub := key point.events) (base := point) (bits point.events)
          equal).trans (M.positionsOf_inl key other' point).symm))
      (fun _ _ => rfl) run fs other hash same

/-- The hypothesis `alike` of `Simulate.oracleDeps_closed_bad_le` for `positions` and each
closed run. -/
theorem positions_alike {Output : Type} (bits : M.Bits pub)
    (run : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) Output) :
    ∀ (fs other : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32),
      (run.closed (deps S)).answered fs hash = (run.closed (deps S)).answered other hash →
      ∀ query ∈ (run.closed (deps S)).trace fs hash,
        M.positions pub fs query = M.positions pub other query :=
  M.positionsOf_alike (key := fun _ => pub) (fun _ => bits) run

end Positions

section Hit

variable {L B C S D : ℕ} {pubV : Public} {proof : ByteArray} {messages : Array Message}
  {fs : Sponge.Base L B C → Sponge.Y S C} {hash : Sponge.Str D → Bytes 32}

/-- For an accepted proof of the schedule: the public input of `resolveAt` has the work bits of
the model, and the events before the squeeze of the work of each stage `k < n` of the run of
the verifier are the events of the stage `k` of the proof for the answers of the table `fs`. -/
theorem stage_of_accepted (layout : M.Fits pubV.layout)
    (accepted : verifyOpen (pubV.withOracles fs hash) proof = .verdict .accept) {rest : ℕ}
    (decoded : decode (pubV.withOracles fs hash).ops proof = .ok (messages, rest))
    {k : ℕ} (inside : k < M.n) :
    M.Bits (pubV.withSponge Duplex.empty) ∧
      M.Stage ((pubV.withSponge Duplex.empty).reideal (some (answerOf fs)))
        (M.eventsAt (pubV.withOracles fs hash) proof messages k) k proof messages := by
  obtain ⟨-, scripted, none_⟩ := replay_of_accepted pubV proof fs hash accepted decoded
  have ran := (replay_none_iff _ _ _ _).mp none_
  have bits : M.Bits (pubV.withOracles fs hash) := M.bits_of_scripted layout scripted
  have upto := runFrom_take_ok _ proof messages _
    (M.stageIndex (pubV.withOracles fs hash) k) _ ran
  have layoutR : M.Fits (((pubV.withSponge Duplex.empty).reideal
      (some (answerOf fs)))).layout := layout
  have stage : M.Stage (((pubV.withSponge Duplex.empty).reideal
      (some (answerOf fs))).withDigest (digestOf hash))
      (M.eventsAt (pubV.withOracles fs hash) proof messages k) k proof messages :=
    ⟨inside, ⟨rest, decoded⟩, upto, rfl⟩
  exact ⟨bits, (M.stage_withDigest ((pubV.withSponge Duplex.empty).reideal
    (some (answerOf fs))) (digestOf hash) layoutR _ k proof messages).mp stage⟩

end Hit

end Script

namespace Paged

variable (M : Paged)

section Hit

variable {L B C S D : ℕ} {pubV : Public} {proof : ByteArray} {messages : Array Message}
  {fs : Sponge.Base L B C → Sponge.Y S C} {hash : Sponge.Str D → Bytes 32}
  {tLast : ℕ → Rq Common.terminal.innerDegree} {eLast : Rq Common.terminal.innerDegree}

/-- For an accepted proof of the schedule and last blocks `Last`: the digest in the state before
the work of each stage `k ≥ tFirst` has the bytes of the table `hash` at the digest input of the
last block of `t`, and the digest of each stage `k ≥ (n - 1)` has those at the digest input of the
last block of `e`. -/
theorem digestAt_hash (layout : M.Fits pubV.layout)
    (accepted : verifyOpen (pubV.withOracles fs hash) proof = .verdict .accept)
    (fits : 4128 ≤ D)
    (last : M.Last (pubV.withOracles fs hash) proof messages tLast eLast) :
    (∀ k, M.tFirst ≤ k →
      M.tDigestAt ((pubV.withSponge Duplex.empty).reideal (some (answerOf fs))) proof
          messages k =
        Bytes.array (hash (strOf (tInput Common.terminal tLast)
          ((size_tInput_terminal tLast).trans_le fits)))) ∧
      ∀ k, (M.n - 1) ≤ k →
        M.eDigestAt ((pubV.withSponge Duplex.empty).reideal (some (answerOf fs))) proof
            messages k =
          Bytes.array (hash (strOf (eInput eLast)
            ((size_eInput_terminal eLast).trans_le (Nat.le_trans (by decide) fits)))) := by
  have ran := ((verifyOpen_accept_iff _ _).mp accepted).2
  have layoutA : M.Fits ((pubV.withOracles fs hash)).layout := layout
  have layoutR : M.Fits (((pubV.withSponge Duplex.empty).reideal
      (some (answerOf fs)))).layout := layout
  have digestA : (pubV.withOracles fs hash).digest = digestOf hash := rfl
  have tA : ∀ k, M.tDigestAt (pubV.withOracles fs hash) proof messages k =
      M.tDigestAt ((pubV.withSponge Duplex.empty).reideal (some (answerOf fs))) proof
        messages k := fun k =>
    M.tDigestAt_withDigest ((pubV.withSponge Duplex.empty).reideal (some (answerOf fs)))
      (digestOf hash) proof messages layoutR k
  have eA : ∀ k, M.eDigestAt (pubV.withOracles fs hash) proof messages k =
      M.eDigestAt ((pubV.withSponge Duplex.empty).reideal (some (answerOf fs))) proof
        messages k := fun k =>
    M.eDigestAt_withDigest ((pubV.withSponge Duplex.empty).reideal (some (answerOf fs)))
      (digestOf hash) proof messages layoutR k
  obtain ⟨t, e⟩ := M.digest_of_last layoutA ran last
  refine ⟨fun k late => ?_, fun k late => ?_⟩
  · have step := t k late
    rw [digestA, digestOf_short hash ((size_tInput_terminal tLast).trans_le fits), tA k] at step
    exact step.symm
  · have step := e k late
    rw [digestA, digestOf_short hash
      ((size_eInput_terminal eLast).trans_le (Nat.le_trans (by decide) fits)), eA k] at step
    exact step.symm

/-- For an accepted proof of the schedule and last blocks `Last`: the answer of the digest
oracle for the last block of `t` is in the digest positions of the key of each stage
`tFirst ≤ k < n`, and the answer for the last block of `e` is in those of the key of the stage
(n - 1). -/
theorem positions_hit (layout : M.Fits pubV.layout)
    (accepted : verifyOpen (pubV.withOracles fs hash) proof = .verdict .accept) {rest : ℕ}
    (decoded : decode (pubV.withOracles fs hash).ops proof = .ok (messages, rest))
    (fits : 4128 ≤ D)
    (last : M.Last (pubV.withOracles fs hash) proof messages tLast eLast)
    {k : ℕ} (inside : k < M.n) {base : Sponge.Base L B C}
    (events : base.events = M.eventsAt (pubV.withOracles fs hash) proof messages k) :
    (M.tFirst ≤ k →
      hash (strOf (tInput Common.terminal tLast) ((size_tInput_terminal tLast).trans_le fits)) ∈
        M.positions (D := D) (pubV.withSponge Duplex.empty) fs (.inl base)) ∧
      ((M.n - 1) ≤ k →
        hash (strOf (eInput eLast)
            ((size_eInput_terminal eLast).trans_le (Nat.le_trans (by decide) fits))) ∈
          M.positions (D := D) (pubV.withSponge Duplex.empty) fs (.inl base)) := by
  obtain ⟨bits, stage⟩ := M.stage_of_accepted layout accepted decoded inside
  rw [← events] at stage
  obtain ⟨t, e⟩ := M.digestAt_hash layout accepted fits last
  rw [M.positions_stage bits stage]
  unfold Script.stageDigests
  refine ⟨fun late => ?_, fun late => ?_⟩
  · rw [ite_eq_left late, t k late, bytes32_array]
    exact List.mem_append_left _ (List.mem_singleton.mpr rfl)
  · rw [ite_eq_left late, e k late, bytes32_array]
    exact List.mem_append_right _ (List.mem_singleton.mpr rfl)

/-- `positions_hit` for the digest positions `positionsOf` of the members `fam`, when the public
input of the accepted proof, with a sponge with no event, is a member. -/
theorem positionsOf_hit {base : Public} (fam : M.Members base)
    (member : fam.member (pubV.withSponge Duplex.empty)) (layout : M.Fits pubV.layout)
    (accepted : verifyOpen (pubV.withOracles fs hash) proof = .verdict .accept) {rest : ℕ}
    (decoded : decode (pubV.withOracles fs hash).ops proof = .ok (messages, rest))
    (fits : 4128 ≤ D)
    (last : M.Last (pubV.withOracles fs hash) proof messages tLast eLast)
    {k : ℕ} (inside : k < M.n) {base' : Sponge.Base L B C}
    (events : base'.events = M.eventsAt (pubV.withOracles fs hash) proof messages k) :
    (M.tFirst ≤ k →
      hash (strOf (tInput Common.terminal tLast) ((size_tInput_terminal tLast).trans_le fits)) ∈
        M.positionsOf (D := D) fam.key fs (.inl base')) ∧
      ((M.n - 1) ≤ k →
        hash (strOf (eInput eLast)
            ((size_eInput_terminal eLast).trans_le (Nat.le_trans (by decide) fits))) ∈
          M.positionsOf (D := D) fam.key fs (.inl base')) := by
  obtain ⟨-, stage⟩ := M.stage_of_accepted layout accepted decoded inside
  have keyed := fam.key_stage member stage
  rw [← events] at keyed
  have moved : M.positionsOf (D := D) fam.key fs (.inl base') =
      M.positions (D := D) (pubV.withSponge Duplex.empty) fs (.inl base') := by
    rw [M.positionsOf_inl, keyed]
  rw [moved]
  exact M.positions_hit layout accepted decoded fits last inside events

/-- The hypotheses `tListed` and `eListed` of `resolveWith_eq` for the key of a stage of an
accepted proof, with the record of the digest queries before a query of this key: with no bad
event for the digest positions `positionsOf` of the members `fam`, of which the public input of
the proof with a sponge with no event is a member, the record has the digest input of the last
block of `t` for `tFirst ≤ k` and that of the last block of `e` for `(n - 1) ≤ k`, each with the
digest of the proof, and no other input with this digest. -/
theorem record_of_freshOf {Output : Type} {base : Public} (fam : M.Members base)
    (member : fam.member (pubV.withSponge Duplex.empty)) (layout : M.Fits pubV.layout)
    (accepted : verifyOpen (pubV.withOracles fs hash) proof = .verdict .accept) {rest : ℕ}
    (decoded : decode (pubV.withOracles fs hash).ops proof = .ok (messages, rest))
    (fits : 4128 ≤ D)
    (last : M.Last (pubV.withOracles fs hash) proof messages tLast eLast)
    {k : ℕ} (inside : k < M.n) {base' : Sponge.Base L B C}
    (events : base'.events = M.eventsAt (pubV.withOracles fs hash) proof messages k)
    {run : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) Output}
    (unique : ¬ Digest.Run.Collided fs hash run)
    (fresh : ¬ Digest.Run.Guessed fs (M.positionsOf fam.key fs) hash run)
    (tAsked : Sum.inr (strOf (tInput Common.terminal tLast)
      ((size_tInput_terminal tLast).trans_le fits)) ∈ run.trace fs hash)
    (eAsked : Sum.inr (strOf (eInput eLast)
      ((size_eInput_terminal eLast).trans_le (Nat.le_trans (by decide) fits))) ∈ run.trace fs hash)
    {pre post : List (Sponge.Base L B C ⊕ Sponge.Str D)}
    (parts : run.trace fs hash = pre ++ Sum.inl base' :: post) :
    (M.tFirst ≤ k →
      (tInput Common.terminal tLast,
          M.tDigestAt ((pubV.withSponge Duplex.empty).reideal (some (answerOf fs))) proof
            messages k) ∈ recordOf (Simulate.recorded hash pre) ∧
        ∀ input,
          (input, M.tDigestAt ((pubV.withSponge Duplex.empty).reideal
            (some (answerOf fs))) proof messages k) ∈ recordOf (Simulate.recorded hash pre) →
          input = tInput Common.terminal tLast) ∧
      ((M.n - 1) ≤ k →
        (eInput eLast,
            M.eDigestAt ((pubV.withSponge Duplex.empty).reideal (some (answerOf fs))) proof
              messages k) ∈ recordOf (Simulate.recorded hash pre) ∧
          ∀ input,
            (input, M.eDigestAt ((pubV.withSponge Duplex.empty).reideal
              (some (answerOf fs))) proof messages k) ∈ recordOf (Simulate.recorded hash pre) →
            input = eInput eLast) := by
  obtain ⟨tHit, eHit⟩ := M.positionsOf_hit fam member layout accepted decoded fits last inside
    events
  obtain ⟨t, e⟩ := M.digestAt_hash layout accepted fits last
  refine ⟨fun late => ?_, fun late => ?_⟩
  · obtain ⟨listed, single⟩ :=
      Simulate.recorded_of_fresh _ unique fresh tAsked parts (tHit late)
    have pair := recordOf_single listed single
    rw [array_strOf] at pair
    rw [t k late]
    exact pair
  · obtain ⟨listed, single⟩ :=
      Simulate.recorded_of_fresh _ unique fresh eAsked parts (eHit late)
    have pair := recordOf_single listed single
    rw [array_strOf] at pair
    rw [e k late]
    exact pair

/-- The hypotheses `tListed` and `eListed` of `resolveWith_eq` for the key of a stage of an
accepted proof, with the record of the digest queries before a query of this key: with no bad
event for `positions`, the record has the digest input of the last block of `t` for
`tFirst ≤ k` and that of the last block of `e` for `(n - 1) ≤ k`, each with the digest of the proof,
and no other input with this digest. -/
theorem record_of_fresh {Output : Type} (layout : M.Fits pubV.layout)
    (accepted : verifyOpen (pubV.withOracles fs hash) proof = .verdict .accept) {rest : ℕ}
    (decoded : decode (pubV.withOracles fs hash).ops proof = .ok (messages, rest))
    (fits : 4128 ≤ D)
    (last : M.Last (pubV.withOracles fs hash) proof messages tLast eLast)
    {k : ℕ} (inside : k < M.n) {base : Sponge.Base L B C}
    (events : base.events = M.eventsAt (pubV.withOracles fs hash) proof messages k)
    {run : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) Output}
    (unique : ¬ Digest.Run.Collided fs hash run)
    (fresh : ¬ Digest.Run.Guessed fs (M.positions (pubV.withSponge Duplex.empty) fs)
      hash run)
    (tAsked : Sum.inr (strOf (tInput Common.terminal tLast)
      ((size_tInput_terminal tLast).trans_le fits)) ∈ run.trace fs hash)
    (eAsked : Sum.inr (strOf (eInput eLast)
      ((size_eInput_terminal eLast).trans_le (Nat.le_trans (by decide) fits))) ∈ run.trace fs hash)
    {pre post : List (Sponge.Base L B C ⊕ Sponge.Str D)}
    (parts : run.trace fs hash = pre ++ Sum.inl base :: post) :
    (M.tFirst ≤ k →
      (tInput Common.terminal tLast,
          M.tDigestAt ((pubV.withSponge Duplex.empty).reideal (some (answerOf fs))) proof
            messages k) ∈ recordOf (Simulate.recorded hash pre) ∧
        ∀ input,
          (input, M.tDigestAt ((pubV.withSponge Duplex.empty).reideal
            (some (answerOf fs))) proof messages k) ∈ recordOf (Simulate.recorded hash pre) →
          input = tInput Common.terminal tLast) ∧
      ((M.n - 1) ≤ k →
        (eInput eLast,
            M.eDigestAt ((pubV.withSponge Duplex.empty).reideal (some (answerOf fs))) proof
              messages k) ∈ recordOf (Simulate.recorded hash pre) ∧
          ∀ input,
            (input, M.eDigestAt ((pubV.withSponge Duplex.empty).reideal
              (some (answerOf fs))) proof messages k) ∈ recordOf (Simulate.recorded hash pre) →
            input = eInput eLast) :=
  M.record_of_freshOf (Members.const M (pubV.withSponge Duplex.empty)) rfl layout accepted
    decoded fits last inside events unique fresh tAsked eAsked parts

end Hit

end Paged

end NightstreamFPrime.Spec.Compression.Akita.Replay
