import NightstreamFPrime.Spec.Compression.Akita.Replay.Join30Public

/-! The members `Paged.Members` of the recording prover for a family of statements with distinct
sessions, and the instance for a row of `key30.aks` (Akita revision `d50f700`; ePrint 2026/1983,
revision of 2026-11-23, Definition 3.7 and Lemma 10.47; `decisions/akita-compression.md`,
difference (a); `Replay/SoundDeps.lean` has `Paged.Members`).

- `bytesMsg_inj`: `BytesMsg` is injective on the byte arrays of fewer than `2^64` bytes.
- `Stages.eventsAt_channel`: the events of each stage end with the events of the channel. So for
  a sponge with no event before the channel, the second oldest event is the absorb of the session
  (`sessionEvent`, `Stages.sessionEvent_eventsAt`).
- `sessionMember`, `Paged.Members.bySession`: the members of a family with distinct sessions. The
  member of the events of a sponge key is the member whose session the channel absorbs, so
  `key_stage` is a theorem.
- `statementOf30`, `pageMember30`: the statement of the root of a public input, and the member of
  a first page with this statement (`pageMember30_page`). `members30`: the members of `model30`
  for a family with distinct sessions and distinct statements.
- `verifyOpen_sound30Family`: `verifyOpen_sound30Of` for `members30`.
- `pairMembers30`: the family of two statements of the row with two sessions. `pair30_guard`: it
  satisfies the premises of `verifyOpen_sound30Family` on the family, and its two statements are
  different. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Prefix Address)
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Replayer

attribute [local instance low] Classical.propDecidable

section Session

/-- `BytesMsg` is injective on the byte arrays of fewer than `2^64` bytes. -/
theorem bytesMsg_inj {b b' : ByteArray} (small : b.size < 2 ^ 64) (small' : b'.size < 2 ^ 64)
    (same : bytesMsg b = bytesMsg b') : b = b' := by
  have lists := congrArg (fun x : ByteArray => x.data.toList) same
  simp only [bytesMsg, ByteArray.data_append, Array.toList_append] at lists
  obtain ⟨heads, tails⟩ := List.append_inj lists (by simp [le64])
  have length : b.size = b'.size :=
    le64_inj small small' (ByteArray.ext (Array.toList_inj.mp heads))
  unfold wordPadded at tails
  simp only [ByteArray.data_append, Array.toList_append] at tails
  have bytes := (List.append_inj tails (by
    rw [Array.length_toList, Array.length_toList, ByteArray.size_data, ByteArray.size_data,
      length])).1
  exact ByteArray.ext (Array.toList_inj.mp bytes)

/-- The second oldest event of events with the newest first. -/
def sessionEvent (events : List Duplex.Event) : Option Duplex.Event :=
  events.reverse[1]?

namespace Stages

variable (T : Stages) (pub : Public) (proof : ByteArray) (messages : Array Message) (k : ℕ)

/-- The events before the squeeze of the work of each stage end with the events of the channel. -/
theorem eventsAt_channel :
    ∃ new : List Duplex.Event, T.eventsAt pub proof messages k =
      new ++ (channel pub.session pub.descriptor pub.sponge).events := by
  obtain ⟨new, grown⟩ := runFrom_suffix pub proof messages
    (pub.ops.zipIdx.toList.take (T.stageIndex pub k)) (channelStart pub)
  refine ⟨(inputsFrom proof messages
      ((pub.ops.zipIdx.toList.take (T.stageIndex pub k + 1)).drop (T.stageIndex pub k))
      (readCount (pub.ops.zipIdx.toList.take (T.stageIndex pub k)))).map Duplex.Event.absorb ++
    new, ?_⟩
  rw [List.append_assoc]
  exact congrArg (_ ++ ·) grown

variable {pub} in
/-- For a sponge with no event before the channel, the second oldest event before the squeeze of
the work of each stage is the absorb of the session (`channel`). -/
theorem sessionEvent_eventsAt (fresh : pub.sponge.events = []) :
    sessionEvent (T.eventsAt pub proof messages k) = some (.absorb (bytesMsg pub.session)) := by
  obtain ⟨new, events⟩ := T.eventsAt_channel pub proof messages k
  have start : (channel pub.session pub.descriptor pub.sponge).events =
      [.absorb (protocolTag ++ bytesMsg pub.descriptor), .absorb (bytesMsg pub.session),
        .absorb sessionId] := by
    unfold channel
    rw [Duplex.absorb_events, Duplex.absorb_events, Duplex.absorb_events, fresh]
  rw [events, start]
  unfold sessionEvent
  simp

end Stages

open Classical in
/-- The member of the events of a sponge key: a member of `member` whose session is the second
oldest event, and `fallback` when no member has it. -/
noncomputable def sessionMember (member : Public → Prop) (fallback : Public)
    (events : List Duplex.Event) : Public :=
  if found : ∃ pub, member pub ∧ sessionEvent events = some (.absorb (bytesMsg pub.session)) then
    Classical.choose found
  else fallback

theorem sessionMember_member {member : Public → Prop} {fallback : Public}
    (inside : member fallback) (events : List Duplex.Event) :
    member (sessionMember member fallback events) := by
  unfold sessionMember
  split
  · rename_i found
    exact (Classical.choose_spec found).1
  · exact inside

/-- For a family with distinct sessions of fewer than `2^64` bytes, the member of events whose
second oldest event is the absorb of the session of a member is this member. -/
theorem sessionMember_eq {member : Public → Prop} {fallback : Public}
    (short : ∀ {pub : Public}, member pub → pub.session.size < 2 ^ 64)
    (sessions : ∀ {pub pub' : Public}, member pub → member pub' → pub.session = pub'.session →
      pub = pub')
    {pub : Public} (holds : member pub) {events : List Duplex.Event}
    (read : sessionEvent events = some (.absorb (bytesMsg pub.session))) :
    sessionMember member fallback events = pub := by
  have found : ∃ pub, member pub ∧ sessionEvent events = some (.absorb (bytesMsg pub.session)) :=
    ⟨pub, holds, read⟩
  unfold sessionMember
  rw [dite_eq_left found]
  obtain ⟨chosen, at_⟩ := Classical.choose_spec found
  have bytes : bytesMsg (Classical.choose found).session = bytesMsg pub.session :=
    Duplex.Event.absorb.inj (Option.some.inj (at_.symm.trans read))
  exact sessions chosen holds (bytesMsg_inj (short chosen) (short holds) bytes)

end Session

namespace Paged

variable (M : Paged) {base : Public}

/-- The members of a family `member` with distinct sessions: each member has the layout and the
plan of `base`, a sponge with no event and a session of fewer than `2^64` bytes. The member of the
events of a sponge key is `sessionMember`, and the member of a first page is `first`, with the
fact `first_page`. `fallback` is a member. -/
noncomputable def Members.bySession (member : Public → Prop) (first : M.Wire → Public)
    (fallback : Public) (inside : member fallback)
    (same : ∀ {pub : Public}, member pub → pub.layout = base.layout ∧ pub.plan = base.plan)
    (fresh : ∀ {pub : Public}, member pub → pub.sponge.events = [])
    (short : ∀ {pub : Public}, member pub → pub.session.size < 2 ^ 64)
    (sessions : ∀ {pub pub' : Public}, member pub → member pub' → pub.session = pub'.session →
      pub = pub')
    (first_page : ∀ {pub : Public} {a : Option (List Duplex.Event → ℕ → ByteArray)}
      {proof : ByteArray} {messages : Array Message}
      {tLast : ℕ → Rq Common.terminal.innerDegree} {eLast : Rq Common.terminal.innerDegree},
      member pub → first (M.page (pub.reideal a) proof messages tLast eLast 0) = pub) :
    M.Members base where
  member := member
  key := sessionMember member fallback
  first := first
  key_member := sessionMember_member inside
  same := same
  key_stage := fun {pub} {a} {_} {k} {proof} {messages} holds stage =>
    sessionMember_eq short sessions holds (by
      rw [← stage.2.2.2]
      exact M.sessionEvent_eventsAt (pub := pub.reideal a) proof messages k
        (show (pub.reideal a).sponge.events = [] from fresh (pub := pub) holds))
  first_page := first_page

end Paged

section Key30

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] (r : Key30.Row)

/-- The statement of the root of a public input as the tower reads it: the three commitments,
the three values and the three points (`rootCommit30`, `rootValue30`, `rootPlace30`). -/
noncomputable def statementOf30 (pub : Public) :
    ((g : Fin 3) → ((Key30.root r).shape g).Payload) × (Fin 3 → E) × (Fin 3 → List E) :=
  (rootCommit30 r pub, rootValue30 pub, rootPlace30 r pub)

open Classical in
/-- The member of a first page: a member of `member` with the statement of the page, and
`fallback` when no member has it. -/
noncomputable def pageMember30 (member : Public → Prop) (fallback : Public)
    (page : Key30.Wire r E) : Public :=
  if found : ∃ pub, member pub ∧
      statementOf30 r pub = (page.data.commit, page.data.value, page.data.place) then
    Classical.choose found
  else fallback

variable {r}

/-- For a family with distinct statements, the member of each page of a member is this member:
the page has the statement of the public input (`stagePage30_statement`). -/
theorem pageMember30_page {member : Public → Prop} {fallback : Public}
    (statements : ∀ {pub pub' : Public}, member pub → member pub' →
      statementOf30 (E := E) r pub = statementOf30 r pub' → pub = pub')
    {pub : Public} (holds : member pub) (a : Option (List Duplex.Event → ℕ → ByteArray))
    (proof : ByteArray) (messages : Array Message) (tLast : ℕ → Rq Key30.terminal.innerDegree)
    (eLast : Rq Key30.terminal.innerDegree) (k : ℕ) :
    pageMember30 r member fallback
      (stagePage30 (E := E) r (pub.reideal a) proof messages tLast eLast k) = pub := by
  obtain ⟨commit, value, place⟩ :=
    stagePage30_statement (E := E) r (pub.reideal a) proof messages tLast eLast k
  have read : statementOf30 (E := E) r pub =
      ((stagePage30 (E := E) r (pub.reideal a) proof messages tLast eLast k).data.commit,
        (stagePage30 (E := E) r (pub.reideal a) proof messages tLast eLast k).data.value,
        (stagePage30 (E := E) r (pub.reideal a) proof messages tLast eLast k).data.place) := by
    rw [commit, value, place]
    rfl
  have found : ∃ pub', member pub' ∧ statementOf30 (E := E) r pub' =
      ((stagePage30 (E := E) r (pub.reideal a) proof messages tLast eLast k).data.commit,
        (stagePage30 (E := E) r (pub.reideal a) proof messages tLast eLast k).data.value,
        (stagePage30 (E := E) r (pub.reideal a) proof messages tLast eLast k).data.place) :=
    ⟨pub, holds, read⟩
  unfold pageMember30
  rw [dite_eq_left found]
  obtain ⟨chosen, at_⟩ := Classical.choose_spec found
  exact statements chosen holds (at_.trans read.symm)

variable [Fintype E] {Coord : Type} [Fintype Coord] [DecidableEq Coord] (member : r ∈ Key30.rows)

/-- The members of `model30` for a family `family` of public inputs with the layout and the plan
of `base`, a sponge with no event, sessions of fewer than `2^64` bytes, distinct sessions and
distinct statements (`statementOf30`): the member of a sponge key is the member of its session
(`Paged.Members.bySession`), and the member of a first page is the member of its statement
(`pageMember30`). `fallback` is a member. -/
noncomputable def members30 {base : Public} (family : Public → Prop) (fallback : Public)
    (inside : family fallback)
    (same : ∀ {pub : Public}, family pub → pub.layout = base.layout ∧ pub.plan = base.plan)
    (fresh : ∀ {pub : Public}, family pub → pub.sponge.events = [])
    (short : ∀ {pub : Public}, family pub → pub.session.size < 2 ^ 64)
    (sessions : ∀ {pub pub' : Public}, family pub → family pub' → pub.session = pub'.session →
      pub = pub')
    (statements : ∀ {pub pub' : Public}, family pub → family pub' →
      statementOf30 (E := E) r pub = statementOf30 r pub' → pub = pub') :
    (model30 (E := E) (Coord := Coord) member).Members base :=
  Paged.Members.bySession _ family (pageMember30 r family fallback) fallback inside same fresh
    short sessions fun holds => pageMember30_page statements holds _ _ _ _ _ 0

end Key30

section Family

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {L B C S D total : ℕ} {r : Key30.Row}
  (member : r ∈ Key30.rows) (blocks : Blocks30 r Coord) (pubV : Public)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address (Key30.Wire r E) total

/-- `verifyOpen_sound30Of` for the members `members30` of a family `family` of public inputs with
distinct sessions and distinct statements (Akita Theorem 10.17 with Lemma 9.1, Lemma 10.47 and
(213), for the adaptive statement of Definition 3.7). Each public input of the adversary restates
`pubV`, and with a sponge with no event it is in the family. The premises on the family (`same`,
`fresh`, `short`, `sessions`, `statements`) replace the binding facts `key_stage` and `first_page`
of `Paged.Members`. The bound is the bound of `verifyOpen_sound30`, with no term for the
statement. -/
theorem verifyOpen_sound30Family {zMax rice : ℕ} (layout : pubV.layout = layout30 r zMax rice)
    {full : Array Fq}
    (terminalSetup : pubV.setupFor pubV.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pubV.setupFor (fold30 r ℓ).setupCount).isSome)
    (root : pubV.root = root30 r) (apart : blocks.Apart)
    (registered : Registered30 r pubV) (inside : 586 < total)
    (sizes : drawBytes30 ≤ C) (three : 3 ≤ S) (fits : 4128 ≤ D)
    (family : Public → Prop) (fallback : Public) (holds : family fallback)
    (same : ∀ {pub : Public}, family pub → pub.layout = pubV.layout ∧ pub.plan = pubV.plan)
    (fresh : ∀ {pub : Public}, family pub → pub.sponge.events = [])
    (short : ∀ {pub : Public}, family pub → pub.session.size < 2 ^ 64)
    (sessions : ∀ {pub pub' : Public}, family pub → family pub' → pub.session = pub'.session →
      pub = pub')
    (statements : ∀ {pub pub' : Public}, family pub → family pub' →
      statementOf30 (E := E) r pub = statementOf30 r pub' → pub = pub')
    {Out : Type} (pubOf : Out → Public) (proofOf : Out → ByteArray)
    (restated : ∀ out, pubV.Restates (pubOf out))
    (inFamily : ∀ out, family ((pubOf out).withSponge Duplex.empty))
    (adversaryOf : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) Out)
    {queries digests : ℕ} (bounded : adversaryOf.Bound queries digests) {budget : ℕ}
    (positive : 0 < budget) :
    𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if (model30 (E := E) member).openAcceptedOf blocks
            (members30 (E := E) (Coord := Coord) member (base := pubV.withSponge Duplex.empty)
              family fallback holds same fresh short sessions statements)
            pubOf proofOf adversaryOf table aux hash ∧
          Checkpoint.extract (blocks.body (E := E) member pubV total)
            ((model30 (E := E) member).closedProverOf blocks
              (members30 (E := E) (Coord := Coord) member (base := pubV.withSponge Duplex.empty)
                family fallback holds same fresh short sessions statements)
              (fun out => (pubOf out).withSponge Duplex.empty) proofOf aux hash
              (openGameOf pubOf proofOf adversaryOf))
            budget table tape = none then (1 : ℝ) else 0) ≤
      ((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
          ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
            (1 / (fieldModulus : ℝ) ^ 2)) +
        ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
        (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
          Fintype.card (Bytes 32) :=
  verifyOpen_sound30Of (E := E) (total := total) member blocks pubV layout terminalSetup expanded
    root apart registered inside sizes three fits
    (members30 (E := E) (Coord := Coord) member (base := pubV.withSponge Duplex.empty) family
      fallback holds same fresh short sessions statements)
    fresh pubOf proofOf restated inFamily adversaryOf bounded positive

end Family

section Pair

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] (r : Key30.Row) (pubV : Public)

/-- The session of one byte: `1` for `b` and `0` for `¬b`. -/
def pairSession30 (b : Bool) : ByteArray := ⟨#[if b then 1 else 0]⟩

theorem pairSession30_short (b : Bool) : (pairSession30 b).size < 2 ^ 64 := by
  cases b <;> exact (by norm_num : (1 : ℕ) < 2 ^ 64)

/-- The note of the replay of `pubV` on empty bytes, with the value `1` at each group for `b` and
the value `0` for `¬b`. -/
noncomputable def pairNote30 (b : Bool) : Key30.Note r E :=
  { note30 (E := E) r pubV ByteArray.empty #[] (fun _ => 0) 0 with
    value := fun _ => if b then 1 else 0 }

/-- The statement `b` of the pair: `pubV` with the session `pairSession30 b` and the groups of
`pairNote30 b`. -/
noncomputable def pairPub30 (b : Bool) : Public :=
  ofNote30 r pubV (pairSession30 b) (pairNote30 (E := E) r pubV b)

/-- The family of the two statements of the pair, with a sponge with no event. -/
def pairFamily30 (pub : Public) : Prop :=
  ∃ b : Bool, pub = (pairPub30 (E := E) r pubV b).withSponge Duplex.empty

variable {r pubV}

/-- The two statements of the pair have distinct sessions. -/
theorem pair30_sessions {pub pub' : Public} (holds : pairFamily30 (E := E) r pubV pub)
    (holds' : pairFamily30 (E := E) r pubV pub') (same : pub.session = pub'.session) :
    pub = pub' := by
  obtain ⟨b, rfl⟩ := holds
  obtain ⟨b', rfl⟩ := holds'
  have bytes : pairSession30 b = pairSession30 b' := same
  cases b <;> cases b' <;> first | rfl | exact absurd bytes (by decide)

/-- The two statements of the pair have distinct statements: their values are `0` and `1`. -/
theorem pair30_statements {pub pub' : Public} (holds : pairFamily30 (E := E) r pubV pub)
    (holds' : pairFamily30 (E := E) r pubV pub')
    (same : statementOf30 (E := E) r pub = statementOf30 r pub') : pub = pub' := by
  obtain ⟨b, rfl⟩ := holds
  obtain ⟨b', rfl⟩ := holds'
  have values : (pairNote30 (E := E) r pubV b).value = (pairNote30 (E := E) r pubV b').value :=
    calc (pairNote30 (E := E) r pubV b).value
        = rootValue30 (ofNote30 r pubV (pairSession30 b) (pairNote30 (E := E) r pubV b)) :=
          rootValue30_ofNote30.symm
      _ = rootValue30 (ofNote30 r pubV (pairSession30 b') (pairNote30 (E := E) r pubV b')) :=
          congrArg (fun s => s.2.1) same
      _ = (pairNote30 (E := E) r pubV b').value := rootValue30_ofNote30
  have first := congrFun values 0
  cases b <;> cases b' <;> first | rfl | (exfalso; simp [pairNote30] at first)

variable (pubV) in
/-- The guard against a vacuous statement for `verifyOpen_sound30Family`: the family
`pairFamily30` of the two statements of the pair has a member, the layout and the plan of `pubV`,
a sponge with no event and sessions of one byte (with `pair30_sessions` and `pair30_statements`,
each premise of `verifyOpen_sound30Family` on the family holds), the statement of the adversary
with the output `b` restates `pubV` and is in the family, and the two statements are different, so
`pairMembers30` is not `Paged.Members.const`. -/
theorem pair30_guard :
    pairFamily30 (E := E) r pubV ((pairPub30 (E := E) r pubV false).withSponge Duplex.empty) ∧
      (∀ {pub : Public}, pairFamily30 (E := E) r pubV pub →
        pub.layout = pubV.layout ∧ pub.plan = pubV.plan) ∧
      (∀ {pub : Public}, pairFamily30 (E := E) r pubV pub → pub.sponge.events = []) ∧
      (∀ {pub : Public}, pairFamily30 (E := E) r pubV pub → pub.session.size < 2 ^ 64) ∧
      (∀ b, pubV.Restates (pairPub30 (E := E) r pubV b)) ∧
      (∀ b, pairFamily30 (E := E) r pubV
        ((pairPub30 (E := E) r pubV b).withSponge Duplex.empty)) ∧
      pairPub30 (E := E) r pubV false ≠ pairPub30 (E := E) r pubV true := by
  refine ⟨⟨false, rfl⟩, fun holds => ?_, fun holds => ?_, fun holds => ?_,
    fun _ => ⟨_, _, rfl⟩, fun b => ⟨b, rfl⟩, fun same => ?_⟩
  · obtain ⟨_, rfl⟩ := holds
    exact ⟨rfl, rfl⟩
  · obtain ⟨_, rfl⟩ := holds
    rfl
  · obtain ⟨b, rfl⟩ := holds
    exact pairSession30_short b
  · have bytes : pairSession30 false = pairSession30 true := congrArg Public.session same
    exact absurd bytes (by decide)

variable [Fintype E] {Coord : Type} [Fintype Coord] [DecidableEq Coord]

/-- The members `members30` of the family of the two statements of the pair. -/
noncomputable def pairMembers30 (member : r ∈ Key30.rows) (pubV : Public) :
    (model30 (E := E) (Coord := Coord) member).Members (pubV.withSponge Duplex.empty) :=
  members30 member (pairFamily30 (E := E) r pubV)
    ((pairPub30 (E := E) r pubV false).withSponge Duplex.empty) ⟨false, rfl⟩
    (fun holds => by obtain ⟨_, rfl⟩ := holds; exact ⟨rfl, rfl⟩)
    (fun holds => by obtain ⟨_, rfl⟩ := holds; rfl)
    (fun holds => by obtain ⟨b, rfl⟩ := holds; exact pairSession30_short b)
    pair30_sessions pair30_statements

theorem pairMembers30_member (member : r ∈ Key30.rows) (pubV : Public) :
    (pairMembers30 (E := E) (Coord := Coord) member pubV).member = pairFamily30 (E := E) r pubV :=
  rfl

end Pair

end NightstreamFPrime.Spec.Compression.Akita.Replay
