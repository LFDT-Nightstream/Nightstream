import NightstreamFPrime.Spec.Compression.Akita.Replay.VerifierRun20
import NightstreamFPrime.Spec.Compression.Akita.Replay.SoundFree

/-! The address of a sponge key of `key20.aks` reads the answers of an ideal sponge only at the
squeezes inside the key (Akita revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23,
Lemma 10.14, Appendix E.1 and Lemma 10.47; `docs/akita-work/w21/design.md`, section 6). Each
theorem but `pageAt20_reideal` is the theorem of `Replay/SoundFree.lean` for the instances
`table20` and `pages20` of `Replay/VerifierRun20.lean`.

- `eventsAt20_reideal`, `digestAt_reideal`, `pageAt20_reideal`, `stagePage20_reideal`,
  `addressAt20_reideal`, `stage20_reideal`: the events, the digests, the pages and the address of
  a stage for two answer functions that agree on the events.
- `addressAt20_of_events` (events give pages) and `eventsAt20_of_address` (pages give events).
- `resolve20_reideal`: `resolve20` reads the answers only at the squeezes of its events.
- `resolveWith20 total pub answer` is `resolve20` with the answers `answer`, with
  `resolveWith20_agree`, `resolveWith20_back` and `resolveWith20_eq`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address)
open Sponge (split answerOf spongeOf)
open Replayer

section States

variable (pub : Public) (proof : ByteArray) (messages : Array Message)
  {a a' : List Duplex.Event → ℕ → ByteArray}

variable {pub}

variable {proof messages}

/-- The events before the squeeze of the work of a stage for two answer functions that agree on
them. -/
theorem eventsAt20_reideal (ideal : pub.sponge.ideal = some a) {k : ℕ}
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (stageIndex20 pub k))
      (channelStart pub)).1 = .ok ())
    (agree : AgreeOn (eventsAt20 pub proof messages k) a a') :
    eventsAt20 (pub.reideal (some a')) proof messages k = eventsAt20 pub proof messages k :=
  table20.eventsAt_reideal ideal ran agree

/-- The digests of the last blocks in the state before the work of a stage. -/
theorem digestAt_reideal (ideal : pub.sponge.ideal = some a) {k : ℕ}
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (stageIndex20 pub k))
      (channelStart pub)).1 = .ok ())
    (agree : AgreeOn (stateBefore pub proof messages pub.ops (stageIndex20 pub k)).sponge.events
      a a') :
    tDigestAt (pub.reideal (some a')) proof messages k = tDigestAt pub proof messages k ∧
      eDigestAt (pub.reideal (some a')) proof messages k = eDigestAt pub proof messages k :=
  table20.digestAt_reideal ideal ran agree

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]

/-- The page of a stage for two answer functions that agree on the events before the work of
the stage. -/
theorem pageAt20_reideal (ideal : pub.sponge.ideal = some a) {k : ℕ}
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (stageIndex20 pub k))
      (channelStart pub)).1 = .ok ())
    (agree : AgreeOn (stateBefore pub proof messages pub.ops (stageIndex20 pub k)).sponge.events
      a a')
    (tLast : ℕ → Rq Key20.terminal.innerDegree) (eLast : Rq Key20.terminal.innerDegree) :
    pageAt20 (E := E) (pub.reideal (some a')) proof messages tLast eLast k =
      pageAt20 pub proof messages tLast eLast k := by
  have state : stateBefore (pub.reideal (some a')) proof messages (pub.reideal (some a')).ops
      (stageIndex20 (pub.reideal (some a')) k) =
      reideal (stateBefore pub proof messages pub.ops (stageIndex20 pub k)) (some a') :=
    (stateBefore_reideal proof messages ideal _ ran agree).2
  have note : noteOf (E := E) (pub.reideal (some a'))
      (reideal (stateBefore pub proof messages pub.ops (stageIndex20 pub k)) (some a')) tLast
        eLast =
      noteOf pub (stateBefore pub proof messages pub.ops (stageIndex20 pub k)) tLast eLast :=
    noteOf_core pub (core_reideal _ _) tLast eLast
  have recvs : recvs20 E (pub.reideal (some a'))
      (reideal (stateBefore pub proof messages pub.ops (stageIndex20 pub k)) (some a')) k =
      recvs20 E pub (stateBefore pub proof messages pub.ops (stageIndex20 pub k)) k :=
    recvs20_core pub E (core_reideal _ _) k
  unfold pageAt20 noteAt20 cellsAt20
  rw [state, note, recvs]
  rfl

variable (pub proof messages) in
/-- The events of the state before the work of a stage `j ≤ k` are a suffix of the events before
the squeeze of the work of the stage `k`. -/
theorem stateBefore_suffix20 {j k : ℕ} (le : j ≤ k) (inside : k < 473)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (stageIndex20 pub k))
      (channelStart pub)).1 = .ok ()) :
    (stateBefore pub proof messages pub.ops (stageIndex20 pub j)).sponge.events <:+
      eventsAt20 pub proof messages k :=
  table20.stateBefore_suffix pub proof messages le inside ran

/-- The page `j ≤ k` of the key of the stage `k` for two answer functions that agree on the
events before the squeeze of the work of the stage `k`. -/
theorem stagePage20_reideal (ideal : pub.sponge.ideal = some a) {j k : ℕ} (le : j ≤ k)
    (inside : k < 473)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (stageIndex20 pub k))
      (channelStart pub)).1 = .ok ())
    (agree : AgreeOn (eventsAt20 pub proof messages k) a a')
    (tLast : ℕ → Rq Key20.terminal.innerDegree) (eLast : Rq Key20.terminal.innerDegree) :
    stagePage20 (E := E) (pub.reideal (some a')) proof messages tLast eLast j =
      stagePage20 pub proof messages tLast eLast j :=
  (pages20 E).stagePage_reideal ideal le inside ran agree tLast eLast

/-- The key of a stage for two answer functions that agree on the events before the squeeze of
its work. -/
theorem addressAt20_reideal (ideal : pub.sponge.ideal = some a) {k : ℕ} (inside : k < 473)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (stageIndex20 pub k))
      (channelStart pub)).1 = .ok ())
    (agree : AgreeOn (eventsAt20 pub proof messages k) a a')
    (tLast : ℕ → Rq Key20.terminal.innerDegree) (eLast : Rq Key20.terminal.innerDegree)
    (total : ℕ) :
    addressAt20 (E := E) (pub.reideal (some a')) proof messages tLast eLast total k =
      addressAt20 pub proof messages tLast eLast total k :=
  (pages20 E).addressAt_reideal ideal inside ran agree tLast eLast total

/-- A stage of a run with the answers `a` is a stage of the run with the answers `a'`, when `a`
and `a'` agree on its events. -/
theorem stage20_reideal (ideal : pub.sponge.ideal = some a) {events : List Duplex.Event} {k : ℕ}
    (agree : AgreeOn events a a') (stage : Stage20 pub events k proof messages) :
    Stage20 (pub.reideal (some a')) events k proof messages :=
  table20.stage_reideal ideal agree stage

/-- A stage of a run with the answers `a'` is a stage of the run with the answers `a`, when `a`
and `a'` agree on its events. -/
theorem stage20_of_reideal (ideal : pub.sponge.ideal = some a) {events : List Duplex.Event}
    {k : ℕ} (agree : AgreeOn events a a')
    (stage : Stage20 (pub.reideal (some a')) events k proof messages) :
    Stage20 pub events k proof messages :=
  table20.stage_of_reideal ideal agree stage

/-- The key of a stage with the last blocks of a record for two answer functions that agree on
the events of the stage. -/
theorem recordAddress20_reideal (ideal : pub.sponge.ideal = some a) {events : List Duplex.Event}
    {k : ℕ} (agree : AgreeOn events a a') (stage : Stage20 pub events k proof messages)
    (record : List (ByteArray × ByteArray)) (total : ℕ) :
    recordAddress20 (E := E) (pub.reideal (some a')) record total k proof messages =
      recordAddress20 pub record total k proof messages :=
  (pages20 E).recordAddress_reideal ideal agree stage record total

end States

section Functions

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof proof' : ByteArray} {messages messages' : Array Message}
  {a a' : List Duplex.Event → ℕ → ByteArray}

/-- Events give pages: two runs with the same events before the squeeze of the work of a stage,
one with the answers `a` and one with the answers `a'`, have the same key of this stage, when
`a` and `a'` agree at each squeeze of these events. -/
theorem addressAt20_of_events (ideal : pub.sponge.ideal = some a) {events : List Duplex.Event}
    {k : ℕ} (agree : AgreeOn events a a') (stage : Stage20 pub events k proof messages)
    (stage' : Stage20 (pub.reideal (some a')) events k proof' messages')
    (tLast : ℕ → Rq Key20.terminal.innerDegree) (eLast : Rq Key20.terminal.innerDegree)
    (total : ℕ) :
    addressAt20 (E := E) (pub.reideal (some a')) proof' messages' tLast eLast total k =
      addressAt20 pub proof messages tLast eLast total k :=
  (pages20 E).addressAt_of_events ideal agree stage stage' tLast eLast total

/-- Pages give events: on a script of `layout20`, two runs with the same key of a stage, one with
the answers `a` and one with the answers `a'`, have the same events before the squeeze of the
work of this stage, when `a` and `a'` agree at each squeeze of the events of the second run. -/
theorem eventsAt20_of_address (erased : pub.ops.toList.map Op.erase = skeleton (layout20 0 0))
    (ideal : pub.sponge.ideal = some a) {k : ℕ} (inside : k < 473) {total : ℕ} (long : k ≤ total)
    {rest rest' : ℕ} (decoded : decode pub.ops proof = .ok (messages, rest))
    (decoded' : decode pub.ops proof' = .ok (messages', rest'))
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (stageIndex20 pub k))
      (channelStart pub)).1 = .ok ())
    (ran' : (runFrom (pub.reideal (some a')) proof' messages'
      (pub.ops.zipIdx.toList.take (stageIndex20 pub k))
      (channelStart (pub.reideal (some a')))).1 = .ok ())
    (agree : AgreeOn (eventsAt20 (pub.reideal (some a')) proof' messages' k) a a')
    {tLast tLast' : ℕ → Rq Key20.terminal.innerDegree}
    {eLast eLast' : Rq Key20.terminal.innerDegree}
    (same : addressAt20 (E := E) pub proof messages tLast eLast total k =
      addressAt20 (pub.reideal (some a')) proof' messages' tLast' eLast' total k) :
    eventsAt20 pub proof messages k = eventsAt20 (pub.reideal (some a')) proof' messages' k :=
  (pages20 E).eventsAt_of_address erased ideal inside long decoded decoded' ran ran' agree same

/-- `resolve20` reads the answers of the sponge only at the squeezes of its events. -/
theorem resolve20_reideal (bits : Bits20 pub) (ideal : pub.sponge.ideal = some a)
    {events : List Duplex.Event} (agree : AgreeOn events a a')
    (record : List (ByteArray × ByteArray)) (total : ℕ) :
    resolve20 (E := E) total (pub.reideal (some a')) record events =
      resolve20 total pub record events :=
  (pages20 E).resolve_reideal bits ideal agree record total

/-- `resolve` of Akita Lemma 10.47 for `key20.aks` with the answers of the sponge as an
argument: `resolve20` for the public input with the answers `answer` in its sponge. -/
noncomputable def resolveWith20 (total : ℕ) (pub : Public)
    (answer : List Duplex.Event → ℕ → ByteArray) (record : List (ByteArray × ByteArray))
    (events : List Duplex.Event) : Option (Address (Key20.Wire E) total) :=
  resolve20 total (pub.reideal (some answer)) record events

/-- `resolveWith20` reads the answers only at the squeezes of its events. -/
theorem resolveWith20_agree (bits : Bits20 pub) {events : List Duplex.Event}
    (agree : AgreeOn events a a') (record : List (ByteArray × ByteArray)) (total : ℕ) :
    resolveWith20 (E := E) total pub a record events = resolveWith20 total pub a' record events :=
  (pages20 E).resolveWith_agree bits agree record total

/-- On a script of `layout20`, for each answers and each record: a key that `resolveWith20`
gives for `events` has `back20` equal to `events`. -/
theorem resolveWith20_back (erased : pub.ops.toList.map Op.erase = skeleton (layout20 0 0))
    {total : ℕ} (long : 472 ≤ total) (record : List (ByteArray × ByteArray))
    (events : List Duplex.Event) (address : Address (Key20.Wire E) total)
    (resolved : resolveWith20 total pub a record events = some address) :
    back20 (pub.reideal (some a)) address = events :=
  (pages20 E).resolveWith_back erased long record events address resolved

/-- For each answer function `a'` and each run with it: `resolveWith20` with answers `a` that
agree with `a'` at each squeeze of the events of the stage `k` of the run is the key of this
stage, with the conditions of `resolve20_eq` on the record of the digest queries. -/
theorem resolveWith20_eq (bits : Bits20 pub) {k : ℕ} (inside : k < 473) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (ran : (runFrom (pub.reideal (some a')) proof messages
      (pub.ops.zipIdx.toList.take (stageIndex20 pub k))
      (channelStart (pub.reideal (some a')))).1 = .ok ())
    (agree : AgreeOn (eventsAt20 (pub.reideal (some a')) proof messages k) a a')
    {record : List (ByteArray × ByteArray)} {tLast : ℕ → Rq Key20.terminal.innerDegree}
    {eLast : Rq Key20.terminal.innerDegree}
    (tListed : 379 ≤ k →
      (tInput Key20.terminal tLast, tDigestAt (pub.reideal (some a')) proof messages k) ∈ record ∧
      ∀ input, (input, tDigestAt (pub.reideal (some a')) proof messages k) ∈ record →
        input = tInput Key20.terminal tLast)
    (eListed : 472 ≤ k →
      (eInput eLast, eDigestAt (pub.reideal (some a')) proof messages k) ∈ record ∧
      ∀ input, (input, eDigestAt (pub.reideal (some a')) proof messages k) ∈ record →
        input = eInput eLast)
    (total : ℕ) :
    resolveWith20 (E := E) total pub a record (eventsAt20 (pub.reideal (some a')) proof messages k) =
      some (addressAt20 (pub.reideal (some a')) proof messages tLast eLast total k) :=
  (pages20 E).resolveWith_eq bits inside decoded ran agree tListed eListed total

end Functions

end NightstreamFPrime.Spec.Compression.Akita.Replay
