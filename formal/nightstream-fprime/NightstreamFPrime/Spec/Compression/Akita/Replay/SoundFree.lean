import NightstreamFPrime.Spec.Compression.Akita.Replay.SoundModel

/-! The address of a sponge key of a schedule reads the answers of an ideal sponge only at the
squeezes inside the key, and each such squeeze is a squeeze of an earlier stage (Akita revision
`d50f700`; ePrint 2026/1983, revision of 2026-11-23, Lemma 10.14, Appendix E.1 (the stage input
`T^J(k)` reads the table at the keys of earlier stages) and Lemma 10.47;
`docs/akita-work/w21/design.md`, section 6; `Replay/SoundModel.lean`, `Replay/SoundBase.lean`).

- `Script.eventsAt_reideal`, `Script.digestAt_reideal`, `Script.stage_reideal`,
  `Script.stage_of_reideal`: the events, the digests and the stages of a run for two answer
  functions that agree on the events.
- `Script.quiet_of`, `Script.start_of`, `Script.eventsAt_zero_parts`,
  `Script.eventsAt_succ_parts`, `Script.squeeze_stage`: the events before a squeeze inside the
  events of the stage `k` are squeezes and the events of a stage `j < k`.
  `Script.agreeOn_stages`, `Script.agreeOn_tables`: two answer functions (two tables) with the
  same answers at the squeezes (at the bases) of the stages `j < k` agree on the events of the
  stage `k`.
- `Paged.stagePage_reideal`, `Paged.addressAt_reideal`: the pages and the key of a stage.
- `Paged.recordAddress`, `Paged.resolve`, `Paged.Presented`, `Paged.back`: `resolve` of Akita
  Lemma 10.47 and its inverse, with `resolve_stage`, `resolve_eq` and `resolves`.
- `Paged.resolveWith total pub answer` is `resolve` with the answers `answer`, with
  `resolveWith_agree`, `resolveWith_back` and `resolveWith_eq`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address wireAddress)
open Sponge (split answerOf spongeOf)
open Replayer

namespace Script

variable (M : Script)

section States

variable {pub : Public} {proof : ByteArray} {messages : Array Message}
  {a a' : List Duplex.Event → ℕ → ByteArray}

/-- The events before the squeeze of the work of a stage for two answer functions that agree on
them. -/
theorem eventsAt_reideal (ideal : pub.sponge.ideal = some a) {k : ℕ}
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (M.stageIndex pub k))
      (channelStart pub)).1 = .ok ())
    (agree : AgreeOn (M.eventsAt pub proof messages k) a a') :
    M.eventsAt (pub.reideal (some a')) proof messages k = M.eventsAt pub proof messages k := by
  have inner : AgreeOn (stateBefore pub proof messages pub.ops (M.stageIndex pub k)).sponge.events
      a a' :=
    agree.suffix (show (stateBefore pub proof messages pub.ops (M.stageIndex pub k)).sponge.events
      <:+ M.eventsAt pub proof messages k from List.suffix_append _ _)
  have state : stateBefore (pub.reideal (some a')) proof messages (pub.reideal (some a')).ops
      (M.stageIndex (pub.reideal (some a')) k) =
      reideal (stateBefore pub proof messages pub.ops (M.stageIndex pub k)) (some a') :=
    (stateBefore_reideal proof messages ideal _ ran inner).2
  unfold Stages.eventsAt
  rw [state]
  rfl

/-- The digests of the last blocks in the state before the work of a stage. -/
theorem digestAt_reideal (ideal : pub.sponge.ideal = some a) {k : ℕ}
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (M.stageIndex pub k))
      (channelStart pub)).1 = .ok ())
    (agree : AgreeOn (stateBefore pub proof messages pub.ops (M.stageIndex pub k)).sponge.events
      a a') :
    M.tDigestAt (pub.reideal (some a')) proof messages k = M.tDigestAt pub proof messages k ∧
      M.eDigestAt (pub.reideal (some a')) proof messages k = M.eDigestAt pub proof messages k := by
  have state : stateBefore (pub.reideal (some a')) proof messages (pub.reideal (some a')).ops
      (M.stageIndex (pub.reideal (some a')) k) =
      reideal (stateBefore pub proof messages pub.ops (M.stageIndex pub k)) (some a') :=
    (stateBefore_reideal proof messages ideal _ ran agree).2
  unfold Stages.tDigestAt Stages.eDigestAt
  rw [state]
  exact ⟨rfl, rfl⟩

variable (pub proof messages) in
/-- The events of the state before the work of a stage `j ≤ k` are a suffix of the events before
the squeeze of the work of the stage `k`. -/
theorem stateBefore_suffix {j k : ℕ} (le : j ≤ k) (inside : k < M.n)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (M.stageIndex pub k))
      (channelStart pub)).1 = .ok ()) :
    (stateBefore pub proof messages pub.ops (M.stageIndex pub j)).sponge.events <:+
      M.eventsAt pub proof messages k := by
  obtain ⟨-, -, cut⟩ := stateBefore_le pub proof messages pub.ops
    (M.stageIndex_mono pub le inside) ran
  obtain ⟨grown, later⟩ := runFrom_suffix pub proof messages
    ((pub.ops.zipIdx.toList.take (M.stageIndex pub k)).drop (M.stageIndex pub j))
    (stateBefore pub proof messages pub.ops (M.stageIndex pub j))
  rw [← cut] at later
  exact (List.IsSuffix.trans ⟨grown, later.symm⟩ (List.suffix_append _ _) :
    _ <:+ _ ++ (stateBefore pub proof messages pub.ops (M.stageIndex pub k)).sponge.events)

/-- A stage of a run with the answers `a` is a stage of the run with the answers `a'`, when `a`
and `a'` agree on its events. -/
theorem stage_reideal (ideal : pub.sponge.ideal = some a) {events : List Duplex.Event} {k : ℕ}
    (agree : AgreeOn events a a') (stage : M.Stage pub events k proof messages) :
    M.Stage (pub.reideal (some a')) events k proof messages := by
  obtain ⟨inside, decoded, ran, same⟩ := stage
  subst same
  exact ⟨inside, decoded,
    (stateBefore_reideal proof messages ideal _ ran
      (agree.suffix (M.stateBefore_suffix pub proof messages (Nat.le_refl k) inside ran))).1,
    M.eventsAt_reideal ideal ran agree⟩

/-- A stage of a run with the answers `a'` is a stage of the run with the answers `a`, when `a`
and `a'` agree on its events. -/
theorem stage_of_reideal (ideal : pub.sponge.ideal = some a) {events : List Duplex.Event}
    {k : ℕ} (agree : AgreeOn events a a')
    (stage : M.Stage (pub.reideal (some a')) events k proof messages) :
    M.Stage pub events k proof messages := by
  have back := M.stage_reideal (pub := pub.reideal (some a')) (a := a') (a' := a) rfl
    agree.symm stage
  have twice : (pub.reideal (some a')).reideal (some a) = pub := Public.reideal_self ideal
  rwa [twice] at back

end States

section Skeleton

variable {pub : Public}

/-- On a script of the schedule, the draws of the stage `k` end before the work of the stage
`k + 1`, and no operation after them and before this work is a work or a draw. -/
theorem quiet_of (erased : pub.ops.toList.map Op.erase = skeleton M.base) {k : ℕ}
    (inside : k + 1 < M.n) :
    M.stageIndex pub k + 1 + M.drawCount k ≤ M.stageIndex pub (k + 1) ∧
      ∀ x ∈ (pub.ops.zipIdx.toList.take (M.stageIndex pub (k + 1))).drop
        (M.stageIndex pub k + 1 + M.drawCount k), isWork x.1 = false ∧ isDraw x.1 = false := by
  obtain ⟨fit, quiet⟩ := M.quiet inside
  rw [M.stageIndex_lt pub (Nat.lt_of_succ_lt inside), M.stageIndex_lt pub inside]
  refine ⟨fit, fun x member => ?_⟩
  have erasedMember : eraseAt x ∈ (M.sk.take (M.work (k + 1))).drop
      (M.work k + 1 + M.drawCount k) := by
    rw [← take_erase erased, ← List.map_drop]
    exact List.mem_map_of_mem member
  have both := quiet _ erasedMember
  exact ⟨(isWork_erase x.1).symm.trans both.1, (isDraw_erase x.1).symm.trans both.2⟩

/-- On a script of the schedule, no operation before the first work is a work or a draw. -/
theorem start_of (erased : pub.ops.toList.map Op.erase = skeleton M.base) :
    ∀ x ∈ pub.ops.zipIdx.toList.take (M.stageIndex pub 0),
      isWork x.1 = false ∧ isDraw x.1 = false := by
  intro x member
  rw [M.stageIndex_lt pub M.positive] at member
  have erasedMember : eraseAt x ∈ M.sk.take (M.work 0) := by
    rw [← take_erase erased]
    exact List.mem_map_of_mem member
  have both := M.start _ erasedMember
  exact ⟨(isWork_erase x.1).symm.trans both.1, (isDraw_erase x.1).symm.trans both.2⟩

end Skeleton

section Events

variable {pub : Public} {proof : ByteArray} {messages : Array Message}
  {a : List Duplex.Event → ℕ → ByteArray}

variable (proof messages) in
/-- On a script of the schedule, the events before the squeeze of the first work are absorbs and
the events of the sponge of the public input. -/
theorem eventsAt_zero_parts (erased : pub.ops.toList.map Op.erase = skeleton M.base) :
    ∃ new : List ByteArray, M.eventsAt pub proof messages 0 =
      new.map Duplex.Event.absorb ++ pub.sponge.events :=
  absorbs_events_trans
    (absorbs_events_trans (channelStart_absorbs pub)
      (runFrom_absorbs pub proof messages _ (channelStart pub) (M.start_of erased)))
    (⟨_, rfl⟩ : ∃ n : List ByteArray, M.eventsAt pub proof messages 0 =
      n.map Duplex.Event.absorb ++
        (stateBefore pub proof messages pub.ops (M.stageIndex pub 0)).sponge.events)

/-- On a script of the schedule with the work bits of the model and an ideal sponge, the events
before the squeeze of the work of the stage `k + 1` of a run with no stop before this work are
absorbs, the squeezes of the draws and of the work of the stage `k`, and the events before the
squeeze of the work of the stage `k`. -/
theorem eventsAt_succ_parts (erased : pub.ops.toList.map Op.erase = skeleton M.base)
    (bits : M.Bits pub) (ideal : pub.sponge.ideal = some a) {k : ℕ} (inside : k + 1 < M.n)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (M.stageIndex pub (k + 1)))
      (channelStart pub)).1 = .ok ()) :
    ∃ (new : List ByteArray) (counts : List ℕ), M.eventsAt pub proof messages (k + 1) =
      new.map Duplex.Event.absorb ++
        (counts.map Duplex.Event.squeeze ++ M.eventsAt pub proof messages k) := by
  obtain ⟨le, quiet⟩ := M.quiet_of erased inside
  obtain ⟨site, level, at_⟩ := bits k (by omega)
  obtain ⟨first, -, cut⟩ := stateBefore_le pub proof messages pub.ops le ran
  have drawn := (M.draw_squeeze at_ (M.bits_ne_zero (by omega : k < M.n))
    (Nat.le_add_right _ _) (M.draws_of erased (by omega : k < M.n) (Nat.le_refl _)) first
    ideal).1
  obtain ⟨counts, shape⟩ : ∃ counts : List ℕ,
      (stateBefore pub proof messages pub.ops
        (M.stageIndex pub k + 1 + M.drawCount k)).sponge.events =
        counts.map Duplex.Event.squeeze ++ M.eventsAt pub proof messages k :=
    ⟨(((pub.ops.zipIdx.toList.take (M.stageIndex pub k + 1 + M.drawCount k)).drop
        (M.stageIndex pub k + 1)).reverse.map fun x => x.1.drawBytes) ++ [8], by
      rw [drawn, List.map_append, List.map_map, List.append_assoc]
      rfl⟩
  obtain ⟨n1, e1⟩ := runFrom_absorbs pub proof messages
    ((pub.ops.zipIdx.toList.take (M.stageIndex pub (k + 1))).drop
      (M.stageIndex pub k + 1 + M.drawCount k))
    (stateBefore pub proof messages pub.ops (M.stageIndex pub k + 1 + M.drawCount k)) quiet
  rw [← cut, shape] at e1
  obtain ⟨n, e⟩ := absorbs_events_trans ⟨n1, e1⟩
    (⟨_, rfl⟩ : ∃ n : List ByteArray, M.eventsAt pub proof messages (k + 1) =
      n.map Duplex.Event.absorb ++
        (stateBefore pub proof messages pub.ops (M.stageIndex pub (k + 1))).sponge.events)
  exact ⟨n, counts, e⟩

/-- On a script of the schedule with the work bits of the model and an ideal sponge with no event
before the channel: the events before a squeeze inside the events before the squeeze of the
work of the stage `k` are squeezes and the events before the squeeze of the work of a stage
`j < k`. -/
theorem squeeze_stage (erased : pub.ops.toList.map Op.erase = skeleton M.base)
    (bits : M.Bits pub) (ideal : pub.sponge.ideal = some a) (fresh : pub.sponge.events = []) :
    ∀ (k : ℕ), k < M.n →
      (runFrom pub proof messages (pub.ops.zipIdx.toList.take (M.stageIndex pub k))
        (channelStart pub)).1 = .ok () →
      ∀ {before : List Duplex.Event} {count : ℕ},
        (Duplex.Event.squeeze count :: before) <:+ M.eventsAt pub proof messages k →
        ∃ j, j < k ∧ ∃ counts : List ℕ,
          before = counts.map Duplex.Event.squeeze ++ M.eventsAt pub proof messages j
  | 0, _, _, before, count, inner => by
      obtain ⟨new, events⟩ := M.eventsAt_zero_parts proof messages erased
      rw [events, fresh] at inner
      exact absurd (List.suffix_nil.mp (squeeze_absorbs new inner)) (List.cons_ne_nil _ _)
  | k + 1, inside, ran, before, count, inner => by
      obtain ⟨new, counts, events⟩ := M.eventsAt_succ_parts erased bits ideal inside ran
      rw [events] at inner
      rcases squeeze_squeezes counts (squeeze_absorbs new inner) with ⟨later, same⟩ | deeper
      · exact ⟨k, Nat.lt_succ_self k, later, same⟩
      · obtain ⟨j, lt, found⟩ := squeeze_stage erased bits ideal fresh k (by omega)
          (stateBefore_le pub proof messages pub.ops
            (M.stageIndex_mono pub (Nat.le_succ k) inside) ran).1 deeper
        exact ⟨j, Nat.lt_succ_of_lt lt, found⟩

/-- Two answer functions with the same answers at the squeezes of the stages `j < k` agree on
the events before the squeeze of the work of the stage `k`. -/
theorem agreeOn_stages (erased : pub.ops.toList.map Op.erase = skeleton M.base)
    (bits : M.Bits pub) (ideal : pub.sponge.ideal = some a) (fresh : pub.sponge.events = [])
    {k : ℕ} (inside : k < M.n)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (M.stageIndex pub k))
      (channelStart pub)).1 = .ok ())
    {a' : List Duplex.Event → ℕ → ByteArray}
    (same : ∀ j, j < k → ∀ (counts : List ℕ) (count : ℕ),
      a (counts.map Duplex.Event.squeeze ++ M.eventsAt pub proof messages j) count =
        a' (counts.map Duplex.Event.squeeze ++ M.eventsAt pub proof messages j) count) :
    AgreeOn (M.eventsAt pub proof messages k) a a' := by
  intro before count inner
  obtain ⟨j, lt, counts, found⟩ := M.squeeze_stage erased bits ideal fresh k inside ran inner
  rw [found]
  exact same j lt counts count

/-- Two tables of the sponge with the same answers at the base of each stage `j < k` give answer
functions that agree on the events before the squeeze of the work of the stage `k`. -/
theorem agreeOn_tables {L B C S : ℕ} {fs fs' : Sponge.Base L B C → Sponge.Y S C}
    (erased : pub.ops.toList.map Op.erase = skeleton M.base) (bits : M.Bits pub)
    (ideal : pub.sponge.ideal = some (answerOf fs)) (fresh : pub.sponge.events = []) {k : ℕ}
    (inside : k < M.n)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (M.stageIndex pub k))
      (channelStart pub)).1 = .ok ())
    (same : ∀ j, j < k → ∀ base : Sponge.Base L B C,
      base.events = M.eventsAt pub proof messages j → fs base = fs' base) :
    AgreeOn (M.eventsAt pub proof messages k) (answerOf fs) (answerOf fs') := by
  refine agreeOn_answerOf fun before count base sub inner found => ?_
  obtain ⟨j, lt, counts, shape⟩ := M.squeeze_stage erased bits ideal fresh k inside ran inner
  obtain ⟨parts, -⟩ := Sponge.split_eq_some.mp found
  obtain ⟨site, level, at_⟩ := bits j (by omega)
  obtain ⟨m, -, events, -, -⟩ := M.work_squeeze at_ (M.bits_ne_zero (by omega : j < M.n))
    (stateBefore_le pub proof messages pub.ops (M.stageIndex_succ_le pub lt inside) ran).1 ideal
  have head : ∀ c rest, M.eventsAt pub proof messages j ≠ Duplex.Event.squeeze c :: rest := by
    intro c rest equal
    rw [events] at equal
    exact Duplex.Event.noConfusion (List.cons.inj equal).1
  exact same j lt base (Sponge.squeezes_append_inj base.events_ne head
    (show sub.counts.map Duplex.Event.squeeze ++ base.events =
      counts.map Duplex.Event.squeeze ++ M.eventsAt pub proof messages j from
      parts.symm.trans shape)).2

end Events

end Script

namespace Paged

variable (M : Paged)

section Pages

variable {pub : Public} {proof proof' : ByteArray} {messages messages' : Array Message}
  {a a' : List Duplex.Event → ℕ → ByteArray}

/-- The page `j ≤ k` of the key of the stage `k` for two answer functions that agree on the
events before the squeeze of the work of the stage `k`. -/
theorem stagePage_reideal (ideal : pub.sponge.ideal = some a) {j k : ℕ} (le : j ≤ k)
    (inside : k < M.n)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (M.stageIndex pub k))
      (channelStart pub)).1 = .ok ())
    (agree : AgreeOn (M.eventsAt pub proof messages k) a a')
    (tLast : ℕ → Rq Common.terminal.innerDegree) (eLast : Rq Common.terminal.innerDegree) :
    M.page (pub.reideal (some a')) proof messages tLast eLast j =
      M.page pub proof messages tLast eLast j :=
  M.page_reideal tLast eLast (stateBefore_reideal proof messages ideal _
    (stateBefore_le pub proof messages pub.ops (M.stageIndex_mono pub le inside) ran).1
    (agree.suffix (M.stateBefore_suffix pub proof messages le inside ran))).2

/-- The key of a stage for two answer functions that agree on the events before the squeeze of
its work. -/
theorem addressAt_reideal (ideal : pub.sponge.ideal = some a) {k : ℕ} (inside : k < M.n)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (M.stageIndex pub k))
      (channelStart pub)).1 = .ok ())
    (agree : AgreeOn (M.eventsAt pub proof messages k) a a')
    (tLast : ℕ → Rq Common.terminal.innerDegree) (eLast : Rq Common.terminal.innerDegree)
    (total : ℕ) :
    M.addressAt (pub.reideal (some a')) proof messages tLast eLast total k =
      M.addressAt pub proof messages tLast eLast total k := by
  refine Address.ext (M.stagePage_reideal ideal (Nat.zero_le k) inside ran agree tLast eLast) ?_
  show (List.range (min k total)).map _ = (List.range (min k total)).map _
  refine List.map_congr_left fun j member => ?_
  have below := List.mem_range.mp member
  exact M.stagePage_reideal ideal (by omega) inside ran agree tLast eLast

/-- The key of the stage `k` of a proof with the last blocks of a record of digest queries: the
blocks of the digests in the state before the work of the stage `k`. -/
noncomputable def recordAddress (pub : Public) (record : List (ByteArray × ByteArray))
    (total k : ℕ) (proof : ByteArray) (messages : Array Message) :
    Address M.Wire total :=
  M.addressAt pub proof messages (tFound record (M.tDigestAt pub proof messages k))
    (eFound record (M.eDigestAt pub proof messages k)) total k

theorem recordAddress_causal {events : List Duplex.Event} {k : ℕ}
    (stage : M.Stage pub events k proof messages)
    (stage' : M.Stage pub events k proof' messages')
    (record : List (ByteArray × ByteArray)) (total : ℕ) :
    M.recordAddress pub record total k proof messages =
      M.recordAddress pub record total k proof' messages' := by
  unfold Paged.recordAddress
  rw [(M.digest_causal stage stage').1, (M.digest_causal stage stage').2]
  exact M.address_causal stage stage' _ _ total

open scoped Classical in
/-- `resolve` of Akita Lemma 10.47 for the schedule: the key of the model for the events of a
stage. When `events` are the events before the squeeze of the work of a stage `k < n` of a
proof, it is the key `recordAddress` of a chosen such stage and proof, with the last blocks
from the record of the digest queries; it is `none` when no such stage exists. -/
noncomputable def resolve (total : ℕ) (pub : Public) (record : List (ByteArray × ByteArray))
    (events : List Duplex.Event) : Option (Address M.Wire total) :=
  if found : ∃ stage : ℕ × ByteArray × Array Message,
      M.Stage pub events stage.1 stage.2.1 stage.2.2 then
    some (M.recordAddress pub record total (Classical.choose found).1 (Classical.choose found).2.1
      (Classical.choose found).2.2)
  else none

/-- With a work bit or more in each stage, `resolve` on the events of a stage of a proof is the
key of this stage and this proof with the last blocks of the record. -/
theorem resolve_stage (bits : M.Bits pub) {events : List Duplex.Event} {k : ℕ}
    (stage : M.Stage pub events k proof messages) (record : List (ByteArray × ByteArray))
    (total : ℕ) :
    M.resolve total pub record events =
      some (M.recordAddress pub record total k proof messages) := by
  have found : ∃ stage : ℕ × ByteArray × Array Message,
      M.Stage pub events stage.1 stage.2.1 stage.2.2 := ⟨(k, proof, messages), stage⟩
  have chosen := Classical.choose_spec found
  have index : (Classical.choose found).1 = k := M.stage_unique bits chosen stage
  unfold Paged.resolve
  rw [dite_eq_left found]
  generalize Classical.choose found = w at chosen index ⊢
  obtain ⟨k', proof', messages'⟩ := w
  dsimp only at chosen index ⊢
  subst index
  exact congrArg some (M.recordAddress_causal chosen stage record total)

/-- `resolve` on the events of a stage `k` of a proof is the key with the last blocks `tLast`
and `eLast`, when the record of the digest queries has the digest input of each block that the
pages `0, …, k` have (the block of `t` for `tFirst ≤ k`, the block of `e` for `(n - 1) ≤ k`) with the
digest of the proof, and no other input with this digest. -/
theorem resolve_eq (bits : M.Bits pub) {k : ℕ} (inside : k < M.n) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (M.stageIndex pub k))
      (channelStart pub)).1 = .ok ())
    {record : List (ByteArray × ByteArray)} {tLast : ℕ → Rq Common.terminal.innerDegree}
    {eLast : Rq Common.terminal.innerDegree}
    (tListed : M.tFirst ≤ k → (tInput Common.terminal tLast, M.tDigestAt pub proof messages k) ∈ record ∧
      ∀ input, (input, M.tDigestAt pub proof messages k) ∈ record →
        input = tInput Common.terminal tLast)
    (eListed : (M.n - 1) ≤ k → (eInput eLast, M.eDigestAt pub proof messages k) ∈ record ∧
      ∀ input, (input, M.eDigestAt pub proof messages k) ∈ record → input = eInput eLast)
    (total : ℕ) :
    M.resolve total pub record (M.eventsAt pub proof messages k) =
      some (M.addressAt pub proof messages tLast eLast total k) := by
  rw [M.resolve_stage bits ⟨inside, ⟨rest, decoded⟩, ran, rfl⟩ record total]
  unfold Paged.recordAddress
  refine congrArg some (M.addressAt_congr (fun late => ?_) (fun late => ?_) total)
  · rw [tFound_eq (tListed late).1 (tListed late).2, rowsOf_rowsOf]
  · exact eFound_eq (eListed late).1 (eListed late).2

/-- The key `address` is the key of the stage `address.rest.length < n` of the proof with its
decoded messages, whose run has no stop before the work of this stage, for the last blocks
`tLast` and `eLast`. -/
def Presented {total : ℕ} (pub : Public) (address : Address M.Wire total)
    (proof : ByteArray) (messages : Array Message) (tLast : ℕ → Rq Common.terminal.innerDegree)
    (eLast : Rq Common.terminal.innerDegree) : Prop :=
  address.rest.length < M.n ∧ (∃ rest, decode pub.ops proof = .ok (messages, rest)) ∧
    (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take (M.stageIndex pub address.rest.length))
      (channelStart pub)).1 = .ok () ∧
    M.addressAt pub proof messages tLast eLast total address.rest.length = address

open scoped Classical in
/-- `back` of `Replay/Simulate.lean` for the schedule: the events before the squeeze of the work of
the stage `address.rest.length` of a chosen proof that has the key `address` for some last
blocks, and no event when no such proof exists. -/
noncomputable def back {total : ℕ} (pub : Public) (address : Address M.Wire total) :
    List Duplex.Event :=
  if found : ∃ run : ByteArray × Array Message × (ℕ → Rq Common.terminal.innerDegree) ×
      Rq Common.terminal.innerDegree,
      M.Presented pub address run.1 run.2.1 run.2.2.1 run.2.2.2 then
    M.eventsAt pub (Classical.choose found).1 (Classical.choose found).2.1 address.rest.length
  else []

/-- On a script of the schedule, for each record: a key that `resolve` gives for `events` has
`back` equal to `events`. -/
theorem resolves (erased : pub.ops.toList.map Op.erase = skeleton M.base) {total : ℕ}
    (long : (M.n - 1) ≤ total) (record : List (ByteArray × ByteArray)) (events : List Duplex.Event)
    (address : Address M.Wire total)
    (resolved : M.resolve total pub record events = some address) :
    M.back pub address = events := by
  unfold Paged.resolve at resolved
  split at resolved
  · rename_i found
    have chosen := Classical.choose_spec found
    generalize Classical.choose found = w at resolved chosen
    obtain ⟨k, proof, messages⟩ := w
    dsimp only at resolved chosen
    obtain ⟨inside, ⟨rest, decoded⟩, ran, same⟩ := chosen
    have built := Option.some.inj resolved
    subst built
    have length : (M.recordAddress pub record total k proof messages).rest.length = k :=
      M.length_addressAt (by omega)
    have presented : ∃ run : ByteArray × Array Message × (ℕ → Rq Common.terminal.innerDegree) ×
        Rq Common.terminal.innerDegree,
        M.Presented pub (M.recordAddress pub record total k proof messages)
          run.1 run.2.1 run.2.2.1 run.2.2.2 := by
      refine ⟨(proof, messages, tFound record (M.tDigestAt pub proof messages k),
        eFound record (M.eDigestAt pub proof messages k)), ?_⟩
      unfold Paged.Presented
      rw [length]
      exact ⟨inside, ⟨rest, decoded⟩, ran, rfl⟩
    unfold Paged.back
    rw [dite_eq_left presented]
    have spec := Classical.choose_spec presented
    generalize Classical.choose presented = v at spec ⊢
    obtain ⟨proof', messages', tLast', eLast'⟩ := v
    unfold Paged.Presented at spec
    dsimp only at spec ⊢
    rw [length] at spec ⊢
    obtain ⟨-, ⟨rest', decoded'⟩, ran', same'⟩ := spec
    rw [← same]
    exact M.address_events erased inside (by omega) decoded' decoded ran' ran same'
  · cases resolved

/-- The key of a stage with the last blocks of a record for two answer functions that agree on
the events of the stage. -/
theorem recordAddress_reideal (ideal : pub.sponge.ideal = some a) {events : List Duplex.Event}
    {k : ℕ} (agree : AgreeOn events a a') (stage : M.Stage pub events k proof messages)
    (record : List (ByteArray × ByteArray)) (total : ℕ) :
    M.recordAddress (pub.reideal (some a')) record total k proof messages =
      M.recordAddress pub record total k proof messages := by
  obtain ⟨inside, -, ran, same⟩ := stage
  subst same
  have digests := M.digestAt_reideal ideal ran
    (agree.suffix (M.stateBefore_suffix pub proof messages (Nat.le_refl k) inside ran))
  unfold Paged.recordAddress
  rw [digests.1, digests.2]
  exact M.addressAt_reideal ideal inside ran agree _ _ total

end Pages

section Functions

variable {pub : Public} {proof proof' : ByteArray} {messages messages' : Array Message}
  {a a' : List Duplex.Event → ℕ → ByteArray}

/-- Events give pages: two runs with the same events before the squeeze of the work of a stage,
one with the answers `a` and one with the answers `a'`, have the same key of this stage, when
`a` and `a'` agree at each squeeze of these events. -/
theorem addressAt_of_events (ideal : pub.sponge.ideal = some a) {events : List Duplex.Event}
    {k : ℕ} (agree : AgreeOn events a a') (stage : M.Stage pub events k proof messages)
    (stage' : M.Stage (pub.reideal (some a')) events k proof' messages')
    (tLast : ℕ → Rq Common.terminal.innerDegree) (eLast : Rq Common.terminal.innerDegree)
    (total : ℕ) :
    M.addressAt (pub.reideal (some a')) proof' messages' tLast eLast total k =
      M.addressAt pub proof messages tLast eLast total k := by
  obtain ⟨inside, decoded, ran, same⟩ := M.stage_of_reideal ideal agree stage'
  have moved : M.addressAt (pub.reideal (some a')) proof' messages' tLast eLast total k =
      M.addressAt pub proof' messages' tLast eLast total k :=
    M.addressAt_reideal ideal inside ran (same ▸ agree) tLast eLast total
  exact moved.trans (M.address_causal ⟨inside, decoded, ran, same⟩ stage tLast eLast total)

/-- Pages give events: on a script of the schedule, two runs with the same key of a stage, one with
the answers `a` and one with the answers `a'`, have the same events before the squeeze of the
work of this stage, when `a` and `a'` agree at each squeeze of the events of the second run. -/
theorem eventsAt_of_address (erased : pub.ops.toList.map Op.erase = skeleton M.base)
    (ideal : pub.sponge.ideal = some a) {k : ℕ} (inside : k < M.n) {total : ℕ} (long : k ≤ total)
    {rest rest' : ℕ} (decoded : decode pub.ops proof = .ok (messages, rest))
    (decoded' : decode pub.ops proof' = .ok (messages', rest'))
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (M.stageIndex pub k))
      (channelStart pub)).1 = .ok ())
    (ran' : (runFrom (pub.reideal (some a')) proof' messages'
      (pub.ops.zipIdx.toList.take (M.stageIndex pub k))
      (channelStart (pub.reideal (some a')))).1 = .ok ())
    (agree : AgreeOn (M.eventsAt (pub.reideal (some a')) proof' messages' k) a a')
    {tLast tLast' : ℕ → Rq Common.terminal.innerDegree}
    {eLast eLast' : Rq Common.terminal.innerDegree}
    (same : M.addressAt pub proof messages tLast eLast total k =
      M.addressAt (pub.reideal (some a')) proof' messages' tLast' eLast' total k) :
    M.eventsAt pub proof messages k = M.eventsAt (pub.reideal (some a')) proof' messages' k := by
  have back := M.stage_of_reideal ideal agree ⟨inside, ⟨rest', decoded'⟩, ran', rfl⟩
  obtain ⟨-, -, ranBack, events⟩ := back
  have moved : M.addressAt (pub.reideal (some a')) proof' messages' tLast' eLast' total
      k = M.addressAt pub proof' messages' tLast' eLast' total k :=
    M.addressAt_reideal ideal inside ranBack (events ▸ agree) tLast' eLast' total
  rw [← events]
  exact M.address_events erased inside long decoded decoded' ran ranBack (same.trans moved)

/-- `resolve` reads the answers of the sponge only at the squeezes of its events. -/
theorem resolve_reideal (bits : M.Bits pub) (ideal : pub.sponge.ideal = some a)
    {events : List Duplex.Event} (agree : AgreeOn events a a')
    (record : List (ByteArray × ByteArray)) (total : ℕ) :
    M.resolve total (pub.reideal (some a')) record events =
      M.resolve total pub record events := by
  by_cases found : ∃ stage : ℕ × ByteArray × Array Message,
      M.Stage pub events stage.1 stage.2.1 stage.2.2
  · obtain ⟨⟨k, proof, messages⟩, stage⟩ := found
    have bits' : M.Bits (pub.reideal (some a')) := bits
    rw [M.resolve_stage bits stage record total,
      M.resolve_stage bits' (M.stage_reideal ideal agree stage) record total]
    exact congrArg some (M.recordAddress_reideal ideal agree stage record total)
  · have missing : ¬∃ stage : ℕ × ByteArray × Array Message,
        M.Stage (pub.reideal (some a')) events stage.1 stage.2.1 stage.2.2 := by
      rintro ⟨⟨k, proof, messages⟩, stage⟩
      exact found ⟨(k, proof, messages), M.stage_of_reideal ideal agree stage⟩
    unfold Paged.resolve
    rw [dite_eq_right found, dite_eq_right missing]

/-- `resolve` of Akita Lemma 10.47 for the schedule with the answers of the sponge as an
argument: `resolve` for the public input with the answers `answer` in its sponge. -/
noncomputable def resolveWith (total : ℕ) (pub : Public)
    (answer : List Duplex.Event → ℕ → ByteArray) (record : List (ByteArray × ByteArray))
    (events : List Duplex.Event) : Option (Address M.Wire total) :=
  M.resolve total (pub.reideal (some answer)) record events

/-- `resolveWith` reads the answers only at the squeezes of its events. -/
theorem resolveWith_agree (bits : M.Bits pub) {events : List Duplex.Event}
    (agree : AgreeOn events a a') (record : List (ByteArray × ByteArray)) (total : ℕ) :
    M.resolveWith total pub a record events = M.resolveWith total pub a' record events :=
  (M.resolve_reideal (pub := pub.reideal (some a)) bits rfl agree record total).symm

/-- On a script of the schedule, for each answers and each record: a key that `resolveWith`
gives for `events` has `back` equal to `events`. -/
theorem resolveWith_back (erased : pub.ops.toList.map Op.erase = skeleton M.base)
    {total : ℕ} (long : (M.n - 1) ≤ total) (record : List (ByteArray × ByteArray))
    (events : List Duplex.Event) (address : Address M.Wire total)
    (resolved : M.resolveWith total pub a record events = some address) :
    M.back (pub.reideal (some a)) address = events :=
  M.resolves (pub := pub.reideal (some a)) erased long record events address resolved

/-- For each answer function `a'` and each run with it: `resolveWith` with answers `a` that
agree with `a'` at each squeeze of the events of the stage `k` of the run is the key of this
stage, with the conditions of `resolve_eq` on the record of the digest queries. -/
theorem resolveWith_eq (bits : M.Bits pub) {k : ℕ} (inside : k < M.n) {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (ran : (runFrom (pub.reideal (some a')) proof messages
      (pub.ops.zipIdx.toList.take (M.stageIndex pub k))
      (channelStart (pub.reideal (some a')))).1 = .ok ())
    (agree : AgreeOn (M.eventsAt (pub.reideal (some a')) proof messages k) a a')
    {record : List (ByteArray × ByteArray)} {tLast : ℕ → Rq Common.terminal.innerDegree}
    {eLast : Rq Common.terminal.innerDegree}
    (tListed : M.tFirst ≤ k →
      (tInput Common.terminal tLast, M.tDigestAt (pub.reideal (some a')) proof messages k) ∈ record ∧
      ∀ input, (input, M.tDigestAt (pub.reideal (some a')) proof messages k) ∈ record →
        input = tInput Common.terminal tLast)
    (eListed : (M.n - 1) ≤ k →
      (eInput eLast, M.eDigestAt (pub.reideal (some a')) proof messages k) ∈ record ∧
      ∀ input, (input, M.eDigestAt (pub.reideal (some a')) proof messages k) ∈ record →
        input = eInput eLast)
    (total : ℕ) :
    M.resolveWith total pub a record (M.eventsAt (pub.reideal (some a')) proof messages k) =
      some (M.addressAt (pub.reideal (some a')) proof messages tLast eLast total k) := by
  have bits' : M.Bits (pub.reideal (some a')) := bits
  rw [M.resolveWith_agree bits agree record total]
  exact M.resolve_eq bits' inside decoded ran tListed eListed total

end Functions

end Paged

end NightstreamFPrime.Spec.Compression.Akita.Replay
