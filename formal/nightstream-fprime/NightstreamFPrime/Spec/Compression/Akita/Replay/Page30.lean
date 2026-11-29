import NightstreamFPrime.Spec.Compression.Akita.Replay.Page30Trace

/-! The page of each stage of the model from the state of the replay before the work of the
stage, causal and injective, for the two rows of `key30.aks` (Akita revision `d50f700`;
ePrint 2026/1983, revision of 2026-11-23, Figure 4, Section 9 with (136) and Section 10.3;
`docs/akita-work/w20/design.md`, decisions D2 and D3; `docs/akita-work/w22/key30-plan.md`,
phase P5; `Replay/JoinStage.lean`, `Replay/PageAt.lean`, `Replay/Resolve.lean` and
`Replay/VerifierRun20.lean` have the forms for `key20.aks`).

- `noteOf30_core`: `noteOf30` reads a state only through its core.
- `noteAt30 … k` is `noteOf30` on the state before the work of the stage `k`, with the trace
  `Stages.traceAt` of the stage for `k < 587`. `noteAt30_causal`: it is a function of the events
  of the sponge before the squeeze of this work and of the last blocks.
- `pageAt30 … k` has the data `noteAt30 … k`, the cells `cellsAt30 … k` and the nonce 0.
  `pageAt30_causal`, `pageAt30_trace`, `pageAt30_events`: the page `k < 587` is a function of
  the events before the squeeze of the work of the stage `k`, and the pages `0 … k` give these
  events.
- `stagePage30 … j` is `pageAt30 … j` with the last block of `t` from the page 493 and the last
  block of `e` from the page 586, and zero before.
- `page30_reideal`, `page30_withDigest`, `page30_congr`, `address30_causal`, `address30_events`
  are the facts of the pages of the structure `Paged` for the stage script `table30`, and
  `paged30_fields` states them in the form of the fields. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address wireAddress)

open Replayer

section Note

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] (r : Key30.Row) (pub : Public)

/-- `noteOf30` reads a state only through its core. -/
theorem noteOf30_core {s s' : Replayer} (same : core s = core s')
    (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree) :
    noteOf30 (E := E) r pub s tLast eLast = noteOf30 r pub s' tLast eLast := by
  have recorded : recordedIn s = recordedIn s' := congrArg Core.recorded same
  have fields : ∀ k, s.fields.get? k = s'.fields.get? k :=
    fun k => congrFun (congrArg Core.fields same) k
  have bytes : ∀ k, s.derived.bytes.get? k = s'.derived.bytes.get? k :=
    fun k => congrFun (congrArg Core.bytes same) k
  simp only [noteOf30, rootClaimIn30, offClaimIn, offValueIn, offPointIn, packClaimIn,
    traceClaimIn, terminalStatementIn30, responseIn30, terminalMessagesIn, bytesIn, firstIn,
    recorded, fields, bytes]

end Note

section Pages

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] (r : Key30.Row)
  (pub : Public) (proof proof' : ByteArray) (messages messages' : Array Message)
  (tLast tLast' : ℕ → Rq Key30.terminal.innerDegree)
  (eLast eLast' : Rq Key30.terminal.innerDegree)

/-- The `Note` of the wire message `k` of the model: `noteOf30` on the state of the replay before
the work of the stage `k`, with the trace of the stage for `k < 587`. -/
noncomputable def noteAt30 (k : ℕ) : Key30.Note r E :=
  { noteOf30 r pub (stateBefore pub proof messages pub.ops ((stageTable30 r).stageIndex pub k))
      tLast eLast with
    trace := if k < 587 then (stageTable30 r).traceAt pub proof messages k
      else Extract.Trace.empty 5 16384 }

/-- The page `k` of a proof from the state of the replay before the work of the stage `k`: the
data `noteAt30 … k`, the cells `cellsAt30 … k` and the nonce 0. -/
noncomputable def pageAt30 (k : ℕ) : Key30.Wire r E :=
  ⟨noteAt30 r pub proof messages tLast eLast k, cellsAt30 E pub proof messages r k, 0⟩

/-- The page `j` of the key of a stage: `pageAt30 … j` with the last block of `t` for
`493 ≤ j` and the last block of `e` for `586 ≤ j`, and zero before. The events before the work
of the stage `j` fix these blocks through their digests. -/
noncomputable def stagePage30 (j : ℕ) : Key30.Wire r E :=
  pageAt30 r pub proof messages (if 493 ≤ j then tLast else fun _ => 0)
    (if 586 ≤ j then eLast else 0) j

variable {r pub proof proof' messages messages'}

/-- The `Note` of the wire message `k < 587` of the model is a function of the public input, the
events of the sponge before the squeeze of the work of the stage `k` and the last blocks. -/
theorem noteAt30_causal (member : r ∈ Key30.rows) {k : ℕ} (inside : k < 587) {rest rest' : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (decoded' : decode pub.ops proof' = .ok (messages', rest'))
    (ran : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take ((stageTable30 r).stageIndex pub k)) (channelStart pub)).1 =
        .ok ())
    (ran' : (runFrom pub proof' messages'
      (pub.ops.zipIdx.toList.take ((stageTable30 r).stageIndex pub k)) (channelStart pub)).1 =
        .ok ())
    (events : (stageTable30 r).eventsAt pub proof messages k =
      (stageTable30 r).eventsAt pub proof' messages' k) :
    noteAt30 (E := E) r pub proof messages tLast eLast k =
      noteAt30 r pub proof' messages' tLast eLast k := by
  have core := core_causal pub proof proof' messages messages' _ decoded decoded' ran ran'
    (eventsBefore_parts (i := (stageTable30 r).stageIndex pub k) events).2
  have strings : (stageTable30 r).inputs pub proof messages k =
      (stageTable30 r).inputs pub proof' messages' k :=
    ((table30 r member).stage_causal inside decoded decoded' ran ran' events k (Nat.le_refl k)).2
  unfold noteAt30 Stages.traceAt
  rw [noteOf30_core r pub core tLast eLast, strings]

/-- The page `k < 587` is a function of the public input, the events of the sponge before the
squeeze of the work of the stage `k` and the last blocks. -/
theorem pageAt30_causal (member : r ∈ Key30.rows) {k : ℕ} (inside : k < 587) {rest rest' : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (decoded' : decode pub.ops proof' = .ok (messages', rest'))
    (ran : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take ((stageTable30 r).stageIndex pub k)) (channelStart pub)).1 =
        .ok ())
    (ran' : (runFrom pub proof' messages'
      (pub.ops.zipIdx.toList.take ((stageTable30 r).stageIndex pub k)) (channelStart pub)).1 =
        .ok ())
    (events : (stageTable30 r).eventsAt pub proof messages k =
      (stageTable30 r).eventsAt pub proof' messages' k) :
    pageAt30 (E := E) r pub proof messages tLast eLast k =
      pageAt30 r pub proof' messages' tLast eLast k := by
  unfold pageAt30
  rw [noteAt30_causal tLast eLast member inside decoded decoded' ran ran' events,
    cellsAt30_causal E decoded decoded' ran ran' events]

/-- The trace of the page `k < 587`. -/
theorem pageAt30_trace {k : ℕ} (inside : k < 587) :
    (pageAt30 (E := E) r pub proof messages tLast eLast k).data.trace =
      (stageTable30 r).traceAt pub proof messages k := by
  show (if k < 587 then (stageTable30 r).traceAt pub proof messages k
    else Extract.Trace.empty 5 16384) = _
  rw [ite_eq_left inside]

/-- On a script of `layout30 r`, the pages `0 … k` give the events of the sponge before the
squeeze of the work of the stage `k`: two proofs with their decoded messages, whose runs have no
stop before this work and have the same pages `j ≤ k`, for each last blocks, have the same
events. -/
theorem pageAt30_events (member : r ∈ Key30.rows)
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0)) {k : ℕ}
    (inside : k < 587) {rest rest' : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (decoded' : decode pub.ops proof' = .ok (messages', rest'))
    (ran : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take ((stageTable30 r).stageIndex pub k)) (channelStart pub)).1 =
        .ok ())
    (ran' : (runFrom pub proof' messages'
      (pub.ops.zipIdx.toList.take ((stageTable30 r).stageIndex pub k)) (channelStart pub)).1 =
        .ok ())
    {block block' : ℕ → ℕ → Rq Key30.terminal.innerDegree}
    {part part' : ℕ → Rq Key30.terminal.innerDegree}
    (pages : ∀ j ≤ k, pageAt30 (E := E) r pub proof messages (block j) (part j) j =
      pageAt30 r pub proof' messages' (block' j) (part' j) j) :
    (stageTable30 r).eventsAt pub proof messages k =
      (stageTable30 r).eventsAt pub proof' messages' k :=
  ((table30 r member).stage_alike inside decoded decoded' ran ran' fun j le =>
    (table30 r member).traceAt_inj erased decoded decoded' (Nat.lt_of_le_of_lt le inside)
      (fits30_table member (Nat.lt_of_le_of_lt le inside))
      ((pageAt30_trace (E := E) (block j) (part j) (Nat.lt_of_le_of_lt le inside)).symm.trans
        ((congrArg (fun w : Key30.Wire r E => w.data.trace) (pages j le)).trans
          (pageAt30_trace (E := E) (block' j) (part' j) (Nat.lt_of_le_of_lt le inside))))).2

/-- A page reads only the rows `0, …, n_A − 1` of the last block of `t`. -/
theorem pageAt30_rows (k : ℕ) :
    pageAt30 (E := E) r pub proof messages (rowsOf Key30.terminal tLast) eLast k =
      pageAt30 r pub proof messages tLast eLast k := by
  simp only [pageAt30, noteAt30, noteOf30, terminalStatementIn30, stateOf_rows]

variable {tLast tLast' eLast eLast'}

/-- The page `j` reads the rows `0, …, n_A − 1` of the last block of `t` only for `493 ≤ j`, and
the last block of `e` only for `586 ≤ j`. -/
theorem page30_congr {j : ℕ}
    (rows : 493 ≤ j → rowsOf Key30.terminal tLast = rowsOf Key30.terminal tLast')
    (block : 586 ≤ j → eLast = eLast') :
    stagePage30 (E := E) r pub proof messages tLast eLast j =
      stagePage30 r pub proof messages tLast' eLast' j := by
  have partials : (if 586 ≤ j then eLast else 0) = if 586 ≤ j then eLast' else 0 := by
    by_cases late : 586 ≤ j
    · rw [ite_eq_left late, ite_eq_left late, block late]
    · rw [ite_eq_right late, ite_eq_right late]
  unfold stagePage30
  rw [partials]
  by_cases late : 493 ≤ j
  · rw [ite_eq_left late, ite_eq_left late]
    exact (pageAt30_rows tLast _ j).symm.trans
      ((congrArg (fun t => pageAt30 r pub proof messages t (if 586 ≤ j then eLast' else 0) j)
        (rows late)).trans (pageAt30_rows tLast' _ j))
  · rw [ite_eq_right late, ite_eq_right late]

variable (tLast eLast)

/-- A page with the answers `a'` in the sponge of the public input is the page of the public
input, when the state before the work of its stage is the state of the public input with the
answers `a'`. -/
theorem page30_reideal {a' : List Duplex.Event → ℕ → ByteArray} {k : ℕ}
    (state : stateBefore (pub.reideal (some a')) proof messages (pub.reideal (some a')).ops
        ((stageTable30 r).stageIndex (pub.reideal (some a')) k) =
      reideal (stateBefore pub proof messages pub.ops ((stageTable30 r).stageIndex pub k))
        (some a')) :
    stagePage30 (E := E) r (pub.reideal (some a')) proof messages tLast eLast k =
      stagePage30 r pub proof messages tLast eLast k := by
  have note : noteOf30 (E := E) r (pub.reideal (some a'))
      (reideal (stateBefore pub proof messages pub.ops ((stageTable30 r).stageIndex pub k))
        (some a')) (if 493 ≤ k then tLast else fun _ => 0) (if 586 ≤ k then eLast else 0) =
      noteOf30 r pub (stateBefore pub proof messages pub.ops ((stageTable30 r).stageIndex pub k))
        (if 493 ≤ k then tLast else fun _ => 0) (if 586 ≤ k then eLast else 0) :=
    noteOf30_core r pub (core_reideal _ _) _ _
  have recvs : recvs30 E (pub.reideal (some a'))
      (reideal (stateBefore pub proof messages pub.ops ((stageTable30 r).stageIndex pub k))
        (some a')) r k =
      recvs30 E pub (stateBefore pub proof messages pub.ops ((stageTable30 r).stageIndex pub k))
        r k :=
    recvs30_core pub E (core_reideal _ _) r k
  unfold stagePage30 pageAt30 noteAt30 cellsAt30
  rw [state, note, recvs]
  rfl

/-- A page with the hash `digest` is the page of the public input, when the state before the
work of its stage does not read the hash. -/
theorem page30_withDigest {digest : ByteArray → ByteArray} {k : ℕ}
    (state : stateBefore (pub.withDigest digest) proof messages (pub.withDigest digest).ops
        ((stageTable30 r).stageIndex (pub.withDigest digest) k) =
      stateBefore pub proof messages pub.ops ((stageTable30 r).stageIndex pub k)) :
    stagePage30 (E := E) r (pub.withDigest digest) proof messages tLast eLast k =
      stagePage30 r pub proof messages tLast eLast k := by
  unfold stagePage30 pageAt30 noteAt30 cellsAt30
  rw [state]
  rfl

/-- The key of a stage is a function of the events before the squeeze of its work and of the last
blocks. -/
theorem address30_causal (member : r ∈ Key30.rows) {events : List Duplex.Event} {k : ℕ}
    (stage : (stageTable30 r).Stage pub events k proof messages)
    (stage' : (stageTable30 r).Stage pub events k proof' messages') (total : ℕ) :
    wireAddress (stagePage30 (E := E) r pub proof messages tLast eLast) total k =
      wireAddress (stagePage30 r pub proof' messages' tLast eLast) total k := by
  obtain ⟨inside, ⟨rest, decoded⟩, ran, same⟩ := stage
  obtain ⟨-, ⟨rest', decoded'⟩, ran', same'⟩ := stage'
  have causal := (table30 r member).stage_causal inside decoded decoded' ran ran'
    (same.trans same'.symm)
  refine Extract.wireAddress_congr (fun j le => ?_) total
  exact pageAt30_causal _ _ member (Nat.lt_of_le_of_lt le inside) decoded decoded'
    (stateBefore_le pub proof messages pub.ops
      ((table30 r member).stageIndex_mono pub le inside) ran).1
    (stateBefore_le pub proof' messages' pub.ops
      ((table30 r member).stageIndex_mono pub le inside) ran').1 (causal j le).1

variable {tLast eLast}

/-- On a script of `layout30 r`, the key of a stage gives the events before the squeeze of its
work, for each last blocks. -/
theorem address30_events (member : r ∈ Key30.rows)
    (erased : pub.ops.toList.map Op.erase = skeleton (layout30 r 0 0)) {k : ℕ}
    (inside : k < 587) {total : ℕ} (long : k ≤ total) {rest rest' : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest))
    (decoded' : decode pub.ops proof' = .ok (messages', rest'))
    (ran : (runFrom pub proof messages
      (pub.ops.zipIdx.toList.take ((stageTable30 r).stageIndex pub k)) (channelStart pub)).1 =
        .ok ())
    (ran' : (runFrom pub proof' messages'
      (pub.ops.zipIdx.toList.take ((stageTable30 r).stageIndex pub k)) (channelStart pub)).1 =
        .ok ())
    (same : wireAddress (stagePage30 (E := E) r pub proof messages tLast eLast) total k =
      wireAddress (stagePage30 r pub proof' messages' tLast' eLast') total k) :
    (stageTable30 r).eventsAt pub proof messages k =
      (stageTable30 r).eventsAt pub proof' messages' k :=
  pageAt30_events (E := E) member erased inside decoded decoded' ran ran'
    (pages_of_wireAddress long same)

end Pages

section Fields

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row}

/-- The facts of the pages of `Paged` for the stage script `table30 r member` with the pages
`stagePage30`, each in the form of its field: `page_reideal`, `page_withDigest`, `page_congr`,
`address_causal` and `address_events`. -/
theorem paged30_fields (member : r ∈ Key30.rows) :
    (∀ {pub : Public} {proof : ByteArray} {messages : Array Message}
        {a' : List Duplex.Event → ℕ → ByteArray} (tLast : ℕ → Rq Key20.terminal.innerDegree)
        (eLast : Rq Key20.terminal.innerDegree) {k : ℕ},
      stateBefore (pub.reideal (some a')) proof messages (pub.reideal (some a')).ops
          ((table30 r member).stageIndex (pub.reideal (some a')) k) =
        reideal (stateBefore pub proof messages pub.ops ((table30 r member).stageIndex pub k))
          (some a') →
      stagePage30 (E := E) r (pub.reideal (some a')) proof messages tLast eLast k =
        stagePage30 r pub proof messages tLast eLast k) ∧
    (∀ {pub : Public} {digest : ByteArray → ByteArray} {proof : ByteArray}
        {messages : Array Message} (tLast : ℕ → Rq Key20.terminal.innerDegree)
        (eLast : Rq Key20.terminal.innerDegree) {k : ℕ},
      stateBefore (pub.withDigest digest) proof messages (pub.withDigest digest).ops
          ((table30 r member).stageIndex (pub.withDigest digest) k) =
        stateBefore pub proof messages pub.ops ((table30 r member).stageIndex pub k) →
      stagePage30 (E := E) r (pub.withDigest digest) proof messages tLast eLast k =
        stagePage30 r pub proof messages tLast eLast k) ∧
    (∀ {pub : Public} {proof : ByteArray} {messages : Array Message}
        {tLast tLast' : ℕ → Rq Key20.terminal.innerDegree}
        {eLast eLast' : Rq Key20.terminal.innerDegree} {j : ℕ},
      ((table30 r member).tFirst ≤ j →
        rowsOf Key20.terminal tLast = rowsOf Key20.terminal tLast') →
      ((table30 r member).n - 1 ≤ j → eLast = eLast') →
      stagePage30 (E := E) r pub proof messages tLast eLast j =
        stagePage30 r pub proof messages tLast' eLast' j) ∧
    (∀ {pub : Public} {proof proof' : ByteArray} {messages messages' : Array Message}
        {events : List Duplex.Event} {k : ℕ},
      (table30 r member).Stage pub events k proof messages →
      (table30 r member).Stage pub events k proof' messages' →
      ∀ (tLast : ℕ → Rq Key20.terminal.innerDegree) (eLast : Rq Key20.terminal.innerDegree)
        (total : ℕ),
      wireAddress (stagePage30 (E := E) r pub proof messages tLast eLast) total k =
        wireAddress (stagePage30 r pub proof' messages' tLast eLast) total k) ∧
    (∀ {pub : Public} {proof proof' : ByteArray} {messages messages' : Array Message},
      pub.ops.toList.map Op.erase = skeleton (table30 r member).base →
      ∀ {k : ℕ}, k < (table30 r member).n → ∀ {total : ℕ}, k ≤ total →
      ∀ {rest rest' : ℕ}, decode pub.ops proof = .ok (messages, rest) →
      decode pub.ops proof' = .ok (messages', rest') →
      (runFrom pub proof messages
        (pub.ops.zipIdx.toList.take ((table30 r member).stageIndex pub k))
        (channelStart pub)).1 = .ok () →
      (runFrom pub proof' messages'
        (pub.ops.zipIdx.toList.take ((table30 r member).stageIndex pub k))
        (channelStart pub)).1 = .ok () →
      ∀ {tLast tLast' : ℕ → Rq Key20.terminal.innerDegree}
        {eLast eLast' : Rq Key20.terminal.innerDegree},
      wireAddress (stagePage30 (E := E) r pub proof messages tLast eLast) total k =
        wireAddress (stagePage30 r pub proof' messages' tLast' eLast') total k →
      (table30 r member).eventsAt pub proof messages k =
        (table30 r member).eventsAt pub proof' messages' k) :=
  ⟨fun tLast eLast => fun state => page30_reideal tLast eLast state,
    fun tLast eLast => fun state => page30_withDigest tLast eLast state,
    fun rows block => page30_congr rows block,
    fun stage stage' tLast eLast total => address30_causal tLast eLast member stage stage' total,
    fun erased => fun inside => fun long => fun decoded decoded' ran ran' => fun same =>
      address30_events member erased inside long decoded decoded' ran ran' same⟩

end Fields

end NightstreamFPrime.Spec.Compression.Akita.Replay
