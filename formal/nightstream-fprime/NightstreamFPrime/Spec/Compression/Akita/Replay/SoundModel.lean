import NightstreamFPrime.Spec.Compression.Akita.Replay.SoundBase

/-! The interface between the game layer of the soundness bound of the byte verifier and one
schedule (Akita revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Theorem 10.17,
Lemma 10.47 and Appendix E.1; `docs/akita-work/w22/key30-plan.md`, phase P6;
`Replay/VerifierRun20.lean` has the instance `model20` for `key20.aks`).

- `Stages`: the stage table of a schedule. `Script`: a stage table with the facts of its script. `Stages.stageIndex`, `Stages.eventsAt`, `Stages.Bits`,
  `Stages.Stage`, `Stages.tDigestAt`, `Stages.eDigestAt` are the stage data of a replay.
- `Paged`: a `Script` with the facts of its pages and its last blocks. `Model E Coord`: a
  `Paged` with the facts of its stage maps and its tower. Each field is a fact that the game layer takes from the stage
  modules and the join modules of the schedule.
- `Script.stageIndex_mono`, `Script.stageIndex_succ_le`, `Script.stageIndex_last`,
  `Script.stageIndex_le_last`, `Script.draws_of`: the order of the works and the draws of a stage.
- `Paged.addressAt`: the key of a stage, with `addressAt_take` and `addressAt_congr`.
- `Script.verifierRun_bound`, `Script.verifierRun_asked`: the verifier has at most `n` queries of
  the sponge and 2 queries of the digest oracle, and the base of each stage of an accepted proof
  is a query. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Prefix Address wireAddress)
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Sponge (split answerOf spongeOf)
open Replayer

attribute [local instance low] Classical.propDecidable

/-- The stage table of a schedule: the count `n` of the stages, the index `work k` of the work of
the stage `k` in the script, its work bits `bits k`, a layout `base` with the skeleton of each
layout of the schedule, the condition `Fits` on a layout, the first stage `tFirst` whose page has
the last block of `t`, and the level number `depth` of the terminal. -/
structure Stages where
  n : ℕ
  work : ℕ → ℕ
  bits : ℕ → ℕ
  base : Layout
  Fits : Layout → Prop
  tFirst : ℕ
  depth : ℕ

namespace Stages

variable (T : Stages)

/-- The skeleton with the index of each operation. -/
abbrev sk : List (Op × ℕ) := (skeleton T.base).zipIdx

/-- The index of the work of the stage `k`, and the index of the terminal for `n ≤ k`. -/
def stageIndex (pub : Public) (k : ℕ) : ℕ :=
  if k < T.n then T.work k else pub.ops.size - 1

theorem stageIndex_lt (pub : Public) {k : ℕ} (inside : k < T.n) :
    T.stageIndex pub k = T.work k :=
  ite_eq_left inside

/-- The count of the draws directly after the work of the stage `k`. -/
def drawCount (k : ℕ) : ℕ :=
  ((T.sk.drop (T.work k + 1)).takeWhile fun x => isDraw x.1).length

/-- The events of the sponge directly before the squeeze of the work of the stage `k`. -/
def eventsAt (pub : Public) (proof : ByteArray) (messages : Array Message) (k : ℕ) :
    List Duplex.Event :=
  (inputsFrom proof messages
      ((pub.ops.zipIdx.toList.take (T.stageIndex pub k + 1)).drop (T.stageIndex pub k))
      (readCount (pub.ops.zipIdx.toList.take (T.stageIndex pub k)))).map Duplex.Event.absorb ++
    (stateBefore pub proof messages pub.ops (T.stageIndex pub k)).sponge.events

/-- The work of each stage is in the script with the work bits of the table. -/
def Bits (pub : Public) : Prop :=
  ∀ k, k < T.n → ∃ site level,
    pub.ops[T.stageIndex pub k]? = some (.work site level (T.bits k))

/-- `events` are the events before the squeeze of the work of the stage `k` of the proof with
its decoded messages, whose run has no stop before this work. -/
def Stage (pub : Public) (events : List Duplex.Event) (k : ℕ) (proof : ByteArray)
    (messages : Array Message) : Prop :=
  k < T.n ∧ (∃ rest, decode pub.ops proof = .ok (messages, rest)) ∧
    (runFrom pub proof messages (pub.ops.zipIdx.toList.take (T.stageIndex pub k))
      (channelStart pub)).1 = .ok () ∧
    T.eventsAt pub proof messages k = events

/-- The digest of the last block of `t` in the state before the work of the stage `k`. -/
def tDigestAt (pub : Public) (proof : ByteArray) (messages : Array Message) (k : ℕ) : ByteArray :=
  (terminalMessagesIn (stateBefore pub proof messages pub.ops (T.stageIndex pub k)) T.depth).tDigest

/-- The digest of the last block of `e` in the state before the work of the stage `k`. -/
def eDigestAt (pub : Public) (proof : ByteArray) (messages : Array Message) (k : ℕ) : ByteArray :=
  (terminalMessagesIn (stateBefore pub proof messages pub.ops (T.stageIndex pub k)) T.depth).eDigest

end Stages

/-- The type of an output of the extractor of a checkpoint structure. -/
abbrev outputOf {Addr Point Coord Slot Proof Cert Break Cand Key Witness : Type}
    (_ : Structure Addr Point Coord Slot Proof Cert Break Cand Key Witness) : Type :=
  Cert ⊕ Break

/-- A stage table with the facts of its script (`positive` to `quietLast`), of its replay
(`work_squeeze` to `stage_unique`) and of the two digests (`digest_causal`, `digest_late`). -/
structure Script extends Stages where
  positive : 0 < n
  late : tFirst < n
  erased : ∀ {L : Layout} {plan : Array Run} {ops : Array Op}, Fits L →
    script L plan = .ok ops → ops.toList.map Op.erase = skeleton base
  work_bits : ∀ {L : Layout} {plan : Array Run} {ops : Array Op}, Fits L →
    script L plan = .ok ops → ∀ x ∈ ops.zipIdx.toList, ∀ site level, x.1 ≠ .work site level 0
  askCount : Verifier.askCount toStages.sk false = n
  digestCount : Verifier.digestCount toStages.sk = 2
  bits_ne_zero : ∀ {k : ℕ}, k < n → bits k ≠ 0
  bits_of_scripted : ∀ {pub : Public}, Fits pub.layout →
    script pub.layout pub.plan = .ok pub.ops → toStages.Bits pub
  free : ∀ {L : Layout} {plan : Array Run} {ops : Array Op}, Fits L →
    script L plan = .ok ops → ∀ {j : ℕ}, j < ops.size - 1 →
    ∀ level, ops[j]? ≠ some (.terminal level)
  quiet : ∀ {k : ℕ}, k + 1 < n →
    work k + 1 + toStages.drawCount k ≤ work (k + 1) ∧
      ∀ x ∈ (toStages.sk.take (work (k + 1))).drop (work k + 1 + toStages.drawCount k),
        isWork x.1 = false ∧ isDraw x.1 = false
  start : ∀ x ∈ toStages.sk.take (work 0), isWork x.1 = false ∧ isDraw x.1 = false
  quietLast : ∀ {k last : ℕ}, k + 1 = n → (skeleton base).length = last + 1 →
    work k + 1 + toStages.drawCount k ≤ last ∧
      ∀ x ∈ (toStages.sk.take last).drop (work k + 1 + toStages.drawCount k),
        isWork x.1 = false ∧ isDraw x.1 = false
  work_squeeze : ∀ {pub : Public} {proof : ByteArray} {messages : Array Message} {k : ℕ}
      {site : Site} {level count : ℕ},
    pub.ops[toStages.stageIndex pub k]? = some (.work site level count) → count ≠ 0 →
    (runFrom pub proof messages (pub.ops.zipIdx.toList.take (toStages.stageIndex pub k + 1))
      (channelStart pub)).1 = .ok () →
    ∀ {answer : List Duplex.Event → ℕ → ByteArray}, pub.sponge.ideal = some answer →
    ∃ m, messages[(stateBefore pub proof messages pub.ops (toStages.stageIndex pub k)).next]? =
        some m ∧
      toStages.eventsAt pub proof messages k =
        .absorb ((Op.work site level count).input proof m) ::
          (stateBefore pub proof messages pub.ops (toStages.stageIndex pub k)).sponge.events ∧
      (((stateBefore pub proof messages pub.ops (toStages.stageIndex pub k)).sponge.absorb
        ((Op.work site level count).input proof m)).squeeze 8).1 =
          answer (toStages.eventsAt pub proof messages k) 8 ∧
      (stateBefore pub proof messages pub.ops (toStages.stageIndex pub k + 1)).sponge.events =
        .squeeze 8 :: toStages.eventsAt pub proof messages k
  draw_squeeze : ∀ {pub : Public} {proof : ByteArray} {messages : Array Message} {k c : ℕ}
      {site : Site} {level count : ℕ},
    pub.ops[toStages.stageIndex pub k]? = some (.work site level count) → count ≠ 0 →
    toStages.stageIndex pub k + 1 ≤ c →
    (∀ x ∈ (pub.ops.zipIdx.toList.take c).drop (toStages.stageIndex pub k + 1),
      isDraw x.1 = true) →
    (runFrom pub proof messages (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 = .ok () →
    ∀ {answer : List Duplex.Event → ℕ → ByteArray}, pub.sponge.ideal = some answer →
    (stateBefore pub proof messages pub.ops c).sponge.events =
        (((pub.ops.zipIdx.toList.take c).drop (toStages.stageIndex pub k + 1)).reverse.map
          fun x => Duplex.Event.squeeze x.1.drawBytes) ++
            .squeeze 8 :: toStages.eventsAt pub proof messages k ∧
      ∀ size, size ≠ 0 →
        ((stateBefore pub proof messages pub.ops c).sponge.squeeze size).1 =
          answer ((((pub.ops.zipIdx.toList.take c).drop
            (toStages.stageIndex pub k + 1)).reverse.map
              fun x => Duplex.Event.squeeze x.1.drawBytes) ++
                .squeeze 8 :: toStages.eventsAt pub proof messages k) size
  work_answer : ∀ {pub : Public} {proof : ByteArray} {messages : Array Message},
    toStages.Bits pub → ∀ {k : ℕ}, k < n →
    (runFrom pub proof messages (pub.ops.zipIdx.toList.take (toStages.stageIndex pub k + 1))
      (channelStart pub)).1 = .ok () →
    ∀ {answer : List Duplex.Event → ℕ → ByteArray}, pub.sponge.ideal = some answer →
    worked (answer (toStages.eventsAt pub proof messages k) 8) (bits k) = true
  stage_unique : ∀ {pub : Public} {proof proof' : ByteArray} {messages messages' : Array Message},
    toStages.Bits pub → ∀ {events : List Duplex.Event} {k k' : ℕ},
    toStages.Stage pub events k proof messages → toStages.Stage pub events k' proof' messages' →
    k = k'
  digest_causal : ∀ {pub : Public} {proof proof' : ByteArray} {messages messages' : Array Message}
      {events : List Duplex.Event} {k : ℕ},
    toStages.Stage pub events k proof messages → toStages.Stage pub events k proof' messages' →
    toStages.tDigestAt pub proof messages k = toStages.tDigestAt pub proof' messages' k ∧
      toStages.eDigestAt pub proof messages k = toStages.eDigestAt pub proof' messages' k
  digest_late : ∀ {pub : Public} (proof : ByteArray) (messages : Array Message),
    pub.ops.toList.map Op.erase = skeleton base → ∀ {j k : ℕ}, j ≤ k →
    (tFirst ≤ j →
      toStages.tDigestAt pub proof messages j = toStages.tDigestAt pub proof messages k) ∧
    (n - 1 ≤ j →
      toStages.eDigestAt pub proof messages j = toStages.eDigestAt pub proof messages k)

/-- A stage table with its script facts, its pages `page` with the wire type `Wire`, and its last
blocks `Last`. -/
structure Paged extends Script where
  Wire : Type
  page : Public → ByteArray → Array Message → (ℕ → Rq Key20.terminal.innerDegree) →
    Rq Key20.terminal.innerDegree → ℕ → Wire
  page_reideal : ∀ {pub : Public} {proof : ByteArray} {messages : Array Message}
      {a' : List Duplex.Event → ℕ → ByteArray} (tLast : ℕ → Rq Key20.terminal.innerDegree)
      (eLast : Rq Key20.terminal.innerDegree) {k : ℕ},
    stateBefore (pub.reideal (some a')) proof messages (pub.reideal (some a')).ops
        (toScript.stageIndex (pub.reideal (some a')) k) =
      reideal (stateBefore pub proof messages pub.ops (toScript.stageIndex pub k)) (some a') →
    page (pub.reideal (some a')) proof messages tLast eLast k =
      page pub proof messages tLast eLast k
  page_withDigest : ∀ {pub : Public} {digest : ByteArray → ByteArray} {proof : ByteArray}
      {messages : Array Message} (tLast : ℕ → Rq Key20.terminal.innerDegree)
      (eLast : Rq Key20.terminal.innerDegree) {k : ℕ},
    stateBefore (pub.withDigest digest) proof messages (pub.withDigest digest).ops
        (toScript.stageIndex (pub.withDigest digest) k) =
      stateBefore pub proof messages pub.ops (toScript.stageIndex pub k) →
    page (pub.withDigest digest) proof messages tLast eLast k =
      page pub proof messages tLast eLast k
  page_congr : ∀ {pub : Public} {proof : ByteArray} {messages : Array Message}
      {tLast tLast' : ℕ → Rq Key20.terminal.innerDegree}
      {eLast eLast' : Rq Key20.terminal.innerDegree} {j : ℕ},
    (tFirst ≤ j → rowsOf Key20.terminal tLast = rowsOf Key20.terminal tLast') →
    (n - 1 ≤ j → eLast = eLast') →
    page pub proof messages tLast eLast j = page pub proof messages tLast' eLast' j
  address_causal : ∀ {pub : Public} {proof proof' : ByteArray}
      {messages messages' : Array Message} {events : List Duplex.Event} {k : ℕ},
    toScript.Stage pub events k proof messages → toScript.Stage pub events k proof' messages' →
    ∀ (tLast : ℕ → Rq Key20.terminal.innerDegree) (eLast : Rq Key20.terminal.innerDegree)
      (total : ℕ),
    wireAddress (page pub proof messages tLast eLast) total k =
      wireAddress (page pub proof' messages' tLast eLast) total k
  address_events : ∀ {pub : Public} {proof proof' : ByteArray}
      {messages messages' : Array Message},
    pub.ops.toList.map Op.erase = skeleton base → ∀ {k : ℕ}, k < n → ∀ {total : ℕ}, k ≤ total →
    ∀ {rest rest' : ℕ}, decode pub.ops proof = .ok (messages, rest) →
    decode pub.ops proof' = .ok (messages', rest') →
    (runFrom pub proof messages (pub.ops.zipIdx.toList.take (toScript.stageIndex pub k))
      (channelStart pub)).1 = .ok () →
    (runFrom pub proof' messages' (pub.ops.zipIdx.toList.take (toScript.stageIndex pub k))
      (channelStart pub)).1 = .ok () →
    ∀ {tLast tLast' : ℕ → Rq Key20.terminal.innerDegree}
      {eLast eLast' : Rq Key20.terminal.innerDegree},
    wireAddress (page pub proof messages tLast eLast) total k =
      wireAddress (page pub proof' messages' tLast' eLast') total k →
    toScript.eventsAt pub proof messages k = toScript.eventsAt pub proof' messages' k
  Last : Public → ByteArray → Array Message → (ℕ → Rq Key20.terminal.innerDegree) →
    Rq Key20.terminal.innerDegree → Prop
  digests_asked : ∀ {L B C S D : ℕ} (pub : Public) (proof : ByteArray)
      (fs : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32)
      {messages : Array Message} {rest : ℕ}, Fits pub.layout →
    verifyProof (pub.withOracles fs hash) proof = .verdict .accept →
    decode (pub.withOracles fs hash).sealed.ops proof = .ok (messages, rest) →
    ∀ (fits : 4128 ≤ D) {tLast : ℕ → Rq Key20.terminal.innerDegree}
      {eLast : Rq Key20.terminal.innerDegree},
    Last (pub.withOracles fs hash).sealed proof messages tLast eLast →
    Sum.inr (strOf (eInput eLast) ((size_eInput20 eLast).trans_le
        (Nat.le_trans (by decide) fits))) ∈ (verifierRun pub proof).trace fs hash ∧
      Sum.inr (strOf (tInput Key20.terminal tLast) ((size_tInput20 tLast).trans_le fits)) ∈
        (verifierRun pub proof).trace fs hash
  digest_of_last : ∀ {pub : Public} {proof : ByteArray} {messages : Array Message},
    Fits pub.layout → runProof pub proof = .verdict .accept →
    ∀ {tLast : ℕ → Rq Key20.terminal.innerDegree} {eLast : Rq Key20.terminal.innerDegree},
    Last pub proof messages tLast eLast →
    (∀ k, tFirst ≤ k →
      pub.digest (tInput Key20.terminal tLast) = toScript.tDigestAt pub proof messages k) ∧
      ∀ k, n - 1 ≤ k → pub.digest (eInput eLast) = toScript.eDigestAt pub proof messages k

/-- A schedule for the game layer of Akita Lemma 10.47: a stage table with its script facts, its
pages and its last blocks, and the facts of its stage maps `phi` and readings `Readings` with the
block maps `Blocks`, and of its tower: the hypotheses `Hyp` of the bound, the acceptance
`accepts`, the extractor `extract`, and the bound `bound` with the numbers `eps` and `loss`. -/
structure Model (E : Type) [Fintype E] [Nonempty E] (Coord : Type) [Fintype Coord]
    [DecidableEq Coord] extends Paged where
  [finite : Finite Wire]
  Blocks : Type
  phi : ∀ {S C : ℕ}, Blocks → ℕ → (Option Coord → CodeSlot E) × Sponge.Y S C → Sponge.Y S C
  card_phi : ∀ {S C : ℕ} (blocks : Blocks) (k : ℕ) (y : Sponge.Y S C),
    Nat.card {x : (Option Coord → CodeSlot E) × Sponge.Y S C // phi blocks k x = y} =
      Fintype.card (Option Coord → CodeSlot E)
  Readings : ∀ {total : ℕ}, Public → ByteArray → Array Message →
    (List Duplex.Event → ℕ → ByteArray) → Blocks →
    Prefix Wire (Option Coord → CodeSlot E) total → Prop
  drawBytes : ℕ
  squeezes : ℕ
  Hyp : Public → Blocks → ℕ → Prop
  inside : ∀ {pub : Public} {blocks : Blocks} {total : ℕ}, Hyp pub blocks total → n ≤ total
  accepts : ∀ [DecidableEq E], Public → Blocks → (total : ℕ) →
    Prefix Wire (Option Coord → CodeSlot E) total → Prop
  Output : ∀ [DecidableEq E], Public → Blocks → ℕ → Type
  extract : ∀ [DecidableEq E], (pub : Public) → (blocks : Blocks) → (total : ℕ) →
    OracleComp (Address Wire total) (Option Coord → CodeSlot E) (ℕ → Wire) → (budget : ℕ) →
    (Address Wire total → Option Coord → CodeSlot E) →
    Tape (Address Wire total) (Option Coord) (CodeSlot E) budget total →
    Option (Output pub blocks total)
  eps : ℝ
  eps_nonneg : 0 ≤ eps
  loss : ℕ
  last_of_accepted : ∀ [DecidableEq E] {pub : Public} {blocks : Blocks} {total : ℕ},
    Hyp pub blocks total → Fits pub.layout →
    ∀ (sponge : Duplex) (digest : ByteArray → ByteArray) {proof : ByteArray}
      {messages : Array Message} {rest : ℕ},
    verifyProof ((pub.withSponge sponge).withDigest digest) proof = .verdict .accept →
    decode pub.ops proof = .ok (messages, rest) →
    ∃ (tLast : ℕ → Rq Key20.terminal.innerDegree) (eLast : Rq Key20.terminal.innerDegree),
      Last ((pub.withSponge sponge).withDigest digest).sealed proof messages tLast eLast
  readings_of_coupled : ∀ [DecidableEq E] {pub : Public} {blocks : Blocks} {total : ℕ},
    Hyp pub blocks total → Fits pub.layout →
    ∀ {L B C S D : ℕ} (fs : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32)
      {proof : ByteArray} {messages : Array Message} {rest : ℕ},
    runProof (pub.withOracles fs hash).sealed proof = .verdict .accept →
    decode pub.ops proof = .ok (messages, rest) → drawBytes ≤ C → squeezes ≤ S →
    ∀ {point : Prefix Wire (Option Coord → CodeSlot E) total},
    (∀ k < n, ∀ reply, point.reply k = some reply → ∀ base : Sponge.Base L B C,
      base.events = toScript.eventsAt (pub.withOracles fs hash).sealed proof messages k →
      ∃ y, fs base = phi blocks k (reply, y)) →
    Readings (pub.withOracles fs hash).sealed proof messages (answerOf fs) blocks point
  bound : ∀ [DecidableEq E] [Nonempty Coord] {pub : Public} {blocks : Blocks} {total : ℕ},
    Hyp pub blocks total → Fits pub.layout →
    ∀ (sponge : (Address Wire total → Option Coord → CodeSlot E) → Duplex)
      (digest : (Address Wire total → Option Coord → CodeSlot E) → ByteArray → ByteArray)
      (bytes : (Address Wire total → Option Coord → CodeSlot E) → ByteArray)
      (prover : OracleComp (Address Wire total) (Option Coord → CodeSlot E) (ℕ → Wire))
      {queries : ℕ},
    (Extract.transcript total (accepts pub.sealed blocks total)).Spread prover queries →
    ∀ {budget : ℕ}, 0 < budget →
    ∀ (good : (Address Wire total → Option Coord → CodeSlot E) → Prop),
    (∀ table,
      verifyProof ((pub.withSponge (sponge table)).withDigest (digest table)) (bytes table) =
        .verdict .accept → good table →
      ∃ (messages : Array Message) (rest : ℕ) (tLast : ℕ → Rq Key20.terminal.innerDegree)
        (eLast : Rq Key20.terminal.innerDegree) (answer : List Duplex.Event → ℕ → ByteArray),
        decode pub.ops (bytes table) = .ok (messages, rest) ∧
        (sponge table).ideal = some answer ∧
        Last ((pub.withSponge (sponge table)).withDigest (digest table)).sealed (bytes table)
          messages tLast eLast ∧
        n ≤ ((Extract.transcript total (accepts pub.sealed blocks total)).final prover
          table).rest.length ∧
        (∀ k ≤ n, ((Extract.transcript total (accepts pub.sealed blocks total)).final prover
            table).wire k =
          page ((pub.withSponge (sponge table)).withDigest (digest table)).sealed (bytes table)
            messages tLast eLast k) ∧
        Readings ((pub.withSponge (sponge table)).withDigest (digest table)).sealed (bytes table)
          messages answer blocks
          ((Extract.transcript total (accepts pub.sealed blocks total)).final prover table)) →
    𝔼 table, 𝔼 tape : Tape (Address Wire total) (Option Coord) (CodeSlot E) budget total,
        (if verifyProof ((pub.withSponge (sponge table)).withDigest (digest table))
            (bytes table) = .verdict .accept ∧
          good table ∧
          extract pub.sealed blocks total prover budget table tape = none then (1 : ℝ) else 0) ≤
      (queries + 1) * eps + (queries + 1) * loss / budget

attribute [instance] Model.finite

section Lists

/-- Each element of a list before the first element without the property has the property. -/
theorem mem_take_takeWhile {α : Type} (p : α → Bool) : ∀ (l : List α) {x : α},
    x ∈ l.take (l.takeWhile p).length → p x = true
  | [], _, member => absurd member (by simp)
  | a :: l, x, member => by
      by_cases holds : p a = true
      · rw [List.takeWhile_cons_of_pos holds, List.length_cons, List.take_succ_cons] at member
        rcases List.mem_cons.mp member with same | later
        · rw [same]
          exact holds
        · exact mem_take_takeWhile p l later
      · rw [List.takeWhile_cons_of_neg holds] at member
        exact absurd member (by simp)

end Lists

namespace Script

variable (M : Script)

section Order

theorem work_step {k : ℕ} (inside : k + 1 < M.n) : M.work k < M.work (k + 1) := by
  have fit := (M.quiet inside).1
  omega

theorem work_lt : ∀ {j k : ℕ}, j < k → k < M.n → M.work j < M.work k
  | _, 0, lt, _ => absurd lt (Nat.not_lt_zero _)
  | j, k + 1, lt, inside => by
      have step := M.work_step inside
      rcases Nat.lt_or_ge j k with less | ge
      · exact Nat.lt_trans (work_lt less (Nat.lt_of_succ_lt inside)) step
      · obtain rfl : j = k := Nat.le_antisymm (Nat.le_of_lt_succ lt) ge
        exact step

theorem work_mono {j k : ℕ} (le : j ≤ k) (inside : k < M.n) : M.work j ≤ M.work k := by
  rcases Nat.lt_or_ge j k with less | ge
  · exact Nat.le_of_lt (M.work_lt less inside)
  · rw [Nat.le_antisymm le ge]

/-- The work of a stage `j ≤ k` is not after the work of the stage `k`. -/
theorem stageIndex_mono (pub : Public) {j k : ℕ} (le : j ≤ k) (inside : k < M.n) :
    M.stageIndex pub j ≤ M.stageIndex pub k := by
  rw [M.stageIndex_lt pub inside, M.stageIndex_lt pub (Nat.lt_of_le_of_lt le inside)]
  exact M.work_mono le inside

/-- The work of a stage `j < k` is before the work of the stage `k`. -/
theorem stageIndex_succ_le (pub : Public) {j k : ℕ} (lt : j < k) (inside : k < M.n) :
    M.stageIndex pub j + 1 ≤ M.stageIndex pub k := by
  rw [M.stageIndex_lt pub inside, M.stageIndex_lt pub (Nat.lt_trans lt inside)]
  exact M.work_lt lt inside

variable {pub : Public}

/-- On a script of the schedule, the stage `n` is on the state before the last operation. -/
theorem stageIndex_last (erased : pub.ops.toList.map Op.erase = skeleton M.base) :
    M.stageIndex pub M.n = (skeleton M.base).length - 1 := by
  unfold Stages.stageIndex
  rw [ite_eq_right (Nat.lt_irrefl _), size_skeleton erased]

/-- The skeleton has an operation. -/
theorem exists_last : ∃ last, (skeleton M.base).length = last + 1 := by
  refine Nat.exists_eq_succ_of_ne_zero fun zero => ?_
  have empty : M.sk = [] := by
    show (skeleton M.base).zipIdx = []
    rw [List.eq_nil_of_length_eq_zero zero]
    rfl
  have count := M.askCount
  rw [empty] at count
  exact Nat.ne_of_gt M.positive (show 0 = M.n from count).symm

/-- On a script of the schedule, the squeeze of the work of each stage is before the terminal. -/
theorem stageIndex_succ_le_last (erased : pub.ops.toList.map Op.erase = skeleton M.base) {j : ℕ}
    (inside : j < M.n) : M.stageIndex pub j + 1 ≤ M.stageIndex pub M.n := by
  obtain ⟨last, size⟩ := M.exists_last
  have positive := M.positive
  have fit := (M.quietLast (k := M.n - 1) (by omega) size).1
  rw [M.stageIndex_last erased, M.stageIndex_lt pub inside, size]
  have le := M.work_mono (j := j) (k := M.n - 1) (by omega) (by omega)
  omega

/-- On a script of the schedule, the work of each stage is before the terminal. -/
theorem stageIndex_le_last (erased : pub.ops.toList.map Op.erase = skeleton M.base) (k : ℕ) :
    M.stageIndex pub k ≤ pub.ops.size - 1 := by
  by_cases inside : k < M.n
  · have step := M.stageIndex_succ_le_last erased inside
    rw [M.stageIndex_last erased, ← size_skeleton erased] at step
    omega
  · exact Nat.le_of_eq (ite_eq_right inside)

/-- On a script of the schedule, the `drawCount k` operations directly after the work of the
stage `k` are draws. -/
theorem draws_of (erased : pub.ops.toList.map Op.erase = skeleton M.base) {k : ℕ}
    (inside : k < M.n) {c : ℕ} (le : c ≤ M.stageIndex pub k + 1 + M.drawCount k) :
    ∀ x ∈ (pub.ops.zipIdx.toList.take c).drop (M.stageIndex pub k + 1), isDraw x.1 = true := by
  intro x member
  have wider := mem_slice _ le member
  have erasedMember : eraseAt x ∈
      (M.sk.take (M.work k + 1 + M.drawCount k)).drop (M.work k + 1) := by
    rw [← M.stageIndex_lt pub inside, ← take_erase erased, ← List.map_drop]
    exact List.mem_map_of_mem wider
  rw [List.drop_take, Nat.add_sub_cancel_left] at erasedMember
  rw [← isDraw_erase]
  exact mem_take_takeWhile (fun x : Op × ℕ => isDraw x.1) _ erasedMember

end Order

end Script

namespace Paged

variable (M : Paged)

section Address

/-- The key of the stage `k`: the pages `0, …, k`. -/
noncomputable def addressAt (pub : Public) (proof : ByteArray) (messages : Array Message)
    (tLast : ℕ → Rq Key20.terminal.innerDegree) (eLast : Rq Key20.terminal.innerDegree)
    (total k : ℕ) : Address M.Wire total :=
  wireAddress (M.page pub proof messages tLast eLast) total k

variable {pub : Public} {proof : ByteArray} {messages : Array Message}
  {tLast tLast' : ℕ → Rq Key20.terminal.innerDegree} {eLast eLast' : Rq Key20.terminal.innerDegree}

theorem length_addressAt {total k : ℕ} (le : k ≤ total) :
    (M.addressAt pub proof messages tLast eLast total k).rest.length = k := by
  show ((List.range (min k total)).map _).length = k
  rw [List.length_map, List.length_range, Nat.min_eq_left le]

/-- The key of a stage `j ≤ k` is the key of the stage `k` up to the page `j`. -/
theorem addressAt_take {k j : ℕ} (le : j ≤ k) (total : ℕ) :
    (M.addressAt pub proof messages tLast eLast total k).take j =
      M.addressAt pub proof messages tLast eLast total j := by
  refine Address.ext rfl ?_
  show ((List.range (min k total)).map _).take j = (List.range (min j total)).map _
  have less : min j (min k total) = min j total := by omega
  rw [← List.map_take, List.take_range, less]

/-- The key of the stage `k` reads the last block of `t` only for `tFirst ≤ k`, and the last
block of `e` only for `n - 1 ≤ k`. -/
theorem addressAt_congr {k : ℕ}
    (rows : M.tFirst ≤ k → rowsOf Key20.terminal tLast = rowsOf Key20.terminal tLast')
    (block : M.n - 1 ≤ k → eLast = eLast') (total : ℕ) :
    M.addressAt pub proof messages tLast eLast total k =
      M.addressAt pub proof messages tLast' eLast' total k :=
  Extract.wireAddress_congr (fun _ le => M.page_congr (fun late => rows (late.trans le))
    fun late => block (late.trans le)) total

end Address

end Paged

namespace Script

variable (M : Script)

section Queries

variable {L B C S D : ℕ}

/-- The verifier has at most `n` queries of the sponge and 2 queries of the digest oracle. -/
theorem verifierRun_bound (pub : Public) (proof : ByteArray) (layout : M.Fits pub.layout) :
    (verifierRun (L := L) (B := B) (C := C) (S := S) (D := D) pub proof).Bound M.n 2 := by
  refine Replay.verifierRun_bound pub proof fun ops scripted => ?_
  have erased := M.erased layout scripted
  refine ⟨M.work_bits layout scripted, ?_, ?_⟩
  · rw [← Verifier.askCount_erase, zipIdx_erase erased]
    exact Nat.le_of_eq M.askCount
  · rw [← Verifier.digestCount_erase, zipIdx_erase erased]
    exact Nat.le_of_eq M.digestCount

variable (pub : Public) (proof : ByteArray) (fs : Sponge.Base L B C → Sponge.Y S C)
  (hash : Sponge.Str D → Bytes 32) {messages : Array Message} {rest : ℕ}

/-- For an accepted proof, the events of the sponge before the squeeze of the work of each stage
`k < n` are the events of a base, and this base is a query of the verifier. -/
theorem verifierRun_asked (layout : M.Fits pub.layout)
    (accepted : verifyProof (pub.withOracles fs hash) proof = .verdict .accept)
    (decoded : decode (pub.withOracles fs hash).sealed.ops proof = .ok (messages, rest)) {k : ℕ}
    (inside : k < M.n) :
    ∃ base : Sponge.Base L B C,
      base.events = M.eventsAt (pub.withOracles fs hash).sealed proof messages k ∧
        Sum.inl base ∈ (verifierRun pub proof).trace fs hash := by
  obtain ⟨shaped, scripted, none_⟩ := replay_of_accepted pub proof fs hash accepted decoded
  have ran := (replay_none_iff _ _ _ _).mp none_
  have bits : M.Bits (pub.withOracles fs hash).sealed := M.bits_of_scripted layout scripted
  obtain ⟨site, level, at_⟩ := bits k inside
  have positive := M.bits_ne_zero inside
  have upto := runFrom_take_ok _ proof messages _
    (M.stageIndex (pub.withOracles fs hash).sealed k + 1) _ ran
  have ideal : (pub.withOracles fs hash).sealed.sponge.ideal = some (answerOf fs) := rfl
  obtain ⟨m, found, events, -, -⟩ := M.work_squeeze at_ positive upto ideal
  have passed := M.work_answer bits inside upto ideal
  obtain ⟨base, sub, split_⟩ :=
    Sponge.split_of_worked fs (Nat.one_le_iff_ne_zero.mpr positive) passed
  have before := runFrom_take_ok _ proof messages _
    (M.stageIndex (pub.withOracles fs hash).sealed k) _ upto
  rw [List.take_take, Nat.min_eq_left (Nat.le_succ _)] at before
  refine ⟨base, ?_,
    Replay.verifierRun_asked pub proof fs hash shaped scripted decoded at_ before ?_⟩
  · obtain ⟨parts, -⟩ := Sponge.split_eq_some.mp split_
    unfold Sponge.Sub.events at parts
    cases counts : sub.counts with
    | nil =>
        rw [counts] at parts
        exact parts.symm
    | cons c tail =>
        rw [counts, events, List.map_cons, List.cons_append] at parts
        exact absurd (List.cons.inj parts).1 (fun different => by cases different)
  · simp only [asks, positive, ↓reduceIte, found, Option.map_some]
    rw [← events]
    simp only [Verifier.baseOf, Option.bind_some, split_, Option.map_some]

end Queries

end Script

end NightstreamFPrime.Spec.Compression.Akita.Replay
