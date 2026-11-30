import NightstreamFPrime.Spec.Compression.Akita.Replay.SoundClosed
import NightstreamFPrime.Spec.Compression.Akita.Replay.SoundDigest

/-! The wire messages of the recording prover of a schedule and the transcript of a prover (Akita
revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Lemma 10.47, the paragraph "The
prover P", and Section 10.3; `docs/akita-work/w22/design.md`, section "The assembly";
`Replay/SoundModel.lean`, `Replay/SoundGame.lean`, `Replay/SoundFree.lean`).

- `OracleComp.map`, with `run_map` and `queries_map`.
  `Digest.Run.answered_of_trace`: each query to `H_FS` is an answered query.
- `Paged.final_reply`: the answer `k` of the transcript of a prover, whose proof has the pages
  as its messages, is the answer of the table at the key `addressAt … k`.
- `logTable`: the table of the answered queries of a run. `messagesOf`: the decoded messages.
  `Paged.wires`: the wire messages of an output of the recording prover. `Model.closedProver`:
  the recording prover on a closed run with these wire messages as its output. `Paged.wiresOf`
  and `Model.closedProverOf`: the same for an adversary that gives a statement and for the
  members `Paged.Members`.
- `Script.quietLast_of`, `Script.lastEvents`, `Script.squeeze_last`, `Script.agreeOn_last`: each
  squeeze before the terminal is a squeeze of a stage `j < n`. `Paged.stagePage_tables`: each
  page and the two digests are the same for two tables with the same answers at the base of each
  stage. `Paged.stagePage_found`: the pages with the blocks of a record are the pages with the
  last blocks of the code.
- `Paged.wires_eq`: for an accepted run, the wire messages `wires` are the pages of the run with
  the last blocks of the code. `Paged.wires_guard`: the hypotheses of `wires_eq` on the answered
  queries and on the two digest queries hold for the queries of the verifier. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.RandomOracle.OracleComp

variable {Point Answer Output Other : Type}

/-- The algorithm with the function `f` on its output. -/
def map (f : Output → Other) : OracleComp Point Answer Output → OracleComp Point Answer Other
  | .done output => .done (f output)
  | .query point next => .query point fun answer => map f (next answer)

theorem run_map (f : Output → Other) (oracle : Point → Answer)
    (computation : OracleComp Point Answer Output) :
    (computation.map f).run oracle = f (computation.run oracle) := by
  induction computation with
  | done output => rfl
  | query point next induction => exact induction (oracle point)

theorem queries_map (f : Output → Other) (oracle : Point → Answer)
    (computation : OracleComp Point Answer Output) :
    (computation.map f).queries oracle = computation.queries oracle := by
  induction computation with
  | done output => rfl
  | query point next induction => exact congrArg (point :: ·) (induction (oracle point))

end NightstreamFPrime.Spec.RandomOracle.OracleComp

namespace NightstreamFPrime.Spec.Compression.Akita.Digest.Run

variable {Fs Challenge Msg Digest Output : Type}

/-- Each query of a run to `H_FS` is in its answered queries with its answer. -/
theorem answered_of_trace {fs : Fs → Challenge} {hash : Msg → Digest}
    {run : Run Fs Challenge Msg Digest Output} {key : Fs}
    (queried : Sum.inl key ∈ run.trace fs hash) :
    ∃ value, Sum.inl (key, value) ∈ run.answered fs hash := by
  rw [← map_answered] at queried
  obtain ⟨entry, inside, mapped⟩ := List.mem_map.mp queried
  rcases entry with ⟨point, value⟩ | pair
  · obtain rfl : point = key := Sum.inl.inj mapped
    exact ⟨value, inside⟩
  · cases mapped

end NightstreamFPrime.Spec.Compression.Akita.Digest.Run

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Prefix Address wireAddress)
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Sponge (split answerOf spongeOf)
open Replayer

section Wires

variable {L B C S D : ℕ}

/-- The table of the answered queries of a run: the answer of the first query at a base, and the
strings of zeros for a base with no query. -/
def logTable : List ((Sponge.Base L B C × Sponge.Y S C) ⊕ (Sponge.Str D × Bytes 32)) →
    Sponge.Base L B C → Sponge.Y S C
  | [], _ => fun _ _ => 0
  | .inl (key, value) :: rest, base => if key = base then value else logTable rest base
  | .inr _ :: rest, base => logTable rest base

/-- The table of answered queries with the answers of `fs` has the answer of `fs` at each base
with a query. -/
theorem logTable_eq {fs : Sponge.Base L B C → Sponge.Y S C} {base : Sponge.Base L B C} :
    ∀ {answered : List ((Sponge.Base L B C × Sponge.Y S C) ⊕ (Sponge.Str D × Bytes 32))},
      (∀ key value, Sum.inl (key, value) ∈ answered → value = fs key) →
      (∃ value, Sum.inl (base, value) ∈ answered) → logTable answered base = fs base
  | [], _, ⟨_, member⟩ => absurd member List.not_mem_nil
  | .inl (key, value) :: rest, answers, ⟨found, member⟩ => by
      by_cases same : key = base
      · show (if key = base then value else logTable rest base) = fs base
        rw [ite_eq_left same, ← same]
        exact answers key value List.mem_cons_self
      · show (if key = base then value else logTable rest base) = fs base
        rw [ite_eq_right same]
        refine logTable_eq (fun k v inside => answers k v (List.mem_cons_of_mem _ inside))
          ⟨found, ?_⟩
        rcases List.mem_cons.mp member with head | tail
        · exact absurd (congrArg Prod.fst (Sum.inl.inj head)).symm same
        · exact tail
  | .inr _ :: rest, answers, ⟨found, member⟩ => by
      show logTable rest base = fs base
      refine logTable_eq (fun k v inside => answers k v (List.mem_cons_of_mem _ inside))
        ⟨found, ?_⟩
      rcases List.mem_cons.mp member with head | tail
      · cases head
      · exact tail

/-- The decoded messages of the bytes of a proof, and no message when the decoding fails. -/
def messagesOf (ops : Array Op) (proof : ByteArray) : Array Message :=
  match decode ops proof with
  | .ok (messages, _) => messages
  | .error _ => #[]

theorem messagesOf_decoded {ops : Array Op} {proof : ByteArray} {messages : Array Message}
    {rest : ℕ} (decoded : decode ops proof = .ok (messages, rest)) :
    messagesOf ops proof = messages := by
  unfold messagesOf
  rw [decoded]

/-- One digest query of a record with one input for each digest: the record as byte arrays has
the bytes with this digest, and no other bytes with it. -/
theorem recordOf_listed {record : List (Sponge.Str D × Bytes 32)} {bytes : ByteArray}
    (short : bytes.size ≤ D) {digest : Bytes 32} (listed : (strOf bytes short, digest) ∈ record)
    (single : ∀ a b d, (a, d) ∈ record → (b, d) ∈ record → a = b) :
    (bytes, Bytes.array digest) ∈ recordOf record ∧
      ∀ input, (input, Bytes.array digest) ∈ recordOf record → input = bytes := by
  refine ⟨List.mem_map.mpr ⟨_, listed, Prod.ext (array_strOf bytes short) rfl⟩, ?_⟩
  intro input found
  obtain ⟨⟨message, value⟩, inside, same⟩ := List.mem_map.mp found
  obtain ⟨first, second⟩ := Prod.mk.inj same
  obtain rfl : value = digest := Bytes.array_injective second
  rw [← first, single message _ value inside listed]
  exact array_strOf bytes short

end Wires

section Equal

variable {L B C S D : ℕ}

/-- The public input of the verifier of the experiment: the public input of `resolveAt` with the answers of the table and the digest of `hash`. -/
theorem withOracles_reideal (pub : Public) (fs : Sponge.Base L B C → Sponge.Y S C)
    (hash : Sponge.Str D → Bytes 32) :
    (pub.withOracles fs hash) =
      ((pub.withSponge Duplex.empty).reideal (some (answerOf fs))).withDigest
        (digestOf hash) :=
  rfl

theorem Public.reideal_reideal (pub : Public)
    (first second : Option (List Duplex.Event → ℕ → ByteArray)) :
    (pub.reideal first).reideal second = pub.reideal second :=
  rfl

end Equal

namespace Script

variable (M : Script)

section Last

variable {pub : Public} {proof : ByteArray} {messages : Array Message}
  {a : List Duplex.Event → ℕ → ByteArray}

/-- On a script of the schedule, the draws of the last stage end before the terminal, and no
operation after them and before the terminal is a work or a draw. -/
theorem quietLast_of (erased : pub.ops.toList.map Op.erase = skeleton M.base) {k : ℕ}
    (top : k + 1 = M.n) :
    M.stageIndex pub k + 1 + M.drawCount k ≤ M.stageIndex pub M.n ∧
      ∀ x ∈ (pub.ops.zipIdx.toList.take (M.stageIndex pub M.n)).drop
        (M.stageIndex pub k + 1 + M.drawCount k), isWork x.1 = false ∧ isDraw x.1 = false := by
  obtain ⟨last, size⟩ := M.exists_last
  obtain ⟨fit, quiet⟩ := M.quietLast top size
  rw [M.stageIndex_lt pub (Nat.lt_of_succ_le (Nat.le_of_eq top)), M.stageIndex_last erased, size,
    Nat.add_sub_cancel]
  refine ⟨fit, fun x member => ?_⟩
  have erasedMember : eraseAt x ∈ (M.sk.take last).drop (M.work k + 1 + M.drawCount k) := by
    rw [← take_erase erased, ← List.map_drop]
    exact List.mem_map_of_mem member
  have both := quiet _ erasedMember
  exact ⟨(isWork_erase x.1).symm.trans both.1, (isDraw_erase x.1).symm.trans both.2⟩

/-- On a script of the schedule, the events of the state before the work of each stage, and before
the terminal for `n ≤ k`, are a suffix of the events before the terminal. -/
theorem stateBefore_suffixLast (erased : pub.ops.toList.map Op.erase = skeleton M.base)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (M.stageIndex pub M.n))
      (channelStart pub)).1 = .ok ()) (k : ℕ) :
    (stateBefore pub proof messages pub.ops (M.stageIndex pub k)).sponge.events <:+
      (stateBefore pub proof messages pub.ops (M.stageIndex pub M.n)).sponge.events := by
  have le : M.stageIndex pub k ≤ M.stageIndex pub M.n :=
    Nat.le_trans (M.stageIndex_le_last erased k)
      (Nat.le_of_eq (ite_eq_right (Nat.lt_irrefl _)).symm)
  obtain ⟨-, -, cut⟩ := stateBefore_le pub proof messages pub.ops le ran
  obtain ⟨grown, later⟩ := runFrom_suffix pub proof messages
    ((pub.ops.zipIdx.toList.take (M.stageIndex pub M.n)).drop (M.stageIndex pub k))
    (stateBefore pub proof messages pub.ops (M.stageIndex pub k))
  rw [← cut] at later
  exact ⟨grown, later.symm⟩

/-- On a script of the schedule with the work bits of the model and an ideal sponge, the events
before the terminal of a run with no stop before the terminal are absorbs, the squeezes of the
draws and of the work of the stage (n - 1), and the events before the squeeze of this work. -/
theorem lastEvents (erased : pub.ops.toList.map Op.erase = skeleton M.base)
    (bits : M.Bits pub) (ideal : pub.sponge.ideal = some a)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (M.stageIndex pub M.n))
      (channelStart pub)).1 = .ok ()) {k : ℕ} (top : k + 1 = M.n) :
    ∃ (new : List ByteArray) (counts : List ℕ),
      (stateBefore pub proof messages pub.ops (M.stageIndex pub M.n)).sponge.events =
        new.map Duplex.Event.absorb ++
          (counts.map Duplex.Event.squeeze ++ M.eventsAt pub proof messages k) := by
  have inside : k < M.n := Nat.lt_of_succ_le (Nat.le_of_eq top)
  obtain ⟨le, quiet⟩ := M.quietLast_of erased top
  obtain ⟨site, level, at_⟩ := bits k inside
  obtain ⟨first, -, cut⟩ := stateBefore_le pub proof messages pub.ops le ran
  have drawn := (M.draw_squeeze at_ (M.bits_ne_zero inside) (Nat.le_add_right _ _)
    (M.draws_of erased inside (Nat.le_refl _)) first ideal).1
  obtain ⟨counts, shape⟩ : ∃ counts : List ℕ,
      (stateBefore pub proof messages pub.ops
        (M.stageIndex pub k + 1 + M.drawCount k)).sponge.events =
        counts.map Duplex.Event.squeeze ++ M.eventsAt pub proof messages k :=
    ⟨(((pub.ops.zipIdx.toList.take (M.stageIndex pub k + 1 + M.drawCount k)).drop
        (M.stageIndex pub k + 1)).reverse.map fun x => x.1.drawBytes) ++ [8], by
      rw [drawn, List.map_append, List.map_map, List.append_assoc]
      rfl⟩
  obtain ⟨new, events⟩ := runFrom_absorbs pub proof messages
    ((pub.ops.zipIdx.toList.take (M.stageIndex pub M.n)).drop
      (M.stageIndex pub k + 1 + M.drawCount k))
    (stateBefore pub proof messages pub.ops (M.stageIndex pub k + 1 + M.drawCount k)) quiet
  rw [← cut, shape] at events
  exact ⟨new, counts, events⟩

/-- On a script of the schedule with the work bits of the model and an ideal sponge with no event
before the channel: the events before a squeeze inside the events before the terminal are
squeezes and the events before the squeeze of the work of a stage `j < n`. -/
theorem squeeze_last (erased : pub.ops.toList.map Op.erase = skeleton M.base)
    (bits : M.Bits pub) (ideal : pub.sponge.ideal = some a) (fresh : pub.sponge.events = [])
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (M.stageIndex pub M.n))
      (channelStart pub)).1 = .ok ())
    {before : List Duplex.Event} {count : ℕ}
    (inner : (Duplex.Event.squeeze count :: before) <:+
      (stateBefore pub proof messages pub.ops (M.stageIndex pub M.n)).sponge.events) :
    ∃ j, j < M.n ∧ ∃ counts : List ℕ,
      before = counts.map Duplex.Event.squeeze ++ M.eventsAt pub proof messages j := by
  obtain ⟨new, counts, events⟩ := M.lastEvents erased bits ideal ran
    (Nat.sub_add_cancel M.positive)
  rw [events] at inner
  have below : M.n - 1 < M.n := Nat.sub_lt M.positive Nat.one_pos
  have early : M.stageIndex pub (M.n - 1) ≤ M.stageIndex pub M.n :=
    Nat.le_trans (Nat.le_succ _) (M.stageIndex_succ_le_last erased below)
  rcases squeeze_squeezes counts (squeeze_absorbs new inner) with ⟨later, same⟩ | deeper
  · exact ⟨M.n - 1, below, later, same⟩
  · obtain ⟨j, lt, found⟩ := M.squeeze_stage erased bits ideal fresh (M.n - 1) below
      (stateBefore_le pub proof messages pub.ops early ran).1 deeper
    exact ⟨j, Nat.lt_trans lt below, found⟩

/-- Two tables of the sponge with the same answers at the base of each stage `j < n` give
answer functions that agree on the events before the terminal. -/
theorem agreeOn_last {L B C S : ℕ} {fs other : Sponge.Base L B C → Sponge.Y S C}
    (erased : pub.ops.toList.map Op.erase = skeleton M.base) (bits : M.Bits pub)
    (ideal : pub.sponge.ideal = some (answerOf fs)) (fresh : pub.sponge.events = [])
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (M.stageIndex pub M.n))
      (channelStart pub)).1 = .ok ())
    (same : ∀ j, j < M.n → ∀ base : Sponge.Base L B C,
      base.events = M.eventsAt pub proof messages j → fs base = other base) :
    AgreeOn (stateBefore pub proof messages pub.ops (M.stageIndex pub M.n)).sponge.events
      (answerOf fs) (answerOf other) := by
  refine agreeOn_answerOf fun before count base sub inner found => ?_
  obtain ⟨j, lt, counts, shape⟩ := M.squeeze_last erased bits ideal fresh ran inner
  obtain ⟨parts, -⟩ := Sponge.split_eq_some.mp found
  obtain ⟨site, level, at_⟩ := bits j lt
  obtain ⟨m, -, events, -, -⟩ := M.work_squeeze at_ (M.bits_ne_zero lt)
    (stateBefore_le pub proof messages pub.ops (M.stageIndex_succ_le_last erased lt) ran).1 ideal
  have head : ∀ c rest, M.eventsAt pub proof messages j ≠ Duplex.Event.squeeze c :: rest := by
    intro c rest equal
    rw [events] at equal
    exact Duplex.Event.noConfusion (List.cons.inj equal).1
  exact same j lt base (Sponge.squeezes_append_inj base.events_ne head
    (show sub.counts.map Duplex.Event.squeeze ++ base.events =
      counts.map Duplex.Event.squeeze ++ M.eventsAt pub proof messages j from
      parts.symm.trans shape)).2

end Last

end Script

namespace Paged

variable (M : Paged)

section Transcript

variable {Reply : Type} [Nonempty Reply] {total : ℕ}
  {accept : Prefix M.Wire Reply total → Prop}
  (prover : OracleComp (Address M.Wire total) Reply (ℕ → M.Wire))
  (table : Address M.Wire total → Reply)

/-- The answer `k` of the transcript of a prover, whose proof has the pages `page … j` as its
messages `j ≤ k`, is the answer of the table at the key `addressAt … k`. -/
theorem final_reply {pages : Public} {proof : ByteArray} {messages : Array Message}
    {tLast : ℕ → Rq Common.terminal.innerDegree} {eLast : Rq Common.terminal.innerDegree} {k : ℕ}
    (below : k < total)
    (wires : ∀ j ≤ k, prover.run table j = M.page pages proof messages tLast eLast j) :
    ((Extract.transcript total accept).final prover table).reply k =
      some (table (M.addressAt pages proof messages tLast eLast total k)) :=
  (Extract.final_reply (accept := accept) prover table below).trans
    (congrArg (fun key => some (table key))
      (Extract.wireAddress_congr (other := M.page pages proof messages tLast eLast) wires total))

end Transcript

section Wires

variable {L B C S D : ℕ} {Result Store : Type}

/-- The wire messages of an output of the recording prover (the bytes of a proof with a result, the
answered queries, a cache and the record of the digest queries): the pages `page` of the
bytes and their decoded messages, with the answers of the answered queries in the sponge of
`pub0`, and with the last blocks of the record at the two digests of the stage (n - 1). -/
noncomputable def wires (pub0 : Public)
    (out : ((ByteArray × Result) ×
      List ((Sponge.Base L B C × Sponge.Y S C) ⊕ (Sponge.Str D × Bytes 32))) ×
        Store × List (Sponge.Str D × Bytes 32)) (k : ℕ) : M.Wire :=
  M.page (pub0.reideal (some (answerOf (logTable out.1.2)))) out.1.1.1
    (messagesOf pub0.ops out.1.1.1)
    (tFound (recordOf out.2.2) (M.tDigestAt (pub0.reideal (some (answerOf (logTable out.1.2))))
      out.1.1.1 (messagesOf pub0.ops out.1.1.1) (M.n - 1)))
    (eFound (recordOf out.2.2) (M.eDigestAt (pub0.reideal (some (answerOf (logTable out.1.2))))
      out.1.1.1 (messagesOf pub0.ops out.1.1.1) (M.n - 1))) k

/-- `wires` for an output `out` of an adversary that gives a statement: the wire messages of the
bytes `proofOf out` for the public input `pubOf out`. -/
noncomputable def wiresOf {Out : Type} (pubOf : Out → Public) (proofOf : Out → ByteArray)
    (out : ((Out × Result) ×
      List ((Sponge.Base L B C × Sponge.Y S C) ⊕ (Sponge.Str D × Bytes 32))) ×
        Store × List (Sponge.Str D × Bytes 32)) (k : ℕ) : M.Wire :=
  M.wires (pubOf out.1.1.1) (((proofOf out.1.1.1, out.1.1.2), out.1.2), out.2) k

theorem wires_eq_wiresOf (pub0 : Public) :
    M.wires (L := L) (B := B) (C := C) (S := S) (D := D) (Result := Result) (Store := Store)
      pub0 = M.wiresOf (fun _ => pub0) id :=
  rfl

end Wires

section Last

variable {pub : Public} {proof : ByteArray} {messages : Array Message}

/-- For two tables of the sponge with the same answers at the base of each stage `j < n` of a
run with no stop before the terminal: each page `k`, also the page n, and the two digests in
the state of the page `k` are the same for the two tables. -/
theorem stagePage_tables {L B C S : ℕ} {fs other : Sponge.Base L B C → Sponge.Y S C}
    (erased : pub.ops.toList.map Op.erase = skeleton M.base) (bits : M.Bits pub)
    (ideal : pub.sponge.ideal = some (answerOf fs)) (fresh : pub.sponge.events = [])
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (M.stageIndex pub M.n))
      (channelStart pub)).1 = .ok ())
    (same : ∀ j, j < M.n → ∀ base : Sponge.Base L B C,
      base.events = M.eventsAt pub proof messages j → fs base = other base)
    (tLast : ℕ → Rq Common.terminal.innerDegree) (eLast : Rq Common.terminal.innerDegree) (k : ℕ) :
    M.page (pub.reideal (some (answerOf other))) proof messages tLast eLast k =
        M.page pub proof messages tLast eLast k ∧
      M.tDigestAt (pub.reideal (some (answerOf other))) proof messages k =
        M.tDigestAt pub proof messages k ∧
      M.eDigestAt (pub.reideal (some (answerOf other))) proof messages k =
        M.eDigestAt pub proof messages k := by
  have le : M.stageIndex pub k ≤ M.stageIndex pub M.n :=
    Nat.le_trans (M.stageIndex_le_last erased k)
      (Nat.le_of_eq (ite_eq_right (Nat.lt_irrefl _)).symm)
  have before := (stateBefore_le pub proof messages pub.ops le ran).1
  have agree := (M.agreeOn_last erased bits ideal fresh ran same).suffix
    (M.stateBefore_suffixLast erased ran k)
  exact ⟨M.page_reideal tLast eLast (stateBefore_reideal proof messages ideal _ before agree).2,
    M.digestAt_reideal ideal before agree⟩

end Last

section Equal

variable {L B C S D : ℕ} {Result Store : Type}

/-- The pages with the answers of a second table and with the last blocks of a record are the
pages of an accepted run. For a public input of the schedule with the answers of the table `fs`
and a hash `digest`, an accepted proof with last blocks `Last`, a table `other` with the
answers of `fs` at the base of each stage, and a record with the digest input of each last
block at its digest and no other input at this digest: each page `page … k` with the
answers of `other` and the blocks of the record at the two digests of the stage (n - 1) is the page
of the run with the last blocks. -/
theorem stagePage_found {pub : Public}
    (layout : M.Fits pub.layout) (digest : ByteArray → ByteArray)
    {proof : ByteArray} {messages : Array Message}
    (accepted : runProof (pub.withDigest digest) proof = .verdict .accept)
    (whole : (runFrom (pub.withDigest digest) proof messages
      (pub.withDigest digest).ops.zipIdx.toList (channelStart (pub.withDigest digest))).1 =
        .ok ())
    {fs other : Sponge.Base L B C → Sponge.Y S C}
    (ideal : pub.sponge.ideal = some (answerOf fs)) (fresh : pub.sponge.events = [])
    {tLast : ℕ → Rq Common.terminal.innerDegree} {eLast : Rq Common.terminal.innerDegree}
    (last : M.Last (pub.withDigest digest) proof messages tLast eLast)
    (same : ∀ j, j < M.n → ∀ base : Sponge.Base L B C,
      base.events = M.eventsAt (pub.withDigest digest) proof messages j → fs base = other base)
    {record : List (ByteArray × ByteArray)}
    (tIn : (tInput Common.terminal tLast, digest (tInput Common.terminal tLast)) ∈ record)
    (tOne : ∀ input, (input, digest (tInput Common.terminal tLast)) ∈ record →
      input = tInput Common.terminal tLast)
    (eIn : (eInput eLast, digest (eInput eLast)) ∈ record)
    (eOne : ∀ input, (input, digest (eInput eLast)) ∈ record → input = eInput eLast) (k : ℕ) :
    M.page (pub.reideal (some (answerOf other))) proof messages
        (tFound record (M.tDigestAt (pub.reideal (some (answerOf other))) proof messages (M.n - 1)))
        (eFound record (M.eDigestAt (pub.reideal (some (answerOf other))) proof messages (M.n - 1))) k =
      M.page (pub.withDigest digest) proof messages tLast eLast k := by
  have scriptedD := verifyProof_scripted accepted
  have scripted : script pub.layout pub.plan = .ok pub.ops := scriptedD
  have erased : pub.ops.toList.map Op.erase = skeleton M.base := M.erased layout scripted
  have bits : M.Bits pub := M.bits_of_scripted layout scripted
  have ran := (M.ran_withDigest pub digest proof messages layout M.n).mp
    (runFrom_take_ok (pub.withDigest digest) proof messages _ _ _ whole)
  have same' : ∀ j, j < M.n → ∀ base : Sponge.Base L B C,
      base.events = M.eventsAt pub proof messages j → fs base = other base :=
    fun j lt base events => same j lt base
      (events.trans (M.eventsAt_withDigest pub digest proof messages layout j).symm)
  obtain ⟨tHash, eHash⟩ := M.digest_of_last (pub := pub.withDigest digest) layout accepted last
  obtain ⟨-, tMoved, eMoved⟩ :=
    M.stagePage_tables erased bits ideal fresh ran same' tLast eLast (M.n - 1)
  have tDigest : M.tDigestAt (pub.reideal (some (answerOf other))) proof messages (M.n - 1) =
      digest (tInput Common.terminal tLast) :=
    tMoved.trans ((M.tDigestAt_withDigest pub digest proof messages layout (M.n - 1)).symm.trans
      (tHash (M.n - 1) (Nat.le_sub_one_of_lt M.late)).symm)
  have eDigest : M.eDigestAt (pub.reideal (some (answerOf other))) proof messages (M.n - 1) =
      digest (eInput eLast) :=
    eMoved.trans ((M.eDigestAt_withDigest pub digest proof messages layout (M.n - 1)).symm.trans
      (eHash (M.n - 1) (Nat.le_refl _)).symm)
  rw [tDigest, eDigest, eFound_eq eIn eOne]
  have rows : rowsOf Common.terminal (tFound record (digest (tInput Common.terminal tLast))) =
      rowsOf Common.terminal tLast :=
    (congrArg (rowsOf Common.terminal) (tFound_eq tIn tOne)).trans
      (rowsOf_rowsOf Common.terminal tLast)
  have blocks : M.page pub proof messages
      (tFound record (digest (tInput Common.terminal tLast))) eLast k =
      M.page pub proof messages tLast eLast k :=
    M.page_congr (fun _ => rows) fun _ => rfl
  exact ((M.stagePage_tables erased bits ideal fresh ran same' _ eLast k).1.trans
    blocks).trans
    (M.stagePage_withDigest pub digest proof messages tLast eLast layout k).symm

/-- The wire messages of the recording prover are the pages of the accepted run. For an accepted
proof of the schedule with the tables `fs` and `hash`, its decoded messages and last blocks
`Last`; answered queries with the answers of `fs` and one query or more at the base of each
stage; a record of digest queries with the query of the digest input of each last block, and
one input for each digest: each wire message `wires … k` is the page `page … k` of the
run with the last blocks. -/
theorem wires_eq {pubV : Public} (layout : M.Fits pubV.layout)
    {fs : Sponge.Base L B C → Sponge.Y S C} {hash : Sponge.Str D → Bytes 32} {proof : ByteArray}
    (accepted : verifyOpen (pubV.withOracles fs hash) proof = .verdict .accept)
    {messages : Array Message} {rest : ℕ}
    (decoded : decode (pubV.withOracles fs hash).ops proof = .ok (messages, rest))
    (fits : 4128 ≤ D) {tLast : ℕ → Rq Common.terminal.innerDegree}
    {eLast : Rq Common.terminal.innerDegree}
    (last : M.Last (pubV.withOracles fs hash) proof messages tLast eLast)
    {answered : List ((Sponge.Base L B C × Sponge.Y S C) ⊕ (Sponge.Str D × Bytes 32))}
    (answers : ∀ base value, Sum.inl (base, value) ∈ answered → value = fs base)
    (asked : ∀ j, j < M.n → ∀ base : Sponge.Base L B C,
      base.events = M.eventsAt (pubV.withOracles fs hash) proof messages j →
        ∃ value, Sum.inl (base, value) ∈ answered)
    {record : List (Sponge.Str D × Bytes 32)}
    (tListed : (strOf (tInput Common.terminal tLast) ((size_tInput_terminal tLast).trans_le fits),
      hash (strOf (tInput Common.terminal tLast) ((size_tInput_terminal tLast).trans_le fits))) ∈ record)
    (eListed : (strOf (eInput eLast)
        ((size_eInput_terminal eLast).trans_le (Nat.le_trans (by decide) fits)),
      hash (strOf (eInput eLast)
        ((size_eInput_terminal eLast).trans_le (Nat.le_trans (by decide) fits)))) ∈ record)
    (single : ∀ a b d, (a, d) ∈ record → (b, d) ∈ record → a = b)
    (result : Result) (cache : Store) (k : ℕ) :
    M.wires (pubV.withSponge Duplex.empty)
        (((proof, result), answered), cache, record) k =
      M.page (pubV.withOracles fs hash) proof messages tLast eLast k := by
  obtain ⟨-, -, none_⟩ := replay_of_accepted pubV proof fs hash accepted decoded
  have whole := (replay_none_iff _ _ _ _).mp none_
  have ranV := ((verifyOpen_accept_iff _ _).mp accepted).2
  have same : ∀ j, j < M.n → ∀ base : Sponge.Base L B C,
      base.events = M.eventsAt (pubV.withOracles fs hash) proof messages j →
        fs base = logTable answered base :=
    fun j lt base events => (logTable_eq answers (asked j lt base events)).symm
  have tPair := recordOf_listed _ tListed single
  have ePair := recordOf_listed _ eListed single
  rw [← digestOf_short hash ((size_tInput_terminal tLast).trans_le fits)] at tPair
  rw [← digestOf_short hash ((size_eInput_terminal eLast).trans_le (Nat.le_trans (by decide) fits))]
    at ePair
  have names : messagesOf (pubV.withSponge Duplex.empty).ops proof = messages :=
    messagesOf_decoded decoded
  rw [withOracles_reideal] at whole ranV same last ⊢
  have core := M.stagePage_found (pub := (pubV.withSponge Duplex.empty).reideal
    (some (answerOf fs))) layout (digestOf hash) ranV whole rfl rfl last same tPair.1 tPair.2
    ePair.1 ePair.2 k
  rw [Public.reideal_reideal] at core
  show M.page ((pubV.withSponge Duplex.empty).reideal
      (some (answerOf (logTable answered)))) proof
      (messagesOf (pubV.withSponge Duplex.empty).ops proof)
      (tFound (recordOf record) (M.tDigestAt ((pubV.withSponge Duplex.empty).reideal
        (some (answerOf (logTable answered)))) proof
        (messagesOf (pubV.withSponge Duplex.empty).ops proof) (M.n - 1)))
      (eFound (recordOf record) (M.eDigestAt ((pubV.withSponge Duplex.empty).reideal
        (some (answerOf (logTable answered)))) proof
        (messagesOf (pubV.withSponge Duplex.empty).ops proof) (M.n - 1))) k = _
  rw [names]
  exact core

/-- The hypotheses of `wires_eq` on the answered queries and on the digest queries hold for
the queries of the verifier: for an accepted proof of the schedule with last blocks `Last`, the
base of each stage is a query of the verifier, and the digest inputs of the two last blocks are
queries of the verifier. -/
theorem wires_guard {pubV : Public} (layout : M.Fits pubV.layout)
    {fs : Sponge.Base L B C → Sponge.Y S C} {hash : Sponge.Str D → Bytes 32} {proof : ByteArray}
    (accepted : verifyOpen (pubV.withOracles fs hash) proof = .verdict .accept)
    {messages : Array Message} {rest : ℕ}
    (decoded : decode (pubV.withOracles fs hash).ops proof = .ok (messages, rest))
    (fits : 4128 ≤ D) {tLast : ℕ → Rq Common.terminal.innerDegree}
    {eLast : Rq Common.terminal.innerDegree}
    (last : M.Last (pubV.withOracles fs hash) proof messages tLast eLast) :
    (∀ j, j < M.n → ∀ base : Sponge.Base L B C,
      base.events = M.eventsAt (pubV.withOracles fs hash) proof messages j →
        Sum.inl base ∈ (verifierRun pubV proof).trace fs hash) ∧
      Sum.inr (strOf (tInput Common.terminal tLast) ((size_tInput_terminal tLast).trans_le fits)) ∈
        (verifierRun pubV proof).trace fs hash ∧
      Sum.inr (strOf (eInput eLast)
        ((size_eInput_terminal eLast).trans_le (Nat.le_trans (by decide) fits))) ∈
        (verifierRun pubV proof).trace fs hash := by
  obtain ⟨eAsked, tAsked⟩ := M.digests_asked pubV proof fs hash layout accepted decoded fits
    last
  refine ⟨fun j lt base events => ?_, tAsked, eAsked⟩
  obtain ⟨found, same, queried⟩ := M.verifierRun_asked pubV proof fs hash layout accepted decoded lt
  rwa [Sponge.Base.events_injective (events.trans same.symm)]

end Equal

end Paged

namespace Model

variable {E : Type} [Fintype E] [Nonempty E] {Coord : Type} [Fintype Coord] [DecidableEq Coord]
  (M : Model E Coord) {L B C S D total : ℕ} (blocks : M.Blocks) {base : Public}
  (fam : M.Members base) {Out : Type} (pubOf : Out → Public) (proofOf : Out → ByteArray)
  {Result : Type} (aux : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address M.Wire total

/-- The recording prover of the members `fam` with no named key on the closed run of `run`, with
the wire messages `wiresOf` of the output of the adversary as the output. -/
noncomputable def closedProverOf
    (run : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32)
      (Out × Result)) : OracleComp Addr Reply (ℕ → M.Wire) :=
  (Simulate.compDeps (M.resolveOf fam total) (fun _ => [])
    (M.phiAt blocks) aux hash
    (run.closed (deps S)).logged (fun _ => none) [] aux).map (M.wiresOf pubOf proofOf)

/-- The proof of `closedProverOf` with the oracle `table` has the wire messages `wiresOf` of the
simulation, with the named keys `deps`, of the closed run with its answered queries. -/
theorem closedProverOf_run
    (run : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32)
      (Out × Result)) (table : Addr → Reply) :
    (M.closedProverOf (total := total) blocks fam pubOf proofOf aux hash run).run table =
      M.wiresOf pubOf proofOf (Simulate.simulateDeps (M.resolveOf fam total) (deps S)
        (M.phiAt blocks) table aux hash
        (run.closed (deps S)).logged (fun _ => none) []) :=
  (OracleComp.run_map _ table _).trans
    (congrArg (M.wiresOf pubOf proofOf)
      (Simulate.compDeps_closed_run_empty (M.resolveOf fam total) (deps S)
        (M.phiAt blocks) (deps_closed S) table aux hash
        run))

end Model

namespace Model

variable {E : Type} [Fintype E] [Nonempty E] {Coord : Type} [Fintype Coord] [DecidableEq Coord]
  (M : Model E Coord) {L B C S D total : ℕ} (blocks : M.Blocks) (pub0 : Public) {Result : Type}
  (aux : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address M.Wire total

/-- The recording prover of the schedule with no named key on the closed run of `run`, with its
wire messages `wires` as the output. -/
noncomputable def closedProver
    (run : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32)
      (ByteArray × Result)) : OracleComp Addr Reply (ℕ → M.Wire) :=
  (Simulate.compDeps (M.resolveAt total pub0) (fun _ => [])
    (M.phiAt blocks) aux hash
    (run.closed (deps S)).logged (fun _ => none) [] aux).map (M.wires pub0)

theorem closedProver_eq
    (run : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32)
      (ByteArray × Result)) :
    M.closedProver (total := total) blocks pub0 aux hash run =
      M.closedProverOf blocks (Paged.Members.const M.toPaged pub0) (fun _ => pub0) id aux hash
        run :=
  rfl

/-- The proof of `closedProver` with the oracle `table` has the wire messages `wires` of the
simulation, with the named keys `deps`, of the closed run with its answered queries. -/
theorem closedProver_run
    (run : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32)
      (ByteArray × Result)) (table : Addr → Reply) :
    (M.closedProver (total := total) blocks pub0 aux hash
      run).run table =
      M.wires pub0 (Simulate.simulateDeps (M.resolveAt total pub0) (deps S)
        (M.phiAt blocks) table aux hash
        (run.closed (deps S)).logged (fun _ => none) []) :=
  M.closedProverOf_run blocks (Paged.Members.const M.toPaged pub0) (fun _ => pub0) id aux hash
    run table

end Model

end NightstreamFPrime.Spec.Compression.Akita.Replay
