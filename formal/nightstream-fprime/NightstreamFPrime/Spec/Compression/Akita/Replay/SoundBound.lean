import NightstreamFPrime.Spec.Compression.Akita.Replay.SoundReads

/-! The soundness bound of the byte verifier `verifyOpen` for a schedule, under the ideal sponge
and the ideal digest only (Akita revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23,
Theorem 10.17, Lemma 10.47 with (213), and Section 10.3; `docs/akita-work/w22/design.md`;
`SECURITY_MODEL.md`, `[KECCAK]`; `Replay/SoundModel.lean`, `Replay/SoundReads.lean`,
`Replay/SoundGame.lean`, `Replay/SoundPositions.lean`, `Replay/SoundCount.lean`,
`Replay/SoundChain.lean`).

- `Model.BoundFor pub allowed`: the bound `Model.bound` for a verifier whose public input is a
  function of the table with the property `allowed`, with the hypotheses, the verifier of the
  tower and the extractor of `pub`. `Model.boundFor_const`: the field `Model.bound` gives it for
  the property `(· = pub)`.
- The forms for an adversary that gives a statement with the bytes, for the members `fam` of
  `Replay/SoundDeps.lean` (`Paged.Members`): `Model.bad_closed_leOf`,
  `Model.closedProverOf_spread`, `Model.guardedOf`, `Model.soundOf`, `Model.sound_realOf`. The
  public input of each output of the adversary, with a sponge with no event, is a member; the
  bound has no term for the statement.
- `Script.assembly`, `Model.bad_closed_le`: a bad event of the experiment has probability at most
  `(C(Q_dig + 2, 2) + 2·(Q + n)·(Q_dig + 2))/|Bytes 32|`.
- `Model.closedProver_spread`: the recording prover on a closed run has at most `Q` different
  keys of each stage, `Q` the count of the run before `closed`.
- `Model.guarded`: the bound `Model.bound` for the recording prover on the experiment.
- `Model.sound`: for each adversary with at most `Q` sponge queries and `Q_dig` digest queries,
  the probability that the verifier accepts and the extractor returns no output is at most
  `(Q + n + 1)·eps + (Q + n + 1)·loss/budget + (C(Q_dig + 2, 2) + 2·(Q + n)·(Q_dig + 2))/|Bytes 32|`.
- `Model.sound_real`: the same for the experiment with a uniform sponge. Each fixed form is the
  form of the members `Paged.Members.const`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Prefix Address)
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Sponge (split answerOf spongeOf)
open Replayer

attribute [local instance low] Classical.propDecidable

/-- For a public input whose layout takes its plan, the public input of `resolveAt` in the
assembly has the script of the schedule and the work bits of the stage table. -/
theorem Script.assembly (M : Script) {pubV : Public} (layout : M.Fits pubV.layout)
    (scripted : script pubV.layout pubV.plan = .ok pubV.ops) :
    (pubV.withSponge Duplex.empty).ops.toList.map Op.erase = skeleton M.base ∧
      M.Bits (pubV.withSponge Duplex.empty) :=
  ⟨M.erased layout scripted,
    M.bits_of_scripted (pub := (pubV.withSponge Duplex.empty)) layout scripted⟩

namespace Model

section For

variable {E : Type} [Fintype E] [Nonempty E] {Coord : Type} [Fintype Coord] [DecidableEq Coord]
  (M : Model E Coord)

/-- The bound `Model.bound` for a verifier whose public input `pubs table` is a function of the
table, each with the property `allowed`, with the hypotheses, the verifier of the tower and the
extractor of `pub`. -/
structure BoundFor (pub : Public) (allowed : Public → Prop) : Prop where
  bound : ∀ [DecidableEq E] [Nonempty Coord] {blocks : M.Blocks} {total : ℕ},
    M.Hyp pub blocks total → M.Fits pub.layout →
    ∀ (pubs : (Address M.Wire total → Option Coord → CodeSlot E) → Public),
    (∀ table, allowed (pubs table)) →
    ∀ (sponge : (Address M.Wire total → Option Coord → CodeSlot E) → Duplex)
      (digest : (Address M.Wire total → Option Coord → CodeSlot E) → ByteArray → ByteArray)
      (bytes : (Address M.Wire total → Option Coord → CodeSlot E) → ByteArray)
      (prover : OracleComp (Address M.Wire total) (Option Coord → CodeSlot E) (ℕ → M.Wire))
      {queries : ℕ},
    (Extract.transcript total (M.accepts pub blocks total)).Spread prover queries →
    ∀ {budget : ℕ}, 0 < budget →
    ∀ (good : (Address M.Wire total → Option Coord → CodeSlot E) → Prop),
    (∀ table,
      verifyOpen (((pubs table).withSponge (sponge table)).withDigest (digest table))
        (bytes table) = .verdict .accept → good table →
      ∃ (messages : Array Message) (rest : ℕ) (tLast : ℕ → Rq Common.terminal.innerDegree)
        (eLast : Rq Common.terminal.innerDegree) (answer : List Duplex.Event → ℕ → ByteArray),
        decode (pubs table).ops (bytes table) = .ok (messages, rest) ∧
        (sponge table).ideal = some answer ∧
        M.Last (((pubs table).withSponge (sponge table)).withDigest (digest table)) (bytes table)
          messages tLast eLast ∧
        M.n ≤ ((Extract.transcript total (M.accepts pub blocks total)).final prover
          table).rest.length ∧
        (∀ k ≤ M.n, ((Extract.transcript total (M.accepts pub blocks total)).final prover
            table).wire k =
          M.page (((pubs table).withSponge (sponge table)).withDigest (digest table))
            (bytes table) messages tLast eLast k) ∧
        M.Readings (((pubs table).withSponge (sponge table)).withDigest (digest table))
          (bytes table) messages answer blocks
          ((Extract.transcript total (M.accepts pub blocks total)).final prover table)) →
    𝔼 table, 𝔼 tape : Tape (Address M.Wire total) (Option Coord) (CodeSlot E) budget total,
        (if verifyOpen (((pubs table).withSponge (sponge table)).withDigest (digest table))
            (bytes table) = .verdict .accept ∧
          good table ∧
          M.extract pub blocks total prover budget table tape = none then (1 : ℝ) else 0) ≤
      (queries + 1) * M.eps + (queries + 1) * M.loss / budget

/-- The field `Model.bound` is `BoundFor` for the one public input `pub`. -/
theorem boundFor_const (pub : Public) : M.BoundFor pub (· = pub) :=
  ⟨by
    intro _ _ blocks total hyp fit pubs each sponge digest bytes prover queries spread budget
      positive good reads
    obtain rfl : pubs = fun _ => pub := funext each
    exact M.bound hyp fit sponge digest bytes prover spread positive good reads⟩

end For

section RareOf

variable {E : Type} [Fintype E] [Nonempty E] {Coord : Type} [Fintype Coord] [DecidableEq Coord]
  (M : Model E Coord) {L B C S D total : ℕ} (blocks : M.Blocks) {base : Public}
  (fam : M.Members base) {Out : Type} (pubOf : Out → Public) (proofOf : Out → ByteArray)
  (adversary : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) Out)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address M.Wire total

/-- The public input of each output of the adversary has the layout condition of the members. -/
theorem fits_of_member (fit : M.Fits base.layout)
    (member : ∀ out, fam.member ((pubOf out).withSponge Duplex.empty)) (out : Out) :
    M.Fits (pubOf out).layout := by
  have same : (pubOf out).layout = base.layout := (fam.same (member out)).1
  rw [same]
  exact fit

/-- `bad_closed_le` for an adversary that gives a statement and the members `fam`: a bad event
`badOf` has probability at most `(C(Q_dig + 2, 2) + 2·(Q + n)·(Q_dig + 2))/|Bytes 32|`. -/
theorem bad_closed_leOf (fit : M.Fits base.layout)
    (erased : base.ops.toList.map Op.erase = skeleton M.base) (bits : M.Bits base)
    (fresh : ∀ {pub : Public}, fam.member pub → pub.sponge.events = [])
    (member : ∀ out, fam.member ((pubOf out).withSponge Duplex.empty)) (long : M.n - 1 ≤ total)
    {queries digests : ℕ} (bounded : adversary.Bound queries digests) :
    𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        (if M.badOf blocks fam pubOf proofOf adversary table aux hash then (1 : ℝ) else 0) ≤
      (((digests + 2).choose 2 + 2 * (queries + M.n) * (digests + 2) : ℕ) : ℝ) /
        Fintype.card (Bytes 32) := by
  have core := Simulate.oracleDeps_closed_bad_le
    (M.resolveOf fam total) (deps S) (M.phiAt blocks)
    (back := M.backOf fam) (M.resolveOf_local fam bits total) (deps_closed S)
    (fun fs record point address resolved =>
      M.resolveOf_back fam erased long fs record point address resolved)
    (M.card_phiAt blocks) (openGameOf pubOf proofOf adversary)
    (M.gameOf_bound (M.fits_of_member fam pubOf fit member) bounded)
    (M.positionsOf fam.key) (width := 2)
    (fun fs point => M.positionsOf_chain fam erased bits fresh fs point) (fun _ _ => rfl)
    (M.positionsOf_alike (fun events => M.bits_member fam bits (fam.key_member events))
      (openGameOf pubOf proofOf adversary))
  refine le_trans (le_of_eq ?_) core
  exact Finset.expect_congr rfl fun table _ => Finset.expect_congr rfl fun aux _ =>
    Finset.expect_congr rfl fun hash _ => indicator_congr Iff.rfl

/-- The recording prover of the members with no named key on a closed run has at most `Q`
different keys of each stage, `Q` the count of sponge queries of the run before `closed`, for
the transcript with each verifier `accept`. -/
theorem closedProverOf_spread (accept : Prefix M.Wire Reply total → Prop)
    (erased : base.ops.toList.map Op.erase = skeleton M.base) (bits : M.Bits base)
    (fresh : ∀ {pub : Public}, fam.member pub → pub.sponge.events = [])
    {Out : Type} (pubOf : Out → Public) (proofOf : Out → ByteArray)
    (aux : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32) {Result : Type}
    {run : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32)
      (Out × Result)} {queries digests : ℕ} (bounded : run.Bound queries digests) :
    (Extract.transcript total accept).Spread
      (M.closedProverOf blocks fam pubOf proofOf aux hash run) queries := by
  refine Protocol.Spread.of_card _ _ fun table level => ?_
  unfold Model.closedProverOf
  rw [OracleComp.queries_map]
  exact Simulate.compDeps_closed_classes (M.resolveOf fam total) (deps S) (M.phiAt blocks)
    table aux hash (M.resolveOf_local fam bits total) (deps_closed S) (Address.trim level)
    (fun fs record point _ _ _ _ _ _ first second resolved resolved' trimmed trimmed' =>
      M.resolveOf_chain fam erased bits fresh total fs record point first second resolved
        resolved' trimmed trimmed')
    bounded

end RareOf

section SoundOf

variable {E : Type} [Fintype E] [Nonempty E] [DecidableEq E] {Coord : Type} [Fintype Coord]
  [DecidableEq Coord] (M : Model E Coord) {L B C S D total : ℕ} (blocks : M.Blocks)
  {base : Public} (fam : M.Members base)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address M.Wire total

section Bound

variable [Nonempty Coord] {Out : Type} (pubOf : Out → Public) (proofOf : Out → ByteArray)
  (adversary : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) Out)
  {pubV : Public} {allowed : Public → Prop}

/-- `guarded` for an adversary that gives a statement and the members `fam`: the probability
over the table and the tape that the verifier accepts the bytes of the adversary with its public
input, no bad event occurs and the extractor of `pubV` returns no output from `closedProverOf`
is at most the bound of the tower for `Q + n` different keys of each stage. `bounded`: the bound
of the tower for the public inputs with the property `allowed`. -/
theorem guardedOf (bound : M.BoundFor pubV allowed) (allowedOf : ∀ out, allowed (pubOf out))
    (hyp : M.Hyp pubV blocks total) (fitV : M.Fits pubV.layout) (fit : M.Fits base.layout)
    (erased : base.ops.toList.map Op.erase = skeleton M.base) (bits : M.Bits base)
    (fresh : ∀ {pub : Public}, fam.member pub → pub.sponge.events = [])
    (member : ∀ out, fam.member ((pubOf out).withSponge Duplex.empty))
    (hypOf : ∀ out, M.Hyp (pubOf out) blocks total)
    (sizes : M.drawBytes ≤ C) (three : M.squeezes ≤ S) (fits : 4128 ≤ D) {queries digests : ℕ}
    (bounded : adversary.Bound queries digests) {budget : ℕ} (positive : 0 < budget)
    (aux : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32) :
    𝔼 table : Addr → Reply,
        𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if M.openAcceptedOf blocks fam pubOf proofOf adversary table aux hash ∧
          ¬ M.badOf blocks fam pubOf proofOf adversary table aux hash ∧
          M.extract pubV blocks total (M.closedProverOf blocks fam
            (fun out => (pubOf out).withSponge Duplex.empty) proofOf aux hash
            (openGameOf pubOf proofOf adversary)) budget table tape = none
          then (1 : ℝ) else 0) ≤
      ((queries + M.n : ℕ) + 1) * M.eps + ((queries + M.n : ℕ) + 1) * M.loss / budget := by
  have core := bound.bound hyp fitV
    (fun table => pubOf (adversary.eval (M.seenOf blocks fam pubOf proofOf adversary table aux
      hash) hash))
    (fun _ => allowedOf _)
    (fun table => spongeOf (M.seenOf blocks fam pubOf proofOf adversary table aux hash))
    (fun _ => digestOf hash)
    (fun table => proofOf (adversary.eval (M.seenOf blocks fam pubOf proofOf adversary table aux
      hash) hash))
    (M.closedProverOf blocks fam (fun out => (pubOf out).withSponge Duplex.empty) proofOf aux
            hash (openGameOf pubOf proofOf adversary))
    (M.closedProverOf_spread blocks fam (M.accepts pubV blocks total) erased bits fresh _ proofOf
      aux hash (M.gameOf_bound (M.fits_of_member fam pubOf fit member) bounded))
    positive (fun table => ¬ M.badOf blocks fam pubOf proofOf adversary table aux hash)
    (fun table accepted clean =>
      M.reads_of_goodOf blocks fam pubOf proofOf adversary member
        (M.fits_of_member fam pubOf fit member) hypOf sizes three fits
        (M.accepts pubV blocks total) table aux hash accepted (not_or.mp clean).1
        (not_or.mp clean).2)
  refine le_trans (le_of_eq ?_) core
  exact Finset.expect_congr rfl fun table _ => Finset.expect_congr rfl fun tape _ =>
    indicator_congr Iff.rfl

/-- The soundness bound of the byte verifier for a schedule and an adversary that gives a
statement with the bytes, under the ideal sponge and the ideal digest (Akita Theorem 10.17 with
Lemma 10.47 and (213)). For the members `fam`, of which the public input of each output of the
adversary with a sponge with no event is a member, a public input `pubV` of the extractor with
the layout condition and the hypotheses `Hyp`, the bound `BoundFor` of the tower for the public
inputs of the adversary, and each adversary with at most `Q` queries to the sponge and `Q_dig`
queries to the digest oracle: the probability that the verifier accepts the bytes of the
adversary with its public input and the extractor of the tower returns no output from
`closedProverOf` is at most `(Q + n + 1)·eps + (Q + n + 1)·loss/budget +
(C(Q_dig + 2, 2) + 2·(Q + n)·(Q_dig + 2))/|Bytes 32|`. The statement adds no term. -/
theorem soundOf (bound : M.BoundFor pubV allowed) (allowedOf : ∀ out, allowed (pubOf out))
    (hyp : M.Hyp pubV blocks total) (fitV : M.Fits pubV.layout) (fit : M.Fits base.layout)
    (fresh : ∀ {pub : Public}, fam.member pub → pub.sponge.events = [])
    (member : ∀ out, fam.member ((pubOf out).withSponge Duplex.empty))
    (hypOf : ∀ out, M.Hyp (pubOf out) blocks total)
    (sizes : M.drawBytes ≤ C) (three : M.squeezes ≤ S) (fits : 4128 ≤ D) {queries digests : ℕ}
    (bounded : adversary.Bound queries digests) {budget : ℕ} (positive : 0 < budget) :
    𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if M.openAcceptedOf blocks fam pubOf proofOf adversary table aux hash ∧
          M.extract pubV blocks total (M.closedProverOf blocks fam
            (fun out => (pubOf out).withSponge Duplex.empty) proofOf aux hash
            (openGameOf pubOf proofOf adversary)) budget table tape = none
          then (1 : ℝ) else 0) ≤
      ((queries + M.n : ℕ) + 1) * M.eps + ((queries + M.n : ℕ) + 1) * M.loss / budget +
        (((digests + 2).choose 2 + 2 * (queries + M.n) * (digests + 2) : ℕ) : ℝ) /
          Fintype.card (Bytes 32) := by
  by_cases scripted : script base.layout base.plan = .ok base.ops
  · have erased : base.ops.toList.map Op.erase = skeleton M.base := M.erased fit scripted
    have bits : M.Bits base := M.bits_of_scripted fit scripted
    have rare : 𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        (if M.badOf blocks fam pubOf proofOf adversary table aux hash then (1 : ℝ) else 0) ≤
        (((digests + 2).choose 2 + 2 * (queries + M.n) * (digests + 2) : ℕ) : ℝ) /
          Fintype.card (Bytes 32) := by
      have core := M.bad_closed_leOf (total := total) blocks fam pubOf proofOf adversary fit
        erased bits fresh member ((Nat.sub_le _ _).trans (M.inside hyp)) bounded
      refine le_trans (le_of_eq ?_) core
      refine Eq.trans ?_ (expect_fintype (T := Addr → Reply) inferInstance _ _)
      exact Finset.expect_congr rfl fun table _ => Finset.expect_congr rfl fun aux _ =>
        Finset.expect_congr rfl fun hash _ => indicator_congr Iff.rfl
    exact expect_union_le (T := Addr → Reply) (A := Sponge.Base L B C → Sponge.Y S C)
      (H := Sponge.Str D → Bytes 32)
      (P := Tape Addr (Option Coord) (CodeSlot E) budget total)
      (guarded := fun table aux hash tape =>
        M.openAcceptedOf blocks fam pubOf proofOf adversary table aux hash ∧
          ¬ M.badOf blocks fam pubOf proofOf adversary table aux hash ∧
          M.extract pubV blocks total (M.closedProverOf blocks fam
            (fun out => (pubOf out).withSponge Duplex.empty) proofOf aux hash
            (openGameOf pubOf proofOf adversary)) budget table tape = none)
      (bad := fun table aux hash => M.badOf blocks fam pubOf proofOf adversary table aux hash)
      (fun aux hash => M.guardedOf blocks fam pubOf proofOf adversary bound allowedOf hyp fitV fit
        erased bits fresh member hypOf sizes three fits bounded positive aux hash)
      rare fun _ _ _ _ event clean => ⟨event.1, clean, event.2⟩
  · have never : ∀ (table : Addr → Reply) (aux : Sponge.Base L B C → Sponge.Y S C)
        (hash : Sponge.Str D → Bytes 32),
        ¬ M.openAcceptedOf blocks fam pubOf proofOf adversary table aux hash :=
      fun _ _ _ accepted =>
        scripted (M.scripted_of_acceptedOf blocks fam pubOf proofOf adversary member accepted)
    have small := M.eps_nonneg
    refine le_trans (Simulate.expect_le_const _ 0 fun table => Simulate.expect_le_const _ 0
      fun aux => Simulate.expect_le_const _ 0 fun hash => Simulate.expect_le_const _ 0
        fun tape => le_of_eq (ite_eq_right fun both => never table aux hash both.1)) ?_
    positivity

/-- `soundOf` for the experiment with a uniform table of the sponge and a uniform digest
function: the probability that `verifyOpen` accepts the bytes of the adversary with its public
input is at most the probability, in the recording prover, that the verifier accepts and the
extractor of the tower returns an output from `closedProverOf`, plus the bound of `soundOf`. -/
theorem sound_realOf (bound : M.BoundFor pubV allowed) (allowedOf : ∀ out, allowed (pubOf out))
    (hyp : M.Hyp pubV blocks total) (fitV : M.Fits pubV.layout) (fit : M.Fits base.layout)
    (fresh : ∀ {pub : Public}, fam.member pub → pub.sponge.events = [])
    (member : ∀ out, fam.member ((pubOf out).withSponge Duplex.empty))
    (hypOf : ∀ out, M.Hyp (pubOf out) blocks total)
    (sizes : M.drawBytes ≤ C) (three : M.squeezes ≤ S) (fits : 4128 ≤ D) {queries digests : ℕ}
    (bounded : adversary.Bound queries digests) {budget : ℕ} (positive : 0 < budget) :
    𝔼 fs : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        (if verifyOpen ((pubOf (adversary.eval fs hash)).withOracles fs hash)
            (proofOf (adversary.eval fs hash)) = .verdict .accept
          then (1 : ℝ) else 0) ≤
      (𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if M.openAcceptedOf blocks fam pubOf proofOf adversary table aux hash ∧
          M.extract pubV blocks total (M.closedProverOf blocks fam
            (fun out => (pubOf out).withSponge Duplex.empty) proofOf aux hash
            (openGameOf pubOf proofOf adversary)) budget table tape ≠ none
          then (1 : ℝ) else 0)) +
        (((queries + M.n : ℕ) + 1) * M.eps + ((queries + M.n : ℕ) + 1) * M.loss / budget +
          (((digests + 2).choose 2 + 2 * (queries + M.n) * (digests + 2) : ℕ) : ℝ) /
            Fintype.card (Bytes 32)) := by
  refine le_trans (le_of_eq (M.closedGameOf_law (total := total) blocks fam pubOf proofOf
    adversary fit member ((Nat.sub_le _ _).trans (M.inside hyp))).symm) ?_
  refine le_trans (le_of_eq (expect_fintype _ (inferInstance : Fintype (Addr → Reply)) _)) ?_
  exact expect_cover_le (T := Addr → Reply) (A := Sponge.Base L B C → Sponge.Y S C)
    (H := Sponge.Str D → Bytes 32)
    (P := Tape Addr (Option Coord) (CodeSlot E) budget total)
    (accept := fun table aux hash =>
      M.openAcceptedOf blocks fam pubOf proofOf adversary table aux hash)
    (M.soundOf blocks fam pubOf proofOf adversary bound allowedOf hyp fitV fit fresh member hypOf
      sizes three fits bounded positive)
    fun table aux hash tape accepted => by
      by_cases lost : M.extract pubV blocks total (M.closedProverOf blocks fam
          (fun out => (pubOf out).withSponge Duplex.empty) proofOf aux hash
          (openGameOf pubOf proofOf adversary)) budget table tape = none
      · exact Or.inr ⟨accepted, lost⟩
      · exact Or.inl ⟨accepted, lost⟩

end Bound

end SoundOf

section Rare

variable {E : Type} [Fintype E] [Nonempty E] {Coord : Type} [Fintype Coord] [DecidableEq Coord]
  (M : Model E Coord) {L B C S D total : ℕ} (blocks : M.Blocks) (pubV : Public)
  (adversary : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address M.Wire total

/-- The bound `ε_dig` of Akita (213) for the experiment, with the count `Q + n` of the run before
`closed`: for a uniform `table`, a uniform `aux` and a uniform digest function, a bad event `bad`
has probability at most `(C(Q_dig + 2, 2) + 2·(Q + n)·(Q_dig + 2))/|Bytes 32|`, for an adversary
with at most `Q` sponge queries and `Q_dig` digest queries. -/
theorem bad_closed_le (layout : M.Fits pubV.layout)
    (scripted : script pubV.layout pubV.plan = .ok pubV.ops) (long : M.n - 1 ≤ total)
    {queries digests : ℕ} (bounded : adversary.Bound queries digests) :
    𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        (if M.bad blocks pubV adversary table aux hash then (1 : ℝ) else 0) ≤
      (((digests + 2).choose 2 + 2 * (queries + M.n) * (digests + 2) : ℕ) : ℝ) /
        Fintype.card (Bytes 32) := by
  obtain ⟨erased, bits⟩ := M.assembly layout scripted
  exact M.bad_closed_leOf blocks (Paged.Members.const M.toPaged (pubV.withSponge Duplex.empty))
    (fun _ => pubV) id adversary layout erased bits (fun same => same ▸ fresh pubV)
    (fun _ => rfl) long bounded

end Rare

section Sound

variable {E : Type} [Fintype E] [Nonempty E] [DecidableEq E] {Coord : Type} [Fintype Coord]
  [DecidableEq Coord] (M : Model E Coord) {L B C S D total : ℕ} (blocks : M.Blocks)
  (pubV : Public)
  (adversary : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address M.Wire total

local notation "seen" => M.seen blocks pubV adversary

/-- The recording prover with no named key on a closed run has at most `Q` different keys of each
stage, `Q` the count of sponge queries of the run before `closed`: one sponge query settles the
keys of one chain, and their addresses have the same key of each stage (`resolveAt_chain`).
`pub0` is the public input of `resolveAt`, a script of the schedule with the work bits of the
stage table and a sponge with no event. -/
theorem closedProver_spread {pub0 : Public} (pages : Public)
    (erased : pub0.ops.toList.map Op.erase = skeleton M.base) (bits : M.Bits pub0)
    (fresh : pub0.sponge.events = []) (aux : Sponge.Base L B C → Sponge.Y S C)
    (hash : Sponge.Str D → Bytes 32) {Result : Type}
    {run : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32)
      (ByteArray × Result)} {queries digests : ℕ} (bounded : run.Bound queries digests) :
    (Extract.transcript total (M.accepts pages blocks total)).Spread
      (M.closedProver blocks pub0 aux hash run) queries :=
  M.closedProverOf_spread blocks (Paged.Members.const M.toPaged pub0)
    (M.accepts pages blocks total) erased bits (fun same => same ▸ fresh) (fun _ => pub0) id aux
    hash bounded

section Bound

variable [Nonempty Coord]

/-- The bound `Model.bound` for the recording prover on the experiment, for each `aux` and each
digest function: the probability over the table and the tape that the verifier accepts the bytes
of the adversary, no bad event occurs and the extractor returns no output from `closedProver` is
at most the bound of the tower for `Q + n` different keys of each stage. `scripted`: the layout
takes the plan. -/
theorem guarded (layout : M.Fits pubV.layout)
    (scripted : script pubV.layout pubV.plan = .ok pubV.ops) (hyp : M.Hyp pubV blocks total)
    (sizes : M.drawBytes ≤ C) (three : M.squeezes ≤ S) (fits : 4128 ≤ D) {queries digests : ℕ}
    (bounded : adversary.Bound queries digests) {budget : ℕ} (positive : 0 < budget)
    (aux : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32) :
    𝔼 table : Addr → Reply,
        𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if M.openAccepted blocks pubV adversary table aux hash ∧
          ¬ M.bad blocks pubV adversary table aux hash ∧
          M.extract pubV blocks total
            (M.closedProver blocks (pubV.withSponge Duplex.empty) aux hash
              (openGame pubV adversary))
            budget table tape = none then (1 : ℝ) else 0) ≤
      ((queries + M.n : ℕ) + 1) * M.eps + ((queries + M.n : ℕ) + 1) * M.loss / budget := by
  obtain ⟨erased, bits⟩ := M.assembly layout scripted
  exact M.guardedOf blocks (Paged.Members.const M.toPaged (pubV.withSponge Duplex.empty))
    (fun _ => pubV) id adversary (M.boundFor_const pubV) (fun _ => rfl) hyp layout layout erased
    bits (fun same => same ▸ fresh pubV) (fun _ => rfl) (fun _ => hyp) sizes three fits bounded
    positive aux hash

/-- The soundness bound of the byte verifier for a schedule, under the ideal sponge and the ideal
digest (Akita Theorem 10.17 with Lemma 10.47 and (213)). For a public input with the layout
condition and the hypotheses `Hyp` of the schedule, and each adversary with at most `Q` queries
to the sponge and `Q_dig` queries to the digest oracle: in the recording prover with a uniform
`table`, a uniform `aux` and a uniform digest function, the probability that the verifier accepts
the bytes of the adversary and the extractor of the tower returns no output from `closedProver`
is at most `(Q + n + 1)·eps + (Q + n + 1)·loss/budget +
(C(Q_dig + 2, 2) + 2·(Q + n)·(Q_dig + 2))/|Bytes 32|`. No hypothesis is about the prover, the
transcript, the readings or the work bits. -/
theorem sound (layout : M.Fits pubV.layout) (hyp : M.Hyp pubV blocks total)
    (sizes : M.drawBytes ≤ C) (three : M.squeezes ≤ S) (fits : 4128 ≤ D) {queries digests : ℕ}
    (bounded : adversary.Bound queries digests) {budget : ℕ} (positive : 0 < budget) :
    𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if M.openAccepted blocks pubV adversary table aux hash ∧
          M.extract pubV blocks total
            (M.closedProver blocks (pubV.withSponge Duplex.empty) aux hash
              (openGame pubV adversary))
            budget table tape = none then (1 : ℝ) else 0) ≤
      ((queries + M.n : ℕ) + 1) * M.eps + ((queries + M.n : ℕ) + 1) * M.loss / budget +
        (((digests + 2).choose 2 + 2 * (queries + M.n) * (digests + 2) : ℕ) : ℝ) /
          Fintype.card (Bytes 32) :=
  M.soundOf blocks (Paged.Members.const M.toPaged (pubV.withSponge Duplex.empty))
    (fun _ => pubV) id adversary (M.boundFor_const pubV) (fun _ => rfl) hyp layout layout
    (fun same => same ▸ fresh pubV) (fun _ => rfl) (fun _ => hyp) sizes three fits bounded
    positive

/-- `Model.sound` for the experiment with a uniform table of the sponge and a uniform digest
function: the probability that `verifyOpen` accepts the bytes of the adversary is at most the
probability, in the recording prover, that the verifier accepts and the extractor of the tower
returns an output from `closedProver`, plus the bound of `Model.sound`. -/
theorem sound_real (layout : M.Fits pubV.layout) (hyp : M.Hyp pubV blocks total)
    (sizes : M.drawBytes ≤ C) (three : M.squeezes ≤ S) (fits : 4128 ≤ D) {queries digests : ℕ}
    (bounded : adversary.Bound queries digests) {budget : ℕ} (positive : 0 < budget) :
    𝔼 fs : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        (if verifyOpen (pubV.withOracles fs hash) (adversary.eval fs hash) = .verdict .accept
          then (1 : ℝ) else 0) ≤
      (𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if M.openAccepted blocks pubV adversary table aux hash ∧
          M.extract pubV blocks total
            (M.closedProver blocks (pubV.withSponge Duplex.empty) aux hash
              (openGame pubV adversary))
            budget table tape ≠ none then (1 : ℝ) else 0)) +
        (((queries + M.n : ℕ) + 1) * M.eps + ((queries + M.n : ℕ) + 1) * M.loss / budget +
          (((digests + 2).choose 2 + 2 * (queries + M.n) * (digests + 2) : ℕ) : ℝ) /
            Fintype.card (Bytes 32)) :=
  M.sound_realOf blocks (Paged.Members.const M.toPaged (pubV.withSponge Duplex.empty))
    (fun _ => pubV) id adversary (M.boundFor_const pubV) (fun _ => rfl) hyp layout layout
    (fun same => same ▸ fresh pubV) (fun _ => rfl) (fun _ => hyp) sizes three fits bounded
    positive

end Bound

end Sound

end Model

end NightstreamFPrime.Spec.Compression.Akita.Replay
