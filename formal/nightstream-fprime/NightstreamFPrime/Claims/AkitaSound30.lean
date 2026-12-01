import NightstreamFPrime.Spec.Compression.Akita.Replay.Real30
import NightstreamFPrime.Spec.Compression.Akita.Replay.Seed30
import NightstreamFPrime.Spec.Compression.Akita.Replay.Members30

/-! # Claims: the soundness bound of the byte verifier for `key30.aks`

The bound of the extraction for the Lean byte verifier `Spec.Compression.Akita.Replay.verifyProof`
under each of the two rows of the schedule file `crates/ns-compress/artifacts/key30.aks` of the
shipped key of `2^19` blocks, with no hypothesis about the prover (Akita, ePrint 2026/1983,
revision of 2026-11-23, Theorem 10.17, Lemma 9.1, Lemma 10.47 with (213) and Section 10.3;
`SPEC.md` Algorithm 10 and section 9; `SECURITY_MODEL.md` adversary 6 and trust item 7;
`decisions/akita-compression.md`).

- Experiment: the sponge is a uniform table `fs : Sponge.Base L B C → Sponge.Y S C`. A key is a
  list of at most `L` events (absorbs of at most `B` bytes, squeezes of at most `C` bytes) whose
  first event is not a squeeze. One query of a key gives the answers of each squeeze after the
  key (at most `S` squeezes of at most `C` bytes). A sponge query outside these bounds gets bytes
  `0xFF` (`Spec.Compression.Akita.Replay.Sponge.answerOf`). The digest is a uniform table
  `hash : Sponge.Str D → Bytes 32`, and a digest input of more than `D` bytes gets the empty
  string (`Spec.Compression.Akita.Replay.digestOf`). The adversary is a
  `Spec.Compression.Akita.Digest.Run` with at most `Q` sponge queries and `Q_dig` digest queries
  that gives the proof bytes. An adversary outside the bounds `L`, `B`, `C`, `S`, `D` is outside
  the claims. The public input is fixed before the oracles, except in
  `key30_verify_sound_family`.
- `key30_verify_sound_family` has the bound of `key30_verify_sound` for a public input that the
  adversary selects after its queries, from a family with distinct sessions and distinct
  statements (`Spec.Compression.Akita.Replay.members30`). These two premises are on the encoding
  of the statement: the sponge absorbs only the SHA3-256 digest of each commitment, so only the
  session binds the statement. Their closed instance is `Spec.Compression.Akita.Replay.pair30_guard`,
  and they are false for the family of the prefixes of the final verifier.
- Scope: the verifier is the Lean verifier, not the verifier of the pinned Akita code
  (`SECURITY_MODEL.md`, trust item 7).
- The bound is for the event that the verifier accepts and the extractor returns no output.
  `key30_verify_output` states what an output of the extractor is for the public input of the
  byte verifier: a certified decommitment of each commitment of the public input, or a solution
  of Module-SIS. `key30_verify_knowledge` bounds the event that the verifier accepts and the
  extractor returns no decommitment, with the term `Replay.breakChance30`: the probability that
  the extractor returns a solution of Module-SIS, at the fixed seed of the public input.
  `key30_break_solved` states that this solution is for a view of the setup prefix of the seed.
  `key30_break_uniform` and `key30_break_paged` give the terms `Adv_I(B_I)` and `Δ_setup` of
  Akita Theorem 10.46, (210), for the extractor of the tower whose setup is a uniform vector, for
  each prover. The byte verifier `Replay.verifyProof` reads its setup from the seed only, so
  these terms are not joined with `key30_verify_knowledge`.
- `key30_open_sound` and `key30_open_paged` are the one inequality of the form of Akita Theorem
  10.46, (210): the bound of `key30_verify_sound` plus the terms `Adv_I(B_I)` (and `Δ_setup`).
  Their verifier is `Replay.verifyOpen`, which reads the setup array of the public input and is
  `Replay.verifyProof` when that array is empty. The setup is a uniform vector, or the rejection
  of uniform page streams that the statement and the adversary read, and the commitment rows of the
  verifier setup are the output of the Lean commitment algorithm for it, so `Registered30` is a
  theorem there. `key30_open_sound_real` and `key30_open_paged_real` bound the accept probability
  of the real experiment, in which the adversary runs with a uniform sponge table and a uniform
  digest function.
- `key30_verify_expanded`, `key30_verify_seed` and `key30_lost_seed` are the link to the seed:
  when the seed expands to `2^23` elements, `verifyProof` is `verifyOpen` with this expansion as
  its setup array; for setup rows that are 32 canonical words with `Registered30`, the verifier
  and the event `Replay.Lost30` of the experiment of `key30_open_paged` at the SHAKE256 page
  streams of the seed are those of `verifyProof`. These three claims have no probability.
- Limits: Lean has an executable definition of the SHAKE256 page streams and no ideal (uniform)
  model of them, so no claim has the inequality of (210) for the one fixed seed; the statement of
  these claims is a function of the setup or of the page streams and is fixed before the sponge and
  the digest; the finders (`Replay.finder30`, `Replay.openFinder30`, `Replay.breakFinder30`,
  `Replay.openStreamsFinder30`) are functions with no running time; the sums have the 54 views and
  not the 18 instances; and Lean has no statement that an instance is hard (`[MSIS]`). The bounds
  have no term for the three commitment digests.
- Assumptions: `[KECCAK]`. One premise is open:
  `Spec.Compression.Akita.Replay.Registered30`, the premise "correct preprocessing" of Akita
  Lemma 9.1: the rows `Public.setupRows` of the verification key are the Lean commitment of the
  setup prefix. The seed claims also take the facts `size` and `canonical` of these rows (32
  canonical words).
- Guard against a vacuous statement: `Spec.Compression.Akita.Replay.sound30_guard` (the block
  maps and the sizes), `Spec.Compression.Akita.Replay.uniform30_guard` (for each row, a public
  input whose statement passes the checks `Public.shaped` of the verifier, so `verifyOpen` does
  not reject it at the statement), `Spec.Compression.Akita.Replay.seed30_guard` (`Registered30`,
  `size` and `canonical` for the rows of the Lean commitment), and the executed run
  `tests/AkitaSound30Run.lean` on the two proof vectors of `key30.aks`: each honest run has 587
  stage bases and needs `L ≥ 2404`, `B ≥ 22208`, `C ≥ 8256`, `S ≥ 3`, `D ≥ 4128`; the seed
  expands to `2^23` elements; the setup rows are 32 canonical words; and `verifyOpen` accepts
  each proof with this expansion as its setup array. No theorem gives a proof that a verifier
  accepts, and the run does not check `Registered30`. -/

namespace NightstreamFPrime.Claims.AkitaSound30

open scoped BigOperators
open NightstreamFPrime.Spec
open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address OpensAt)
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.AjtaiSetupV1.Rejection
attribute [local instance low] Classical.propDecidable

/-- The soundness bound of the Lean byte verifier `Replay.verifyProof` for a row `r` of
`crates/ns-compress/artifacts/key30.aks`, with no hypothesis about the prover (Akita Theorem
10.17 with Lemma 9.1, and Lemma 10.47 with (213), ePrint 2026/1983, revision of 2026-11-23). For
a public input of `layout30 r` with the statement shape `root30 r`, the setup facts of the seed,
and each adversary with at most `Q = queries` queries to the sponge and `Q_dig = digests` queries
to the digest oracle: the probability that the verifier accepts the bytes of the adversary and the
extractor of the tower of 587 stages returns no output is at most
`(Q + 588)·(1622923/(4096·|E|) + (1179 + B)/q²) + (Q + 588)·(1188 + B)/budget +
(C(Q_dig + 2, 2) + 2·(Q + 587)·(Q_dig + 2))/256^32`, with `B = B_1 + B_2 + B_3` the counts of the
live witness blocks of the row at the levels 1, 2 and 3. `Q + 587` counts the queries of the
adversary and of the verifier, as in Akita Lemma 10.47. The first term is the extraction error of
the 587 stages, the second term is the loss of the extractor with `budget` attempts, and the
third term is the bound of a collision or a guess of the 32-byte digests of the two last blocks.
The event is in the recording prover: `table` is the uniform table of the model on the keys of
the stage inputs, `aux` gives the other bytes of the sponge, `Model.accepted` of `model30` says
that `Replay.verifyProof` accepts with the sponge table that the adversary sees, and the
extractor is `Checkpoint.extract` on the body of the tower with the prover `Model.closedProver`.
`key30_verify_law` shows that the accept event has the probability of the experiment with a
uniform sponge. Open premise: `registered`, the premise of Akita Lemma 9.1 that the rows
`Public.setupRows` of the verification key are the commitment of the Lean algorithm to the setup
prefix. Hypotheses on the model: block
maps into the coordinates of an answer that are injective, with 28 coordinates or more
(`apart`), more than 586 stages, squeezes of 8256 bytes (`drawBytes30`), 3 squeezes after an
absorb, and digest inputs of 4128 bytes. The claim gives no bound on the event that the verifier
accepts and the extractor returns an output: each such output is a decommitment or a solution of
Module-SIS (`Claims.AkitaOpening30.key30_opening_sound`), and Lean gives no bound on the probability
of a solution. -/
theorem key30_verify_sound
    {E : Type}
    [fieldE : Field E]
    [fintypeE : Fintype E]
    [decidableEqE : DecidableEq E]
    [algebraZqE : Algebra Zq E]
    [degree2E : Degree2 E]
    {Coord : Type}
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    {L B C S D total : ℕ}
    {r : Key30.Row}
    (member : r ∈ Key30.rows)
    (blocks : Blocks30 r Coord)
    (pubV : Public)
    (adversary : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)
    {zMax rice : ℕ}
    (layout : pubV.layout = layout30 r zMax rice)
    {full : Array Fq}
    (terminalSetup : pubV.sealed.setupFor pubV.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pubV.sealed.setupFor (fold30 r ℓ).setupCount).isSome)
    (root : pubV.root = root30 r)
    (apart : blocks.Apart)
    (registered : Registered30 r pubV.sealed)
    (inside : 586 < total)
    (sizes : drawBytes30 ≤ C)
    (three : 3 ≤ S)
    (fits : 4128 ≤ D)
    {queries digests : ℕ}
    (bounded : adversary.Bound queries digests)
    {budget : ℕ}
    (positive : 0 < budget) :
    𝔼 table : Address (Key30.Wire r E) total → Option Coord → CodeSlot E,
        𝔼 aux : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Checkpoint.Tape (Address (Key30.Wire r E) total) (Option Coord) (CodeSlot E)
          budget total,
        (if (model30 (E := E) member).accepted blocks pubV adversary table aux hash ∧
          Checkpoint.extract (blocks.body (E := E) member pubV.sealed total)
            ((model30 (E := E) member).closedProver blocks (pubV.withSponge Duplex.empty).sealed
              aux hash (game pubV adversary))
            budget table tape = none then (1 : ℝ) else 0) ≤
      ((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
          ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
            (1 / (fieldModulus : ℝ) ^ 2)) +
        ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
        (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
          Fintype.card (Bytes 32) :=
  verifyProof_sound30 member blocks pubV adversary layout terminalSetup expanded root apart
    registered inside sizes three fits bounded positive

/-- `key30_verify_sound` for the experiment with a uniform table of the sponge and a uniform
digest function, for a row of `crates/ns-compress/artifacts/key30.aks` (Akita Lemma 10.47, ePrint
2026/1983, revision of 2026-11-23). The probability that `Replay.verifyProof`, with the sponge
`fs` and the digest function `hash`, accepts the bytes that the adversary gives with these two
oracles is at most the sum of two numbers. The first is the probability, in the recording
prover, that the verifier accepts and the extractor returns an output. The second is the bound
of `key30_verify_sound`. Lean gives no bound on the first number: an output of the extractor is a
decommitment or a solution of Module-SIS (`Claims.AkitaOpening30.key30_opening_sound`). The
experiment is finite: a sponge query outside the bounds `L`, `B`, `C`, `S` gets bytes `0xFF`, a
digest input of more than `D` bytes gets the empty string, and an adversary with such a query is
outside the claim. -/
theorem key30_verify_sound_real
    {E : Type}
    [fieldE : Field E]
    [fintypeE : Fintype E]
    [decidableEqE : DecidableEq E]
    [algebraZqE : Algebra Zq E]
    [degree2E : Degree2 E]
    {Coord : Type}
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    {L B C S D total : ℕ}
    {r : Key30.Row}
    (member : r ∈ Key30.rows)
    (blocks : Blocks30 r Coord)
    (pubV : Public)
    (adversary : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)
    {zMax rice : ℕ}
    (layout : pubV.layout = layout30 r zMax rice)
    {full : Array Fq}
    (terminalSetup : pubV.sealed.setupFor pubV.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pubV.sealed.setupFor (fold30 r ℓ).setupCount).isSome)
    (root : pubV.root = root30 r)
    (apart : blocks.Apart)
    (registered : Registered30 r pubV.sealed)
    (inside : 586 < total)
    (sizes : drawBytes30 ≤ C)
    (three : 3 ≤ S)
    (fits : 4128 ≤ D)
    {queries digests : ℕ}
    (bounded : adversary.Bound queries digests)
    {budget : ℕ}
    (positive : 0 < budget) :
    𝔼 fs : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        (if verifyProof (pubV.withOracles fs hash) (adversary.eval fs hash) = .verdict .accept
          then (1 : ℝ) else 0) ≤
      (𝔼 table : Address (Key30.Wire r E) total → Option Coord → CodeSlot E,
        𝔼 aux : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Checkpoint.Tape (Address (Key30.Wire r E) total) (Option Coord) (CodeSlot E)
          budget total,
        (if (model30 (E := E) member).accepted blocks pubV adversary table aux hash ∧
          Checkpoint.extract (blocks.body (E := E) member pubV.sealed total)
            ((model30 (E := E) member).closedProver blocks (pubV.withSponge Duplex.empty).sealed
              aux hash (game pubV adversary))
            budget table tape ≠ none then (1 : ℝ) else 0)) +
        (((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
          ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
            (1 / (fieldModulus : ℝ) ^ 2)) +
        ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
        (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
          Fintype.card (Bytes 32)) :=
  verifyProof_sound30_real member blocks pubV adversary layout terminalSetup expanded root apart
    registered inside sizes three fits bounded positive

/-- `key30_verify_sound` for a statement that the adversary selects after its queries, from a
family of public inputs with distinct sessions and distinct statements, for a row `r` of
`crates/ns-compress/artifacts/key30.aks` (Akita Theorem 10.17 with Lemma 9.1, and Lemma 10.47
with (213), for the adaptive statement of Definition 3.7; ePrint 2026/1983, revision of
2026-11-23). The adversary `adversaryOf`, with at most `Q` sponge queries and `Q_dig` digest
queries, gives an output `out`: the public input `pubOf out`, which restates `pubV` in the
session and the groups (`restated`) and with a sponge with no event is in the family `family`
(`inFamily`), and the bytes `proofOf out`. The members of the recording prover are
`Replay.members30`: the member of a sponge key is the member whose session the channel absorbs,
and the member of a first page is the member with the statement of the page
(`Replay.statementOf30`). The probability that the verifier `Replay.verifyOpen` accepts in the
recording prover and the extractor returns no output is at most the bound of
`key30_verify_sound`, with no term for the statement. Premises on the family: `fallback` is a
member (`holds`); the members have the layout and the plan of `pubV` (`same`), a sponge with no
event (`fresh`) and sessions of fewer than `2^64` bytes (`short`); and they have distinct
sessions (`sessions`) and distinct statements (`statements`). `sessions` and `statements` are
premises on the encoding of the statement: the sponge absorbs only the SHA3-256 digest of each
commitment, so only the session binds a statement that the adversary selects. Their closed
instance is `Replay.pair30_guard`, the family `Replay.pairFamily30` of two statements with the
values 0 and 1 and with sessions of one byte. They are false for the family of the prefixes of
the final verifier, in which two prefixes can have one statement and two sessions, so the bounds
of `Claims.AkitaJoin30` do not use this claim. The event is in the recording prover, and the
verifier reads the setup array of `pubV`, not the seed. Open premise: `registered`, the premise
of Akita Lemma 9.1 that the setup rows of `pubV` are the Lean commitment of the setup prefix. -/
theorem key30_verify_sound_family
    {E : Type}
    [fieldE : Field E]
    [fintypeE : Fintype E]
    [decidableEqE : DecidableEq E]
    [algebraZqE : Algebra Zq E]
    [degree2E : Degree2 E]
    {Coord : Type}
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    {L B C S D total : ℕ}
    {r : Key30.Row}
    (member : r ∈ Key30.rows)
    (blocks : Blocks30 r Coord)
    (pubV : Public)
    {zMax rice : ℕ}
    (layout : pubV.layout = layout30 r zMax rice)
    {full : Array Fq}
    (terminalSetup : pubV.setupFor pubV.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pubV.setupFor (fold30 r ℓ).setupCount).isSome)
    (root : pubV.root = root30 r)
    (apart : blocks.Apart)
    (registered : Registered30 r pubV)
    (inside : 586 < total)
    (sizes : drawBytes30 ≤ C)
    (three : 3 ≤ S)
    (fits : 4128 ≤ D)
    (family : Public → Prop)
    (fallback : Public)
    (holds : family fallback)
    (same : ∀ {pub : Public}, family pub → pub.layout = pubV.layout ∧ pub.plan = pubV.plan)
    (fresh : ∀ {pub : Public}, family pub → pub.sponge.events = [])
    (short : ∀ {pub : Public}, family pub → pub.session.size < 2 ^ 64)
    (sessions : ∀ {pub pub' : Public}, family pub → family pub' → pub.session = pub'.session →
      pub = pub')
    (statements : ∀ {pub pub' : Public}, family pub → family pub' →
      statementOf30 (E := E) r pub = statementOf30 r pub' → pub = pub')
    {Out : Type}
    (pubOf : Out → Public)
    (proofOf : Out → ByteArray)
    (restated : ∀ out, pubV.Restates (pubOf out))
    (inFamily : ∀ out, family ((pubOf out).withSponge Duplex.empty))
    (adversaryOf : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) Out)
    {queries digests : ℕ}
    (bounded : adversaryOf.Bound queries digests)
    {budget : ℕ}
    (positive : 0 < budget) :
    𝔼 table : Address (Key30.Wire r E) total → Option Coord → CodeSlot E,
        𝔼 aux : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Checkpoint.Tape (Address (Key30.Wire r E) total) (Option Coord) (CodeSlot E)
          budget total,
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
  verifyOpen_sound30Family member blocks pubV layout terminalSetup expanded root apart registered
    inside sizes three fits family fallback holds @same @fresh @short @sessions @statements pubOf
    proofOf restated inFamily adversaryOf bounded positive

/-- The simulation of `key30_verify_sound` is exact (Akita Lemma 10.47, the paragraph
"Simulation", ePrint 2026/1983, revision of 2026-11-23): for a public input of `layout30 r` and
586 stages or more, the verifier accepts the bytes of the adversary in the recording prover
(uniform `table`, uniform `aux`, uniform digest function) with the same probability as in the
experiment with a uniform table `fs` of the sponge and a uniform digest function. The claim has
no hypothesis on the adversary, on the statement shape or on the setup. -/
theorem key30_verify_law
    {E : Type}
    [fieldE : Field E]
    [fintypeE : Fintype E]
    [algebraZqE : Algebra Zq E]
    [degree2E : Degree2 E]
    {Coord : Type}
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    {L B C S D total : ℕ}
    {r : Key30.Row}
    (member : r ∈ Key30.rows)
    (blocks : Blocks30 r Coord)
    (pubV : Public)
    (adversary : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)
    {zMax rice : ℕ}
    (layout : pubV.layout = layout30 r zMax rice)
    (long : 586 ≤ total) :
    𝔼 table : Address (Key30.Wire r E) total → Option Coord → CodeSlot E,
        𝔼 aux : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        (if (model30 (E := E) member).accepted blocks pubV adversary table aux hash
          then (1 : ℝ) else 0) =
      𝔼 fs : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        (if verifyProof (pubV.withOracles fs hash) (adversary.eval fs hash) = .verdict .accept
          then (1 : ℝ) else 0) :=
  closedGame30_law member blocks pubV adversary layout long

/-- What an output of the extractor of `key30_verify_sound` is, for the public input `pubV` of
the byte verifier and a row `r` of `crates/ns-compress/artifacts/key30.aks` (Akita Proposition
10.44, ePrint 2026/1983, revision of 2026-11-23). For each table, each `aux`,
each digest function, each tape and each budget: when the extractor returns `out` from the
recording prover, the verifier of the tower accepts the transcript of this prover, and `out` is
a certified decommitment of each of the three commitments of the public input
(`Replay.rootCommit30 r pubV g`) to a table that has the value `Replay.rootValue30 pubV g` at the
point `Replay.rootPlace30 r pubV g`, or `out` is a solution of Module-SIS for a matrix of the
opening. The matrices of the root are `Replay.rootKey30 r pubV.sealed`, the views of the setup
prefix of the seed of `pubV`. The statement of the first wire message of the recording prover is
a function of the public input only, for each output of the adversary and each table, so the
claim has no hypothesis on the adversary, on the layout or on the setup, and `registered` is not
a hypothesis. Limits: `rootCommit30` reads only the commitment rows of a group and not its header
bytes, `rootPlace30` cuts a longer point and fills a shorter point with zeros, and
`rootValue30` is zero for a value that is not there; the claim does not state that the byte
verifier accepted, so it does not state that the public input has the shape that the byte
verifier checks (`Replay.rootPlace30_of_length` gives the point for the correct length). Lean
gives no bound on the probability of a solution of Module-SIS. The claim has no open premise. -/
theorem key30_verify_output
    {E : Type}
    [fieldE : Field E]
    [fintypeE : Fintype E]
    [decidableEqE : DecidableEq E]
    [algebraZqE : Algebra Zq E]
    [degree2E : Degree2 E]
    {Coord : Type}
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    {L B C S D total : ℕ}
    {r : Key30.Row}
    (member : r ∈ Key30.rows)
    (blocks : Blocks30 r Coord)
    (pubV : Public)
    (adversary : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)
    (apart : blocks.Apart)
    (inside : 586 < total)
    (aux : Sponge.Base L B C → Sponge.Y S C)
    (hash : Sponge.Str D → Bytes 32)
    (budget : ℕ)
    (table : Address (Key30.Wire r E) total → Option Coord → CodeSlot E)
    (tape : Checkpoint.Tape (Address (Key30.Wire r E) total) (Option Coord) (CodeSlot E) budget
      total)
    {out : outputOf (blocks.body (E := E) member pubV.sealed total)}
    (result : Checkpoint.extract (blocks.body (E := E) member pubV.sealed total)
      ((model30 (E := E) member).closedProver blocks (pubV.withSponge Duplex.empty).sealed aux
        hash (game pubV adversary))
      budget table tape = some out) :
    blocks.accepts (E := E) member pubV.sealed total
        ((Checkpoint.Structure.protocol (blocks.body (E := E) member pubV.sealed total)).final
          ((model30 (E := E) member).closedProver blocks (pubV.withSponge Duplex.empty).sealed
            aux hash (game pubV adversary)) table) ∧
      Sum.elim
        (fun certificate =>
          OpensAt 0 (fun _ => rootCommit30 r pubV) (fun _ => rootValue30 (E := E) pubV)
            (fun _ => rootPlace30 (E := E) r pubV) (rootKey30 r pubV.sealed) Key30.mass
            ((Checkpoint.Structure.protocol (blocks.body (E := E) member pubV.sealed total)).input
              ((model30 (E := E) member).closedProver blocks
                (pubV.withSponge Duplex.empty).sealed aux hash (game pubV adversary))
              table 0)
            (Checkpoint.Structure.witness (blocks.body (E := E) member pubV.sealed total)
              certificate))
        (Checkpoint.Structure.breaks (blocks.body (E := E) member pubV.sealed total)) out :=
  verifyProof_output30 member blocks pubV adversary apart inside aux hash budget table tape
    result

/-- The knowledge form of `key30_verify_sound` at the fixed seed of the public input (the form
of Akita Theorem 10.46, (210), without the uniform setup; ePrint 2026/1983, revision of
2026-11-23). With the hypotheses of `key30_verify_sound`: the probability that the verifier
accepts the bytes of the adversary and the extractor does not return a first certificate is at
most the bound of `key30_verify_sound` plus `Replay.breakChance30`, the probability in the same
experiment that the extractor returns a witness of `R_bind`. `key30_verify_output` states that
a first certificate has a certified decommitment of each commitment of the public input to a
table with the claimed value at the claimed point. Lean gives no bound on
`Replay.breakChance30`: the matrices are fixed by the seed. The open premise is `registered`. -/
theorem key30_verify_knowledge
    {E : Type}
    [fieldE : Field E]
    [fintypeE : Fintype E]
    [decidableEqE : DecidableEq E]
    [algebraZqE : Algebra Zq E]
    [degree2E : Degree2 E]
    {Coord : Type}
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    {L B C S D total : ℕ}
    {r : Key30.Row}
    (member : r ∈ Key30.rows)
    (blocks : Blocks30 r Coord)
    (pubV : Public)
    (adversary : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)
    {zMax rice : ℕ}
    (layout : pubV.layout = layout30 r zMax rice)
    {full : Array Fq}
    (terminalSetup : pubV.sealed.setupFor pubV.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pubV.sealed.setupFor (fold30 r ℓ).setupCount).isSome)
    (root : pubV.root = root30 r)
    (apart : blocks.Apart)
    (registered : Registered30 r pubV.sealed)
    (inside : 586 < total)
    (sizes : drawBytes30 ≤ C)
    (three : 3 ≤ S)
    (fits : 4128 ≤ D)
    {queries digests : ℕ}
    (bounded : adversary.Bound queries digests)
    {budget : ℕ}
    (positive : 0 < budget) :
    𝔼 table : Address (Key30.Wire r E) total → Option Coord → CodeSlot E,
        𝔼 aux : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Checkpoint.Tape (Address (Key30.Wire r E) total) (Option Coord) (CodeSlot E) budget
          total,
        (if (model30 (E := E) member).accepted blocks pubV adversary table aux hash ∧
          ¬ ∃ certificate, Checkpoint.extract (blocks.body (E := E) member pubV.sealed total)
            ((model30 (E := E) member).closedProver blocks (pubV.withSponge Duplex.empty).sealed
              aux hash (game pubV adversary))
            budget table tape = some (Sum.inl certificate) then (1 : ℝ) else 0) ≤
      ((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
          ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
            (1 / (fieldModulus : ℝ) ^ 2)) +
        ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
        (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
          Fintype.card (Bytes 32) +
        breakChance30 E total member blocks pubV adversary budget :=
  verifyProof_knowledge30 member blocks pubV adversary layout terminalSetup expanded root apart
    registered inside sizes three fits bounded positive

/-- A witness of `R_bind` from the extractor of `key30_verify_knowledge` is a solution of
Module-SIS for a view of one setup vector (Akita Section 4.3 with (35), Table 3 and Lemma
10.20). `found`: the seed of the public input expands to `2^23` elements;
`tests/AkitaSound30Run.lean` executes this expansion for the two proof vectors. Then each
matrix of the tower is a view of the setup prefix `Replay.prefix30 r pubV.sealed` of `2^23`
cells, and each output `Sum.inr broken` of the extractor gives a solution for the view of an
instance of the 54 views `Key30.views r` of the row, at the width of its matrix and the bound
of the witness of its level. `Claims.AkitaKey30.key30_instance_list` relates the views to the
18 instances of the file. The claim has no open premise. -/
theorem key30_break_solved
    {E : Type}
    [fieldE : Field E]
    [fintypeE : Fintype E]
    [decidableEqE : DecidableEq E]
    [algebraZqE : Algebra Zq E]
    [degree2E : Degree2 E]
    {Coord : Type}
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    {L B C S D total : ℕ}
    {r : Key30.Row}
    (member : r ∈ Key30.rows)
    (blocks : Blocks30 r Coord)
    (pubV : Public)
    (adversary : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)
    {zMax rice : ℕ}
    (layout : pubV.layout = layout30 r zMax rice)
    {wide : Array Fq}
    (found : Replay.Setup.expand pubV.seed (2 ^ Key30.setupVars) = some wide)
    (apart : blocks.Apart)
    (inside : 586 < total)
    (aux : Sponge.Base L B C → Sponge.Y S C)
    (hash : Sponge.Str D → Bytes 32)
    (budget : ℕ)
    (table : Address (Key30.Wire r E) total → Option Coord → CodeSlot E)
    (tape : Checkpoint.Tape (Address (Key30.Wire r E) total) (Option Coord) (CodeSlot E) budget
      total)
    {broken : _}
    (result : Checkpoint.extract (blocks.body (E := E) member pubV.sealed total)
      ((model30 (E := E) member).closedProver blocks (pubV.withSponge Duplex.empty).sealed aux
        hash (game pubV adversary))
      budget table tape = some (Sum.inr broken)) :
    Compression.Akita.Setup.Solved (Key30.views r) (prefix30 r pubV.sealed) :=
  break30_expanded member blocks pubV adversary layout found apart inside aux hash budget
    table tape result

/-- The Module-SIS term of Akita Theorem 10.46, (210), for a row `r` of
`crates/ns-compress/artifacts/key30.aks` and a uniform flat setup vector (Akita Lemma 10.20 (i),
(168), with equality). `S` is a uniform vector of `N ≥ 2^23` cells, and the tower reads it as the
setup array of `pub.withVector S`. `prover S aux` is a prover for each vector and each auxiliary
data of a finite type `Aux`. The table of the oracle and the tape of the extractor are uniform
and independent of `S`. The probability that the extractor of the tower returns a witness of
`R_bind` is the sum over the 54 views `I` of the row of `Adv_I(B_I)`: the probability that
`Setup.embedded` of `Replay.finder30` returns a solution of Module-SIS for a uniform matrix of
the view. Limits: `Replay.finder30` is a function with no running time, so Lean does not state
that a term of the sum is small; the public input is fixed before `S`; the byte verifier
`Replay.verifyProof` does not read `S`; the sum has the 54 views and not the 18 instances of the
file. The claim has no open premise. -/
theorem key30_break_uniform
    {E : Type}
    [fieldE : Field E]
    [fintypeE : Fintype E]
    [decidableEqE : DecidableEq E]
    [algebraZqE : Algebra Zq E]
    [degree2E : Degree2 E]
    {Coord : Type}
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    {total N : ℕ}
    {r : Key30.Row}
    (member : r ∈ Key30.rows)
    (blocks : Blocks30 r Coord)
    (pub : Public)
    {Aux : Type}
    [fintypeAux : Fintype Aux]
    {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (apart : blocks.Apart)
    (inside : 586 < total)
    (large : 2 ^ Key30.setupVars ≤ N)
    (prover : (Fin N → Zq) → Aux →
      RandomOracle.OracleComp (Address (Key30.Wire r E) total) (Option Coord → CodeSlot E)
        (ℕ → Key30.Wire r E))
    (budget : ℕ) :
    𝔼 S : Fin N → Zq,
        𝔼 aux : Aux × (Address (Key30.Wire r E) total → Option Coord → CodeSlot E) ×
          Checkpoint.Tape (Address (Key30.Wire r E) total) (Option Coord) (CodeSlot E) budget total,
        (if ∃ broken, Checkpoint.extract (blocks.body (E := E) member (pub.withVector S) total)
            (prover S aux.1) budget aux.2.1 aux.2.2 = some (Sum.inr broken)
          then (1 : ℝ) else 0) =
      ∑ i, 𝔼 M : Matrix (Fin ((Key30.views r).get i).rows) (Fin ((Key30.views r).get i).cols)
          (Rq ((Key30.views r).get i).degree),
        𝔼 coins : (Fin N → Zq) ×
            (Aux × (Address (Key30.Wire r E) total → Option Coord → CodeSlot E) ×
              Checkpoint.Tape (Address (Key30.Wire r E) total) (Option Coord) (CodeSlot E) budget
                total),
          if (Compression.Akita.Setup.embedded (Key30.views_fits member large)
            (finder30 (E := E) member blocks pub layout apart inside large prover budget)
            i M coins).isSome then (1 : ℝ) else 0 :=
  break30_uniform member blocks pub layout apart inside large prover budget

/-- The Module-SIS term and the term `Δ_setup` of Akita Theorem 10.46, (210), for a row `r` of
`crates/ns-compress/artifacts/key30.aks` and the page expansion of the code (`[KECCAK]`). The
flat setup vector is `Replay.paged streams` for 2048 independent uniform streams of
`count ≥ 4096` words of 64 bits, one for each page, with the exact rejection of the code, and
the streams are independent of the table of the oracle. The prover is a function of the streams,
so it reads each word. The probability that the extractor of the tower returns a witness of
`R_bind` is at most the sum over the 54 views of the row of `Adv_I(B_I)` for
`Replay.breakFinder30` plus `2048·C(count, t)·(59/2^64)^t`, `t = count − 4096 + 1`. The finder has
an index of `Replay.StreamIndex` in its coins, and it runs the prover on the streams
`Replay.streamsOf` of the vector and the index: for a uniform vector and a uniform index they have
the law of uniform streams that each keep 4096 words or more (`Replay.sum_streams`; the paragraph
"Setup" of the proof of Akita Theorem 10.45). The limits of `key30_break_uniform` apply. The claim
has no open premise. -/
theorem key30_break_paged
    {E : Type}
    [fieldE : Field E]
    [fintypeE : Fintype E]
    [decidableEqE : DecidableEq E]
    [algebraZqE : Algebra Zq E]
    [degree2E : Degree2 E]
    {Coord : Type}
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    {total count : ℕ}
    {r : Key30.Row}
    (member : r ∈ Key30.rows)
    (blocks : Blocks30 r Coord)
    (pub : Public)
    {Aux : Type}
    [fintypeAux : Fintype Aux]
    {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice)
    (apart : blocks.Apart)
    (inside : 586 < total)
    (enough : Replay.Setup.pageSize ≤ count)
    (prover : (Fin 2048 → Fin count → Word) → Aux →
      RandomOracle.OracleComp (Address (Key30.Wire r E) total) (Option Coord → CodeSlot E)
        (ℕ → Key30.Wire r E))
    (budget : ℕ) :
    𝔼 streams : Fin 2048 → Fin count → Word,
        𝔼 aux : Aux × (Address (Key30.Wire r E) total → Option Coord → CodeSlot E) ×
          Checkpoint.Tape (Address (Key30.Wire r E) total) (Option Coord) (CodeSlot E) budget total,
        (if ∃ broken, Checkpoint.extract
            (blocks.body (E := E) member (pub.withVector (paged streams)) total)
            (prover streams aux.1) budget aux.2.1 aux.2.2 = some (Sum.inr broken)
          then (1 : ℝ) else 0) ≤
      (∑ i, 𝔼 M : Matrix (Fin ((Key30.views r).get i).rows) (Fin ((Key30.views r).get i).cols)
          (Rq ((Key30.views r).get i).degree),
        𝔼 coins : (Fin (2048 * Replay.Setup.pageSize) → Zq) × (StreamIndex count 2048 ×
            (Aux × (Address (Key30.Wire r E) total → Option Coord → CodeSlot E) ×
              Checkpoint.Tape (Address (Key30.Wire r E) total) (Option Coord) (CodeSlot E) budget
                total)),
          if (Compression.Akita.Setup.embedded (Key30.views_fits member pages30_large)
            (breakFinder30 (E := E) member blocks pub layout apart inside prover budget) i M
            coins).isSome then (1 : ℝ) else 0) +
        (2048 : ℕ) * ((count.choose (count - Replay.Setup.pageSize + 1) : ℝ) *
          ((wordCount - fieldModulus : ℕ) : ℝ) ^ (count - Replay.Setup.pageSize + 1) /
          (wordCount : ℝ) ^ (count - Replay.Setup.pageSize + 1)) :=
  break30_paged member blocks pub layout apart inside enough prover budget

/-- The one inequality for the byte verifier of a row `r` of
`crates/ns-compress/artifacts/key30.aks` with the Module-SIS term, for a uniform flat setup
vector (Akita Theorem 10.46, (210), with Lemma 9.1 and Lemma 10.20 (i), (168), ePrint 2026/1983,
revision of 2026-11-23). The experiment: `flat` is a uniform vector of `N` cells, `2^23 ≤ N`. The
public input is `(pub flat).withSetup r flat`: the verifier `Replay.verifyOpen` reads its setup
from `flat`, and the commitment rows of the verifier setup are the rows of the Lean commitment
algorithm for the setup prefix of `flat` (the honest preprocessing of Lemma 9.1). The statement
`pub flat` and the adversary `adversary flat` are functions of `flat`, so the adversary reads the
setup. `pub flat` has the layout of the row and the statement shape `root30 r`, and
`adversary flat` has at most `Q` sponge queries and `Q_dig` digest queries. The table, the
function `aux`, the digest function and the tape of the extractor are uniform and independent of
`flat`. The probability of `Replay.Lost30` (the verifier accepts and the extractor returns no
first certificate, in the recording prover) is at most the bound of `key30_verify_sound` plus the
sum over the 54 views `I` of the row of `Adv_I(B_I)`: the probability that `Setup.embedded` of
`Replay.openFinder30` returns a solution of Module-SIS for a uniform matrix of the view.
`Replay.verifyOpen_output30` states what a first certificate is. Limits:
`Replay.openFinder30` is a function with no running time, and Lean has no statement on
the hardness of an instance; Lean has an executable definition of the SHAKE256 page streams and
no ideal (uniform) model of them, so the inequality is not for the one fixed seed
(`key30_verify_seed` is the link at the seed, with no probability); no result compares the rows
of the Lean commitment algorithm with the rows of the Rust preprocessing; the statement is fixed
before the sponge and the digest. -/
theorem key30_open_sound
    {E : Type}
    [fieldE : Field E]
    [fintypeE : Fintype E]
    [decidableEqE : DecidableEq E]
    [algebraZqE : Algebra Zq E]
    [degree2E : Degree2 E]
    {Coord : Type}
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    {L B C S D total N : ℕ}
    {r : Key30.Row}
    (member : r ∈ Key30.rows)
    (blocks : Blocks30 r Coord)
    (pub : (Fin N → Zq) → Public)
    (adversary : (Fin N → Zq) →
      Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)
    {zMax rice : ℕ}
    (layout : ∀ flat, (pub flat).layout = layout30 r zMax rice)
    (root : ∀ flat, (pub flat).root = root30 r)
    (apart : blocks.Apart)
    (inside : 586 < total)
    (large : 2 ^ Key30.setupVars ≤ N)
    (sizes : drawBytes30 ≤ C)
    (three : 3 ≤ S)
    (fits : 4128 ≤ D)
    {queries digests : ℕ}
    (bounded : ∀ flat, (adversary flat).Bound queries digests)
    {budget : ℕ}
    (positive : 0 < budget) :
    𝔼 flat : Fin N → Zq, 𝔼 table : Address (Key30.Wire r E) total → Option Coord → CodeSlot E,
        𝔼 aux : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Checkpoint.Tape (Address (Key30.Wire r E) total) (Option Coord) (CodeSlot E) budget
          total,
        (if Lost30 (E := E) member blocks pub adversary budget flat table aux hash tape
          then (1 : ℝ) else 0) ≤
      ((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
          ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
            (1 / (fieldModulus : ℝ) ^ 2)) +
        ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
        (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
          Fintype.card (Bytes 32) +
        ∑ i, 𝔼 M : Matrix (Fin ((Key30.views r).get i).rows) (Fin ((Key30.views r).get i).cols)
            (Rq ((Key30.views r).get i).degree),
          𝔼 coins : (Fin N → Zq) × Coins30 E Coord L B C S D total r budget,
            if (Compression.Akita.Setup.embedded (Key30.views_fits member large)
              (openFinder30 (E := E) member blocks pub adversary layout apart inside large
                budget) i M coins).isSome then (1 : ℝ) else 0 :=
  verifyOpen_uniform30 member blocks pub adversary layout root apart inside large sizes three
    fits bounded positive

/-- `key30_open_sound` for the page expansion of the code, with the term `Δ_setup` of Akita
Theorem 10.46, (210). The flat setup vector is `paged streams` for 2048 independent uniform
streams of `count ≥ 4096` words of 64 bits, one for each page, with the exact rejection of the
code. The statement and the adversary are functions of the streams, so the adversary reads each
word (the paragraph "Setup" of the proof of Akita Theorem 10.45). The probability of
`Replay.Lost30` for the statement and the adversary of the streams is at most the bound of
`key30_verify_sound`, plus the sum over the 54 views of the row of `Adv_I(B_I)` for
`Replay.openStreamsFinder30`, plus `2048·C(count, t)·(59/2^64)^t`, `t = count − 4096 + 1`. The
coins of the finder have an index of `Replay.StreamIndex`, as in `key30_break_paged`. The streams
are uniform: Lean has an executable definition of the SHAKE256 page streams and no ideal (uniform)
model of them. The other limits are those of `key30_open_sound`. -/
theorem key30_open_paged
    {E : Type}
    [fieldE : Field E]
    [fintypeE : Fintype E]
    [decidableEqE : DecidableEq E]
    [algebraZqE : Algebra Zq E]
    [degree2E : Degree2 E]
    {Coord : Type}
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    {L B C S D total count : ℕ}
    {r : Key30.Row}
    (member : r ∈ Key30.rows)
    (blocks : Blocks30 r Coord)
    (pub : (Fin 2048 → Fin count → Word) → Public)
    (adversary : (Fin 2048 → Fin count → Word) →
      Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)
    {zMax rice : ℕ}
    (layout : ∀ streams, (pub streams).layout = layout30 r zMax rice)
    (root : ∀ streams, (pub streams).root = root30 r)
    (apart : blocks.Apart)
    (inside : 586 < total)
    (enough : Replay.Setup.pageSize ≤ count)
    (sizes : drawBytes30 ≤ C)
    (three : 3 ≤ S)
    (fits : 4128 ≤ D)
    {queries digests : ℕ}
    (bounded : ∀ streams, (adversary streams).Bound queries digests)
    {budget : ℕ}
    (positive : 0 < budget) :
    𝔼 streams : Fin 2048 → Fin count → Word,
        𝔼 table : Address (Key30.Wire r E) total → Option Coord → CodeSlot E,
        𝔼 aux : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Checkpoint.Tape (Address (Key30.Wire r E) total) (Option Coord) (CodeSlot E) budget
          total,
        (if Lost30 (E := E) member blocks (fun _ => pub streams) (fun _ => adversary streams) budget
          (paged streams) table aux hash tape then (1 : ℝ) else 0) ≤
      ((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
          ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
            (1 / (fieldModulus : ℝ) ^ 2)) +
        ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
        (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
          Fintype.card (Bytes 32) +
        (∑ i, 𝔼 M : Matrix (Fin ((Key30.views r).get i).rows)
            (Fin ((Key30.views r).get i).cols) (Rq ((Key30.views r).get i).degree),
          𝔼 coins : (Fin (2048 * Replay.Setup.pageSize) → Zq) ×
              (StreamIndex count 2048 × Coins30 E Coord L B C S D total r budget),
            if (Compression.Akita.Setup.embedded (Key30.views_fits member pages30_large)
              (openStreamsFinder30 (E := E) member blocks pub adversary layout apart inside
                budget) i M coins).isSome then (1 : ℝ) else 0) +
        (2048 : ℕ) * ((count.choose (count - Replay.Setup.pageSize + 1) : ℝ) *
          ((wordCount - fieldModulus : ℕ) : ℝ) ^ (count - Replay.Setup.pageSize + 1) /
          (wordCount : ℝ) ^ (count - Replay.Setup.pageSize + 1)) :=
  verifyOpen_paged30 member blocks pub adversary layout root apart inside enough sizes three
    fits bounded positive

/-- `key30_open_sound` in the real experiment (Akita Theorem 10.46, (210), with Lemma 10.47, Lemma
9.1 and Lemma 10.20 (i), (168), ePrint 2026/1983, revision of 2026-11-23). `flat` is a uniform
vector of `N` cells, `2^23 ≤ N`; the table `fs` of the sponge and the digest function `hash` are
uniform and independent of `flat`; the public input is `(pub flat).withSetup r flat` with the
sponge of `fs` and the digest of `hash`; and the adversary `adversary flat` reads the setup and
runs with the two oracles, with at most `Q` sponge queries and `Q_dig` digest queries. The
probability that `Replay.verifyOpen` accepts the bytes of the adversary is at most the
probability of `Replay.Won30` (in the recording prover, the verifier accepts and the extractor
returns a first certificate, which is a certified decommitment: `Replay.verifyOpen_output30`),
plus the bound of `key30_verify_sound`, plus the sum over the 54 views `I` of the row of
`Adv_I(B_I)`. The limits of `key30_open_sound` apply. -/
theorem key30_open_sound_real
    {E : Type}
    [fieldE : Field E]
    [fintypeE : Fintype E]
    [decidableEqE : DecidableEq E]
    [algebraZqE : Algebra Zq E]
    [degree2E : Degree2 E]
    {Coord : Type}
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    {L B C S D total N : ℕ}
    {r : Key30.Row}
    (member : r ∈ Key30.rows)
    (blocks : Blocks30 r Coord)
    (pub : (Fin N → Zq) → Public)
    (adversary : (Fin N → Zq) →
      Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)
    {zMax rice : ℕ}
    (layout : ∀ flat, (pub flat).layout = layout30 r zMax rice)
    (root : ∀ flat, (pub flat).root = root30 r)
    (apart : blocks.Apart)
    (inside : 586 < total)
    (large : 2 ^ Key30.setupVars ≤ N)
    (sizes : drawBytes30 ≤ C)
    (three : 3 ≤ S)
    (fits : 4128 ≤ D)
    {queries digests : ℕ}
    (bounded : ∀ flat, (adversary flat).Bound queries digests)
    {budget : ℕ}
    (positive : 0 < budget) :
    𝔼 flat : Fin N → Zq, 𝔼 fs : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        (if verifyOpen (((pub flat).withSetup r flat).withOracles fs hash)
          ((adversary flat).eval fs hash) = .verdict .accept then (1 : ℝ) else 0) ≤
      (𝔼 flat : Fin N → Zq, 𝔼 table : Address (Key30.Wire r E) total → Option Coord → CodeSlot E,
        𝔼 aux : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Checkpoint.Tape (Address (Key30.Wire r E) total) (Option Coord) (CodeSlot E) budget
          total,
        (if Won30 (E := E) member blocks pub adversary budget flat table aux hash tape
          then (1 : ℝ) else 0)) +
        (((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
            ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
              (1 / (fieldModulus : ℝ) ^ 2)) +
          ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
          (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
            Fintype.card (Bytes 32)) +
        ∑ i, 𝔼 M : Matrix (Fin ((Key30.views r).get i).rows) (Fin ((Key30.views r).get i).cols)
            (Rq ((Key30.views r).get i).degree),
          𝔼 coins : (Fin N → Zq) × Coins30 E Coord L B C S D total r budget,
            if (Compression.Akita.Setup.embedded (Key30.views_fits member large)
              (openFinder30 (E := E) member blocks pub adversary layout apart inside large
                budget) i M coins).isSome then (1 : ℝ) else 0 :=
  verifyOpen_uniform30_real member blocks pub adversary layout root apart inside large sizes
    three fits bounded positive

/-- `key30_open_paged` in the real experiment, with the term `Δ_setup` of Akita Theorem 10.46,
(210). The flat setup vector is `paged streams` for 2048 independent uniform streams of
`count ≥ 4096` words of 64 bits, one for each page, with the exact rejection of the code; the
table of the sponge and the digest function are uniform and independent of the streams; the
statement and the adversary are functions of the streams, so the adversary reads each word, and the
adversary runs with the two oracles. The probability that `Replay.verifyOpen` accepts the bytes of
the adversary is at most the probability of `Replay.Won30` at `paged streams`, plus the bound of
`key30_verify_sound`, plus the sum over the 54 views of the row of `Adv_I(B_I)` for
`Replay.openStreamsFinder30`, plus `2048·C(count, t)·(59/2^64)^t`, `t = count − 4096 + 1`. The
streams are uniform: Lean has an executable definition of the SHAKE256 page streams and no ideal
(uniform) model of them. The other limits are those of `key30_open_sound`. -/
theorem key30_open_paged_real
    {E : Type}
    [fieldE : Field E]
    [fintypeE : Fintype E]
    [decidableEqE : DecidableEq E]
    [algebraZqE : Algebra Zq E]
    [degree2E : Degree2 E]
    {Coord : Type}
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    {L B C S D total count : ℕ}
    {r : Key30.Row}
    (member : r ∈ Key30.rows)
    (blocks : Blocks30 r Coord)
    (pub : (Fin 2048 → Fin count → Word) → Public)
    (adversary : (Fin 2048 → Fin count → Word) →
      Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)
    {zMax rice : ℕ}
    (layout : ∀ streams, (pub streams).layout = layout30 r zMax rice)
    (root : ∀ streams, (pub streams).root = root30 r)
    (apart : blocks.Apart)
    (inside : 586 < total)
    (enough : Replay.Setup.pageSize ≤ count)
    (sizes : drawBytes30 ≤ C)
    (three : 3 ≤ S)
    (fits : 4128 ≤ D)
    {queries digests : ℕ}
    (bounded : ∀ streams, (adversary streams).Bound queries digests)
    {budget : ℕ}
    (positive : 0 < budget) :
    𝔼 streams : Fin 2048 → Fin count → Word, 𝔼 fs : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        (if verifyOpen (((pub streams).withSetup r (paged streams)).withOracles fs hash)
          ((adversary streams).eval fs hash) = .verdict .accept then (1 : ℝ) else 0) ≤
      (𝔼 streams : Fin 2048 → Fin count → Word,
        𝔼 table : Address (Key30.Wire r E) total → Option Coord → CodeSlot E,
        𝔼 aux : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Checkpoint.Tape (Address (Key30.Wire r E) total) (Option Coord) (CodeSlot E) budget
          total,
        (if Won30 (E := E) member blocks (fun _ => pub streams) (fun _ => adversary streams) budget
          (paged streams) table aux hash tape then (1 : ℝ) else 0)) +
        (((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
            ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
              (1 / (fieldModulus : ℝ) ^ 2)) +
          ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
          (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
            Fintype.card (Bytes 32)) +
        (∑ i, 𝔼 M : Matrix (Fin ((Key30.views r).get i).rows)
            (Fin ((Key30.views r).get i).cols) (Rq ((Key30.views r).get i).degree),
          𝔼 coins : (Fin (2048 * Replay.Setup.pageSize) → Zq) ×
              (StreamIndex count 2048 × Coins30 E Coord L B C S D total r budget),
            if (Compression.Akita.Setup.embedded (Key30.views_fits member pages30_large)
              (openStreamsFinder30 (E := E) member blocks pub adversary layout apart inside
                budget) i M coins).isSome then (1 : ℝ) else 0) +
        (2048 : ℕ) * ((count.choose (count - Replay.Setup.pageSize + 1) : ℝ) *
          ((wordCount - fieldModulus : ℕ) : ℝ) ^ (count - Replay.Setup.pageSize + 1) /
          (wordCount : ℝ) ^ (count - Replay.Setup.pageSize + 1)) :=
  verifyOpen_paged30_real member blocks pub adversary layout root apart inside enough sizes
    three fits bounded positive

/-- The link of the byte verifier to the seed, for a row `r` of
`crates/ns-compress/artifacts/key30.aks` (Akita Section 4.3 with (36) and Lemma 9.1, ePrint
2026/1983, revision of 2026-11-23; Akita revision `d50f700`, `akita-types/src/proof/setup.rs`):
`Replay.verifyProof`, which reads its setup from the seed, is `Replay.verifyOpen` for the public
input with the expansion `wide` of the seed as its setup array, for each proof. The replay reads
the setup only at the counts of the layout, which are whole pages and at most 2048 pages.
`found`: `Replay.Setup.expand` gives the `2^23` elements for the seed. This is a fact of the seed
with no theorem: only the executed run `tests/AkitaSound30Run.lean` executes it, for the seed of
the two proof vectors. `Replay.Setup.page` gives no page when more than 64 of the first 4160
words of the page are `q` or more, and the code reads on: for such a seed `found` is false, and
when the page is one of the first 512 pages, which the verifier reads, the Lean verifier rejects
each proof. The statement has no probability. -/
theorem key30_verify_expanded
    {r : Key30.Row}
    (member : r ∈ Key30.rows)
    (pubV : Public)
    {zMax rice : ℕ}
    (layout : pubV.layout = layout30 r zMax rice)
    {wide : Array Fq}
    (found : Replay.Setup.expand pubV.seed (2 ^ Key30.setupVars) = some wide)
    (proof : ByteArray) :
    verifyProof pubV proof = verifyOpen (pubV.withArray wide) proof :=
  verifyProof_expanded30 member pubV layout found proof

/-- The verifier of the experiment of `key30_open_paged` at the SHAKE256 page streams of the seed
is the byte verifier, for a row `r` of `crates/ns-compress/artifacts/key30.aks` (Akita Lemma 9.1
and Theorem 10.46, ePrint 2026/1983, revision of 2026-11-23): `Replay.verifyOpen` for the public
input `pubV.withSetup r (Replay.seedFlat30 pubV.seed)`, with the sponge of `fs` and the digest of
`hash`, is `Replay.verifyProof` for `pubV` with them. `Replay.seedFlat30 pubV.seed` is the flat
vector `Replay.paged` of the first 4160 words of the SHAKE256 stream of each of the 2048 pages
of the seed. `registered`, `size`, `canonical`: the setup rows of `pubV` are 32 canonical words,
and their payload is the Lean commitment of the setup prefix of the seed (the premise of Akita
Lemma 9.1). The proof needs `size` and `canonical` because `Registered30` is an equality of
payloads and the verifier reads the rows as raw words (`Replay.setupRows_iff30`). They are facts
of the rows of `key30.vk` with no theorem; `tests/AkitaSound30Run.lean` executes them for the
two proof vectors. The limits of `key30_verify_expanded` apply (`found`, and a page with more
than 64 rejected words). The statement has no probability: the streams of one seed are fixed
words, and they are uniform only by `[KECCAK]`. -/
theorem key30_verify_seed
    {L B C S D : ℕ}
    {r : Key30.Row}
    (member : r ∈ Key30.rows)
    (pubV : Public)
    {zMax rice : ℕ}
    (layout : pubV.layout = layout30 r zMax rice)
    {wide : Array Fq}
    (found : Replay.Setup.expand pubV.seed (2 ^ Key30.setupVars) = some wide)
    (registered : Registered30 r pubV.sealed)
    (size : pubV.setupRows.size = 32)
    (canonical : ∀ a ∈ pubV.setupRows, a.word.toNat < fieldModulus)
    (fs : Sponge.Base L B C → Sponge.Y S C)
    (hash : Sponge.Str D → Bytes 32)
    (proof : ByteArray) :
    verifyOpen ((pubV.withSetup r (seedFlat30 pubV.seed)).withOracles fs hash) proof =
      verifyProof (pubV.withOracles fs hash) proof :=
  verifyProof_seed30 member pubV layout found registered size canonical fs hash proof

/-- The event `Replay.Lost30` of `key30_open_paged` at the SHAKE256 page streams of the seed is an
event of the byte verifier, for a row `r` of `crates/ns-compress/artifacts/key30.aks` (Akita
Theorem 10.46 and Lemma 10.47, ePrint 2026/1983, revision of 2026-11-23). For the fixed public
input `pubV` and the fixed adversary, `Replay.Lost30` at `Replay.seedFlat30 pubV.seed` holds
exactly when `Replay.verifyProof` accepts the bytes of the adversary for `pubV`, with the table
`seen` of the sponge of the recording prover and the digest function `hash`, and the extractor
of `Key30.Tower.body` returns no first certificate. The recording prover and the extractor are
those of the public input `pubV.withArray wide`, with the expansion `wide` of the seed as its
setup array, not those of `pubV` in `key30_verify_sound`: no claim joins the two. The hypotheses
and the limits are those of `key30_verify_seed`. The statement has no probability: the streams
of one seed are fixed words, and they are uniform only by `[KECCAK]`. -/
theorem key30_lost_seed
    {E : Type}
    [fieldE : Field E]
    [fintypeE : Fintype E]
    [decidableEqE : DecidableEq E]
    [algebraZqE : Algebra Zq E]
    [degree2E : Degree2 E]
    {Coord : Type}
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    {L B C S D total : ℕ}
    {r : Key30.Row}
    (member : r ∈ Key30.rows)
    (blocks : Blocks30 r Coord)
    (pubV : Public)
    (adversary : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)
    {zMax rice : ℕ}
    (layout : pubV.layout = layout30 r zMax rice)
    {wide : Array Fq}
    (found : Replay.Setup.expand pubV.seed (2 ^ Key30.setupVars) = some wide)
    (registered : Registered30 r pubV.sealed)
    (size : pubV.setupRows.size = 32)
    (canonical : ∀ a ∈ pubV.setupRows, a.word.toNat < fieldModulus)
    (budget : ℕ)
    (table : Address (Key30.Wire r E) total → Option Coord → CodeSlot E)
    (aux : Sponge.Base L B C → Sponge.Y S C)
    (hash : Sponge.Str D → Bytes 32)
    (tape : Checkpoint.Tape (Address (Key30.Wire r E) total) (Option Coord) (CodeSlot E) budget
      total) :
    Lost30 (E := E) member blocks (fun _ => pubV) (fun _ => adversary) budget
        (seedFlat30 pubV.seed) table aux hash tape ↔
      verifyProof
          (pubV.withOracles ((model30 (E := E) member).seen blocks (pubV.withArray wide) adversary
            table aux hash) hash)
          (adversary.eval ((model30 (E := E) member).seen blocks (pubV.withArray wide) adversary
            table aux hash) hash) = .verdict .accept ∧
        ¬ ∃ certificate,
          Checkpoint.extract (blocks.body (E := E) member (pubV.withArray wide) total)
            ((model30 (E := E) member).closedProver blocks
              ((pubV.withArray wide).withSponge Duplex.empty) aux hash
              (openGame (pubV.withArray wide) adversary))
            budget table tape = some (Sum.inl certificate) :=
  lost30_seed member blocks pubV adversary layout found registered size canonical budget table
    aux hash tape

end NightstreamFPrime.Claims.AkitaSound30
