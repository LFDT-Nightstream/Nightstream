import NightstreamFPrime.Spec.Compression.Akita.Replay.Output30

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
  the claims. The public input is fixed before the oracles.
- Scope: the verifier is the Lean verifier, not the verifier of the pinned Akita code
  (`SECURITY_MODEL.md`, trust item 7).
- The bound is for the event that the verifier accepts and the extractor returns no output.
  `key30_verify_output` states what an output of the extractor is for the public input of the
  byte verifier: a certified decommitment of each commitment of the public input, or a solution
  of Module-SIS. No claim of this file bounds the probability that the verifier accepts and the
  extractor returns an output, so the bound has no Module-SIS term and is not the knowledge
  error of Akita Theorem 10.46. The bound has no term for the three commitment digests.
- Assumptions: `[KECCAK]`. Two premises are open: `Spec.Compression.Akita.Key20.Kept`, the count
  of the filters of the challenge families (Akita Table 12), and
  `Spec.Compression.Akita.Replay.Registered30`, the premise "correct preprocessing" of Akita
  Lemma 9.1: the rows `Public.setupRows` of the verification key are the Lean commitment of the
  setup prefix.
- Guard against a vacuous statement: `Spec.Compression.Akita.Replay.sound30_guard`, and the
  executed run `tests/AkitaSound30Run.lean` on the two proof vectors of `key30.aks` (each honest
  run has 587 stage bases and needs `L ≥ 2404`, `B ≥ 22208`, `C ≥ 8256`, `S ≥ 3`, `D ≥ 4128`). The
  run does not check `Registered30`. -/

namespace NightstreamFPrime.Claims.AkitaSound30

open scoped BigOperators
open NightstreamFPrime.Spec
open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address OpensAt)
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.Compression.Akita.Replay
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
uniform sponge. Open premises: `registered`, the premise of Akita Lemma 9.1 that the rows
`Public.setupRows` of the verification key are the commitment of the Lean algorithm to the setup
prefix, and `kept`, the count of the filters (Akita Table 12). Hypotheses on the model: block
maps into the coordinates of an answer that are injective, with 28 coordinates or more
(`apart`), more than 586 stages, squeezes of 8256 bytes (`drawBytes30`), 3 squeezes after an
absorb, and digest inputs of 4128 bytes. The claim gives no bound on the event that the verifier
accepts and the extractor returns an output: each such output is a decommitment or a solution of
Module-SIS (`Claims.AkitaKey30.key30_opening_sound`), and Lean gives no bound on the probability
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
    (kept : Key20.Kept)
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
              aux hash (game20 pubV adversary))
            budget table tape = none then (1 : ℝ) else 0) ≤
      ((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
          ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
            (1 / (fieldModulus : ℝ) ^ 2)) +
        ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
        (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
          Fintype.card (Bytes 32) :=
  verifyProof_sound30 member blocks pubV adversary layout terminalSetup expanded root apart
    registered inside kept sizes three fits bounded positive

/-- `key30_verify_sound` for the experiment with a uniform table of the sponge and a uniform
digest function, for a row of `crates/ns-compress/artifacts/key30.aks` (Akita Lemma 10.47, ePrint
2026/1983, revision of 2026-11-23). The probability that `Replay.verifyProof`, with the sponge
`fs` and the digest function `hash`, accepts the bytes that the adversary gives with these two
oracles is at most the sum of two numbers. The first is the probability, in the recording
prover, that the verifier accepts and the extractor returns an output. The second is the bound
of `key30_verify_sound`. Lean gives no bound on the first number: an output of the extractor is a
decommitment or a solution of Module-SIS (`Claims.AkitaKey30.key30_opening_sound`). The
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
    (kept : Key20.Kept)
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
              aux hash (game20 pubV adversary))
            budget table tape ≠ none then (1 : ℝ) else 0)) +
        (((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
          ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
            (1 / (fieldModulus : ℝ) ^ 2)) +
        ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
        (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
          Fintype.card (Bytes 32)) :=
  verifyProof_sound30_real member blocks pubV adversary layout terminalSetup expanded root apart
    registered inside kept sizes three fits bounded positive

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
gives no bound on the probability of a solution of Module-SIS. The open premise is `kept`. -/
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
    (kept : Key20.Kept)
    (aux : Sponge.Base L B C → Sponge.Y S C)
    (hash : Sponge.Str D → Bytes 32)
    (budget : ℕ)
    (table : Address (Key30.Wire r E) total → Option Coord → CodeSlot E)
    (tape : Checkpoint.Tape (Address (Key30.Wire r E) total) (Option Coord) (CodeSlot E) budget
      total)
    {out : outputOf (blocks.body (E := E) member pubV.sealed total)}
    (result : Checkpoint.extract (blocks.body (E := E) member pubV.sealed total)
      ((model30 (E := E) member).closedProver blocks (pubV.withSponge Duplex.empty).sealed aux
        hash (game20 pubV adversary))
      budget table tape = some out) :
    blocks.accepts (E := E) member pubV.sealed total
        ((Checkpoint.Structure.protocol (blocks.body (E := E) member pubV.sealed total)).final
          ((model30 (E := E) member).closedProver blocks (pubV.withSponge Duplex.empty).sealed
            aux hash (game20 pubV adversary)) table) ∧
      Sum.elim
        (fun certificate =>
          OpensAt 0 (fun _ => rootCommit30 r pubV) (fun _ => rootValue30 (E := E) pubV)
            (fun _ => rootPlace30 (E := E) r pubV) (rootKey30 r pubV.sealed) Key30.mass
            ((Checkpoint.Structure.protocol (blocks.body (E := E) member pubV.sealed total)).input
              ((model30 (E := E) member).closedProver blocks
                (pubV.withSponge Duplex.empty).sealed aux hash (game20 pubV adversary))
              table 0)
            (Checkpoint.Structure.witness (blocks.body (E := E) member pubV.sealed total)
              certificate))
        (Checkpoint.Structure.breaks (blocks.body (E := E) member pubV.sealed total)) out :=
  verifyProof_output30 member blocks pubV adversary apart inside kept aux hash budget table tape
    result

end NightstreamFPrime.Claims.AkitaSound30
