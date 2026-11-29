import NightstreamFPrime.Spec.Compression.Akita.Replay.Sound20

/-! # Claims: the soundness bound of the byte verifier for `key20.aks`

The bound of the extraction for the Lean byte verifier `Spec.Compression.Akita.Replay.verifyProof`
under the schedule file `crates/ns-compress/artifacts/key20.aks` of the test key of `2^9` blocks,
with no hypothesis about the prover (Akita, ePrint 2026/1983, revision of 2026-11-23, Theorem
10.17, Lemma 10.47 with (213) and Section 10.3; `SPEC.md` Algorithm 10 and section 9;
`SECURITY_MODEL.md` adversary 6 and trust item 7; `decisions/akita-compression.md`).

- Experiment: the sponge is a uniform table `fs : Sponge.Base L B C → Sponge.Y S C`. A key is a
  list of at most `L` events (absorbs of at most `B` bytes, squeezes of at most `C` bytes) whose
  first event is not a squeeze. One query of a key gives the answers of each squeeze after the
  key (at most `S` squeezes of at most `C` bytes). A sponge query outside these bounds gets bytes
  `0xFF` (`Spec.Compression.Akita.Replay.Sponge.answerOf`). The digest is a uniform table
  `hash : Sponge.Str D → Bytes 32`, and a digest input of more than `D` bytes gets the empty
  string (`Spec.Compression.Akita.Replay.digestOf`). The adversary is a
  `Spec.Compression.Akita.Digest.Run` with at most `Q` sponge queries and `Q_dig` digest queries
  that gives the proof bytes. An adversary outside the bounds `L`, `B`, `C`, `S`, `D` is outside
  the claims.
- Scope: `key20.aks` only. No claim of this file is for `key30.aks`, the file of the shipped key.
  The verifier is the Lean verifier, not the verifier of the pinned Akita code
  (`SECURITY_MODEL.md`, trust item 7).
- The bound is for the event that the verifier accepts and the extractor returns no output. What
  an output of the extractor is, is the subject of `Claims.AkitaKey20`
  (`Claims.AkitaKey20.key20_opening_sound`). No claim of this file bounds the probability that the
  verifier accepts and the extractor returns an output, so the bound has no Module-SIS term and
  is not the knowledge error of Akita Theorem 10.46.
- Assumptions: `[KECCAK]`. `Spec.Compression.Akita.Key20.Kept` is the count of the filters of
  the challenge families (`Claims.AkitaKey20.key20_kept`).
- Guard against a vacuous statement: `Spec.Compression.Akita.Replay.sound20_guard`,
  `Spec.Compression.Akita.Replay.sealed_setupFor`, and the executed run
  `tests/AkitaSound20Run.lean` (the honest run needs `L ≥ 1940`, `B ≥ 22144`, `C ≥ 5608`,
  `S ≥ 3`, `D ≥ 4128`). -/

namespace NightstreamFPrime.Claims.AkitaSound20

open scoped BigOperators
open NightstreamFPrime.Spec
open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address)
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.Compression.Akita.Replay
attribute [local instance low] Classical.propDecidable

/-- The soundness bound of the Lean byte verifier `Replay.verifyProof` for
`crates/ns-compress/artifacts/key20.aks` with no hypothesis about the prover (Akita Theorem 10.17
and Lemma 10.47 with (213), ePrint 2026/1983, revision of 2026-11-23). It does not cover
`key30.aks`. For a public input of `layout20` with the statement shape `root20`, the two setup
facts of the seed (`Replay.sealed_setupFor`), and each adversary with at most `Q = queries`
queries to the sponge and `Q_dig = digests` queries to the digest oracle: the probability that
the verifier accepts the bytes of the adversary and the extractor of the tower of 473 stages
returns no output is at most
`(Q + 474)·(317479/(1024·|E|) + 135/q²) + (Q + 474)·142/budget +
(C(Q_dig + 2, 2) + 2·(Q + 473)·(Q_dig + 2))/256^32`.
`Q + 473` counts the queries of the adversary and of the verifier, as in Akita Lemma 10.47. The
first term is the extraction error of the 473 stages, the second term is the loss of the
extractor with `budget` attempts, and the third term is the bound of a collision or a guess of
the 32-byte digests of the two last blocks (the verifier has 2 digest queries, and one sponge
query names at most 2 digests). The bounds `L` and `B` are in no number of the bound.
The event is in the recording prover: `table` is the uniform table of the model on the keys of
the stage inputs, `aux` gives the other bytes of the sponge, `accepted20` says that
`Replay.verifyProof` accepts with the sponge table `seen20` that the adversary sees, and the
extractor is `Checkpoint.extract` with the prover `closedProver20`. `key20_verify_law` shows that
`accepted20` has the probability of the experiment with a uniform sponge. Hypotheses on the
model: injective maps from the fold blocks to the coordinates of an answer and 22 more
coordinates, more than 472 stages, the count `Key20.Kept` of the filters
(`Claims.AkitaKey20.key20_kept`), squeezes of 5608 bytes (`drawBytes20`), 3 squeezes after an
absorb, and digest inputs of 4128 bytes. The honest run is in these sizes with `L ≥ 1940` and
`B ≥ 22144` (`tests/AkitaSound20Run.lean`, executed). The claim gives no bound on the event that
the verifier accepts and the extractor returns an output: each such output is a decommitment or
a solution of Module-SIS (`Claims.AkitaKey20.key20_opening_sound`), and Lean gives no bound on
the probability of a solution. -/
theorem key20_verify_sound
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
    (block : Key20.root.Block → Coord)
    (block₁ : Fin Key20.level₁.shape.blocks → Coord)
    (block₂ : Fin Key20.level₂.shape.blocks → Coord)
    (block₃ : Fin Key20.level₃.shape.blocks → Coord)
    (block₄ : Fin Key20.level₄.shape.blocks → Coord)
    (block₅ : Fin Key20.level₅.shape.blocks → Coord)
    (blockL : Fin Key20.terminal.blocks → Coord)
    (pubV : Public)
    (adversary : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)
    [nonemptyCoord : Nonempty Coord]
    {zMax rice : ℕ}
    (layout : pubV.layout = layout20 zMax rice)
    {full : Array Fq}
    (terminalSetup : pubV.sealed.setupFor pubV.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 6, (pubV.sealed.setupFor (fold20 ℓ).setupCount).isSome)
    (root : pubV.root = root20)
    (injective : Function.Injective block)
    (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂)
    (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄)
    (injective₅ : Function.Injective block₅)
    (injectiveL : Function.Injective blockL)
    (slots : 22 ≤ Fintype.card Coord)
    (inside : 472 < total)
    (kept : Key20.Kept)
    (sizes : drawBytes20 ≤ C)
    (three : 3 ≤ S)
    (fits : 4128 ≤ D)
    {queries digests : ℕ}
    (bounded : adversary.Bound queries digests)
    {budget : ℕ}
    (positive : 0 < budget) :
    𝔼 table : Address (Key20.Wire E) total → Option Coord → CodeSlot E,
        𝔼 aux : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Checkpoint.Tape (Address (Key20.Wire E) total) (Option Coord) (CodeSlot E) budget
          (tower20 (E := E) pubV.sealed block block₁ block₂ block₃ block₄ block₅ blockL total
            472).body.protocol.stages,
        (if accepted20 block block₁ block₂ block₃ block₄ block₅ blockL pubV adversary table aux
            hash ∧
          Checkpoint.extract
            (tower20 (E := E) pubV.sealed block block₁ block₂ block₃ block₄ block₅ blockL total
              472).body
            (closedProver20 block block₁ block₂ block₃ block₄ block₅ blockL
              (pubV.withSponge Duplex.empty).sealed aux hash (game20 pubV adversary))
            budget table tape = none then (1 : ℝ) else 0) ≤
      ((queries + 473 : ℕ) + 1) *
          (317479 / (1024 * Fintype.card E) + 135 * (1 / (fieldModulus : ℝ) ^ 2)) +
        ((queries + 473 : ℕ) + 1) * (142 : ℕ) / budget +
        (((digests + 2).choose 2 + 2 * (queries + 473) * (digests + 2) : ℕ) : ℝ) /
          Fintype.card (Bytes 32) :=
  @NightstreamFPrime.Spec.Compression.Akita.Replay.verifyProof_sound20 E fieldE fintypeE
    decidableEqE algebraZqE degree2E Coord fintypeCoord decidableEqCoord L B C S D total block
    block₁ block₂ block₃ block₄ block₅ blockL pubV adversary nonemptyCoord zMax rice layout full
    terminalSetup expanded root injective injective₁ injective₂ injective₃ injective₄ injective₅
    injectiveL slots inside kept sizes three fits queries digests bounded budget positive

/-- `key20_verify_sound` for the experiment with a uniform table of the sponge and a uniform
digest function, for `crates/ns-compress/artifacts/key20.aks` only (Akita Lemma 10.47, ePrint
2026/1983, revision of 2026-11-23). The probability that `Replay.verifyProof`, with the sponge
`fs` and the digest function `hash`, accepts the bytes that the adversary gives with these two
oracles is at most the sum of two numbers. The first is the probability, in the recording
prover, that the verifier accepts and the extractor returns an output. The second is the bound
of `key20_verify_sound`:
`(Q + 474)·(317479/(1024·|E|) + 135/q²) + (Q + 474)·142/budget +
(C(Q_dig + 2, 2) + 2·(Q + 473)·(Q_dig + 2))/256^32`, with `Q = queries` and `Q_dig = digests`.
Lean gives no bound on the first number: an output of the extractor is a decommitment or a
solution of Module-SIS (`Claims.AkitaKey20.key20_opening_sound`). The experiment is finite: a
sponge query outside the bounds `L`, `B`, `C`, `S` gets bytes `0xFF`, a digest input of more than
`D` bytes gets the empty string, and an adversary with such a query is outside the claim. -/
theorem key20_verify_sound_real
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
    (block : Key20.root.Block → Coord)
    (block₁ : Fin Key20.level₁.shape.blocks → Coord)
    (block₂ : Fin Key20.level₂.shape.blocks → Coord)
    (block₃ : Fin Key20.level₃.shape.blocks → Coord)
    (block₄ : Fin Key20.level₄.shape.blocks → Coord)
    (block₅ : Fin Key20.level₅.shape.blocks → Coord)
    (blockL : Fin Key20.terminal.blocks → Coord)
    (pubV : Public)
    (adversary : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)
    [nonemptyCoord : Nonempty Coord]
    {zMax rice : ℕ}
    (layout : pubV.layout = layout20 zMax rice)
    {full : Array Fq}
    (terminalSetup : pubV.sealed.setupFor pubV.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 6, (pubV.sealed.setupFor (fold20 ℓ).setupCount).isSome)
    (root : pubV.root = root20)
    (injective : Function.Injective block)
    (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂)
    (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄)
    (injective₅ : Function.Injective block₅)
    (injectiveL : Function.Injective blockL)
    (slots : 22 ≤ Fintype.card Coord)
    (inside : 472 < total)
    (kept : Key20.Kept)
    (sizes : drawBytes20 ≤ C)
    (three : 3 ≤ S)
    (fits : 4128 ≤ D)
    {queries digests : ℕ}
    (bounded : adversary.Bound queries digests)
    {budget : ℕ}
    (positive : 0 < budget) :
    𝔼 fs : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        (if verifyProof (pubV.withOracles fs hash) (adversary.eval fs hash) = .verdict .accept
          then (1 : ℝ) else 0) ≤
      (𝔼 table : Address (Key20.Wire E) total → Option Coord → CodeSlot E,
        𝔼 aux : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Checkpoint.Tape (Address (Key20.Wire E) total) (Option Coord) (CodeSlot E) budget
          (tower20 (E := E) pubV.sealed block block₁ block₂ block₃ block₄ block₅ blockL total
            472).body.protocol.stages,
        (if accepted20 block block₁ block₂ block₃ block₄ block₅ blockL pubV adversary table aux
            hash ∧
          Checkpoint.extract
            (tower20 (E := E) pubV.sealed block block₁ block₂ block₃ block₄ block₅ blockL total
              472).body
            (closedProver20 block block₁ block₂ block₃ block₄ block₅ blockL
              (pubV.withSponge Duplex.empty).sealed aux hash (game20 pubV adversary))
            budget table tape ≠ none then (1 : ℝ) else 0)) +
        (((queries + 473 : ℕ) + 1) *
            (317479 / (1024 * Fintype.card E) + 135 * (1 / (fieldModulus : ℝ) ^ 2)) +
          ((queries + 473 : ℕ) + 1) * (142 : ℕ) / budget +
          (((digests + 2).choose 2 + 2 * (queries + 473) * (digests + 2) : ℕ) : ℝ) /
            Fintype.card (Bytes 32)) :=
  @NightstreamFPrime.Spec.Compression.Akita.Replay.verifyProof_sound20_real E fieldE fintypeE
    decidableEqE algebraZqE degree2E Coord fintypeCoord decidableEqCoord L B C S D total block
    block₁ block₂ block₃ block₄ block₅ blockL pubV adversary nonemptyCoord zMax rice layout full
    terminalSetup expanded root injective injective₁ injective₂ injective₃ injective₄ injective₅
    injectiveL slots inside kept sizes three fits queries digests bounded budget positive

/-- The simulation of `key20_verify_sound` is exact (Akita Lemma 10.47, the paragraph
"Simulation", ePrint 2026/1983, revision of 2026-11-23): for a public input of `layout20` and 472
stages or more, the verifier accepts the bytes of the adversary in the recording prover (uniform
`table`, uniform `aux`, uniform digest function) with the same probability as in the experiment
with a uniform table `fs` of the sponge and a uniform digest function. The claim has no
hypothesis on the adversary, on the statement shape or on the setup. -/
theorem key20_verify_law
    {E : Type}
    [fieldE : Field E]
    [fintypeE : Fintype E]
    [algebraZqE : Algebra Zq E]
    [degree2E : Degree2 E]
    {Coord : Type}
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    {L B C S D total : ℕ}
    (block : Key20.root.Block → Coord)
    (block₁ : Fin Key20.level₁.shape.blocks → Coord)
    (block₂ : Fin Key20.level₂.shape.blocks → Coord)
    (block₃ : Fin Key20.level₃.shape.blocks → Coord)
    (block₄ : Fin Key20.level₄.shape.blocks → Coord)
    (block₅ : Fin Key20.level₅.shape.blocks → Coord)
    (blockL : Fin Key20.terminal.blocks → Coord)
    (pubV : Public)
    (adversary : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)
    {zMax rice : ℕ}
    (layout : pubV.layout = layout20 zMax rice)
    (long : 472 ≤ total) :
    𝔼 table : Address (Key20.Wire E) total → Option Coord → CodeSlot E,
        𝔼 aux : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        (if accepted20 block block₁ block₂ block₃ block₄ block₅ blockL pubV adversary table aux
          hash then (1 : ℝ) else 0) =
      𝔼 fs : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        (if verifyProof (pubV.withOracles fs hash) (adversary.eval fs hash) = .verdict .accept
          then (1 : ℝ) else 0) :=
  @NightstreamFPrime.Spec.Compression.Akita.Replay.closedGame20_law E fieldE fintypeE algebraZqE
    degree2E Coord fintypeCoord decidableEqCoord L B C S D total block block₁ block₂ block₃ block₄
    block₅ blockL pubV adversary zMax rice layout long

end NightstreamFPrime.Claims.AkitaSound20
