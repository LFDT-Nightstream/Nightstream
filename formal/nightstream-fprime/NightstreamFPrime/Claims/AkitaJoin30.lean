import NightstreamFPrime.Export.BoundedDepth.FinalKey30Rows

/-! # Claims: the join of the byte verifier to the final verifier for `key30.aks`

The join of the Lean byte verifier of the Akita opening with the final verifier, for each of the
two rows of the schedule file `crates/ns-compress/artifacts/key30.aks` of the shipped key of
`2^19` blocks (Akita, ePrint 2026/1983, revision of 2026-11-23, Section 9 with Lemma 9.1, Theorem
10.17 in the form (161), Lemma 10.20 (i) with (168), Lemma 10.47 with (213), and Section 10.3;
`SPEC.md` Algorithm 10 and section 9; `SECURITY_MODEL.md` adversary 6 and trust item 7). The
claims of the byte verifier are in `Claims.AkitaSound30`, and the claims of the final verifier
are in `Claims.AkitaKey30`.

- `key30_final_bytes_presents` is pointwise: it is for one transcript and one proof, and it has
  no probability. It is for the replay `Spec.Compression.Akita.Replay.runProof`, not for the
  verifier `Spec.Compression.Akita.Replay.verifyProof`: Lean does not prove that the public input
  `Spec.Compression.Akita.Replay.pubOf30` passes the checks `Public.shaped` of the statement.
- `key30_final_bytes_sound_real`, `key30_final_bytes_knowledge_real` and
  `key30_final_bytes_uniform_real` bound the real experiment: a uniform table of the final
  verifier, a uniform table of the Keccak sponge and a uniform digest function. Their byte
  verifier is `Spec.Compression.Akita.Replay.verifyOpen`, which reads the setup array of the
  public input, not `verifyProof`, which reads the seed. `Claims.AkitaSeed30` has the bound for
  uniform page streams that the adversary reads, and the link to the seed.
- The adversary of the bounds is sequential. First the oracle algorithm `prefixer` makes at most
  `Q_T` queries to the table of the final verifier at the stages before the batching root and
  gives a transcript. Then, for the prefix `p` of this transcript, the duplex adversary `bytes p`
  makes at most `Q` sponge queries and `Q_dig` digest queries and gives the bytes for the public
  input `pubOf30 … p`. An adversary that queries the sponge or the digest function before it
  fixes the prefix is not in these claims. `Claims.AkitaInterleaved30` has the bound for it, with
  the session as a uniform oracle on the view of the prefix and the session term
  `(C(Q_P + 1, 2) + (Q_P + 1)·(Q + 587))/q^4` (`decisions/akita-compression.md`, difference (a)).
- The first term of each right side is a probability in the recording prover, not a small term.
  In `key30_final_bytes_sound_real` it is the probability that the extractor returns an output,
  and an output can be a solution of Module-SIS. `key30_final_bytes_knowledge_real` is the
  statement to use: its first term is the probability that the extractor returns a proof that
  satisfies `Verifies`, and its bound has the Module-SIS term `Opening.breakChance`.
  `key30_final_bytes_uniform_real` has the sum over the 54 views of the row in place of this term.
- The query count of the bounds is `max (Q_T + 1) (Q + 587)`, and the factor
  `max (Q_T + 1) (Q + 587) + 1` also multiplies `runCost`, the errors of the compression argument.
- Limits of the model. The message at the batching root has the data of the first Akita page and
  the cells and the nonce of the last compression message, which are separate byte strings in
  `ns-compress`. The wire type is `Spec.Compression.Akita.Key30.Wire r K` and the reader is
  `Spec.Compression.Akita.Extract.Page.read`, and no theorem shows that the compression messages
  before the batching root fit this wire type. The session bytes are a free function of the
  transcript, and no theorem joins them to the Poseidon2 transcript.
  The commitment bytes of `pubOf30` are the Lean encoding
  `Spec.Compression.Akita.Replay.commitBytes30`, and no result compares this encoding with
  `write_group` of the pinned Akita code (`akita-types/src/proof/commitment.rs`). The bounds have
  no term for the three commitment digests. The finder
  `Export.BoundedDepth.FinalKey30.finalFinder30` is a function with no running time, and Lean has
  no statement that an instance of Module-SIS is hard.
- Open premise: `Spec.Compression.Akita.Replay.Registered30`, the premise "correct
  preprocessing" of Akita Lemma 9.1: the setup rows of the base public input are the Lean
  commitment of the setup prefix. `key30_final_bytes_uniform_real` does not have it, because its
  setup rows are the Lean commitment of the uniform setup vector.
- The bounds have no hypothesis on the layout of step 5: a transcript that passes the checks before
  the batching root has a shape that passes the layout
  (`Export.BoundedDepth.FinalKey30.laid_of_ran`) and the row of the opening
  (`Export.BoundedDepth.FinalKey30.row_of_ran`).
- Guards against a vacuous statement. The guard of the final chain is
  `Export.BoundedDepth.FinalKey30.joinGuard`: the opening of these claims with the block maps
  `Spec.Compression.Akita.Replay.guardBlocks30` and the commitments of the zero tables has the
  hypotheses `shared` and `Export.BoundedDepth.FinalKey30.Opening.Drawn` of
  `Claims.AkitaKey30.key30_verifier_sound` when the shape passes the layout (`laid`) and `W` has
  the variables of the row (`row`), and `Export.BoundedDepth.FinalVerifier.laid_guard` gives a
  closed instance of these two for each row. `Export.BoundedDepth.FinalKey30.final30_guard` gives
  closed values of `layout`, `rootShape`, `large`, `terminalSetup`, `expanded`, `registered`,
  `apart`, `coords`, `early`, `inside`, `sizes`, `three`, `fits`, `boundedT`, `boundedB` and
  `positive`. `Export.BoundedDepth.Shipped.packageSetup` has `keyBlocks` and `rows` with its
  `exports` and `complete` (`Export.BoundedDepth.Shipped.packageSetup_rows`), from the capacity
  facts `Export.BoundedDepth.EmittedPackages.Emitted` of the packages, which Lean does not prove.
  No theorem gives a transcript and bytes that satisfy all the hypotheses of
  `key30_final_bytes_presents`, and no theorem gives an adversary whose event in a bound has a
  probability that is not zero. -/

namespace NightstreamFPrime.Claims.AkitaJoin30

open Spec Spec.Compression Lifecycle Lifecycle.BoundedDepth Export.BoundedDepth
open scoped BigOperators Spec.FieldExtensionRing Spec.Compression.Production FinalCommonAlgebra
attribute [local instance low] Classical.propDecidable

/-- The pointwise join of the Lean byte verifier of the Akita opening with the final verifier over
`crates/ns-compress/artifacts/key30.aks`, for a row `r` of the file and one claim shape (`SPEC.md`
Algorithm 10, step 11; Akita Section 9 with Lemma 9.1, and Section 10.3, ePrint 2026/1983,
revision of 2026-11-23). `point₀` is a transcript of the final verifier that has the stages
before the batching root of the opening at the stage `FinalKey30.finalRoot` (`long`), and that
passes the checks `Compose.Ran` of the final verifier before the opening (`ran`). The opening
`FinalKey30.joinOpening` has the tower data `Replay.tower30` of the byte verifier for `base`, the
commitments `commitments` of `W` and `V`, and the fold challenges of the terminal at the stage
`finalRoot + 586`. When the replay `Replay.runProof` accepts the bytes `proof` for the public
input `Replay.pubOf30 r base session (finalRoot …) point₀` (the setup of `base`, the session
`session point₀`, and the commitments, the points and the values of the message of `point₀`
before the batching root), a transcript `point` with the stages of `point₀` before the batching
root exists, and the final verifier `FinalKey30.Opening.accepts` of the opening accepts it. The
other hypotheses are the layout of the row and the setup facts of `base` (`layout`,
`terminalSetup`, `expanded`), injective block maps with 28 slots or more (`apart`), and
`finalRoot + 587` stages or more (`inside`). Open premise: `registered`, the premise of Akita
Lemma 9.1 that the setup rows of `base` are the Lean commitment of the setup prefix. Limits: the
statement is pointwise and has no probability; it is for `runProof`, not for
`Replay.verifyProof`, because Lean does not prove `Public.shaped` for `pubOf30`; it is for the
wire type `Key30.Wire r K` and the reader `Page.read`, and no theorem shows that the messages of
the compression transcript before the batching root fit this wire type; `session` is a free
function, and no theorem joins it to the Poseidon2 transcript;
and the commitment bytes of `pubOf30` are the Lean encoding `Replay.commitBytes30`, which no
result compares with `write_group` of the pinned Akita code. -/
theorem key30_final_bytes_presents
    {logicalWidth : ℕ}
    {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
          Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth}
    {mode : FinalVerifier.Mode}
    (setup : FinalVerifier.Setup mode logicalWidth publicFits)
    (packageWidths : Fin 2 → ℕ)
    (step : AppState → AppWitness → AppState)
    (control : AppState → AppWitness → Fin 2)
    (shape : FinalVerifier.Claims logicalWidth publicFits)
    {r : Akita.Key30.Row}
    (member : r ∈ Akita.Key30.rows)
    (base : Akita.Replay.Public)
    {Coord : Type}
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    (blocks : Akita.Replay.Blocks30 r Coord)
    {total : ℕ}
    (commitments : Akita.Extract.Prefix (Akita.Key30.Wire r K) (Option Coord → Akita.Replay.CodeSlot K) total →
          (g : Fin 2) → ((Akita.Key30.root r).shape g.succ).Payload)
    (head : Akita.Key30.Wire r K → FinalAkita.First logicalWidth publicFits)
    (session : Akita.Extract.Prefix (Akita.Key30.Wire r K) (Option Coord → Akita.Replay.CodeSlot K) total →
          ByteArray)
    (apart : blocks.Apart)
    {zMax rice : ℕ}
    (layout : base.layout = Akita.Replay.layout30 r zMax rice)
    {full : Array Akita.Replay.Fq}
    (terminalSetup : base.setupFor base.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (base.setupFor (Akita.Replay.fold30 r ℓ).setupCount).isSome)
    (registered : Akita.Replay.Registered30 r base)
    (inside : FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 587 ≤ total)
    {point₀ : Akita.Extract.Prefix (Akita.Key30.Wire r K) (Option Coord → Akita.Replay.CodeSlot K) total}
    (long : FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape ≤ point₀.rest.length)
    (ran : Akita.Extract.Compose.Ran
          (FinalAkita.compose (FinalCommon.laidSetup setup shape) packageWidths step control shape
            Akita.Extract.Page.read head
            (FinalKey30.Opening.bound setup
              (FinalKey30.joinOpening shape member base blocks commitments
                (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586))))
          ((FinalCommon.laidSetup setup shape).verifier shape)
          (FinalKey30.joinOpening shape member base blocks commitments
            (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.commit
          (FinalKey30.joinOpening shape member base blocks commitments
            (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.value
          (FinalKey30.joinOpening shape member base blocks commitments
            (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.place
          point₀)
    {proof : ByteArray}
    (accepted : Akita.Replay.runProof
          (@Akita.Replay.pubOf30 K _ _ FinalCommon.instDegree2K r base _ _ session
            (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape) point₀)
          proof = .verdict .accept) :
    ∃ point : Akita.Extract.Prefix (Akita.Key30.Wire r K) (Option Coord → Akita.Replay.CodeSlot K) total,
      point.take (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape) =
          point₀.take (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape) ∧
        FinalKey30.Opening.accepts setup packageWidths step control Akita.Extract.Page.read head
          (FinalKey30.joinOpening shape member base blocks commitments
            (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586))
          (FinalKey30.joinTower_shared member base blocks total _) point :=
  @NightstreamFPrime.Export.BoundedDepth.FinalKey30.final_bytes_presents logicalWidth publicFits
    mode setup packageWidths step control shape r member base Coord fintypeCoord decidableEqCoord
    blocks total commitments head session apart zMax rice layout full terminalSetup expanded
    registered inside point₀ long ran proof accepted

/-- Soundness of the final verifier over `crates/ns-compress/artifacts/key30.aks` with the Lean
byte verifier of its Akita opening, for a row `r` of the file and one claim shape, for a
sequential adversary, in the real experiment (`SPEC.md` Algorithm 10; Akita, ePrint 2026/1983,
revision of 2026-11-23, Theorem 10.17 in the form (161), Lemma 9.1, Lemma 10.47 with (213), and
Section 10.3). The adversary is sequential: first `prefixer` makes at most `Q_T = queriesT`
queries to the table of the final verifier at the stages before the batching root
`FinalKey30.finalRoot` (`boundedT`); then, for the prefix `p` of its transcript
(`FinalKey30.bytePoint`), `bytes p` makes at most `Q = queries` sponge queries and
`Q_dig = digests` digest queries (`boundedB`) and gives the bytes for the public input
`Replay.pubOf30 r base session finalRoot p`. With a uniform table of the final verifier, a uniform
table `fs` of the Keccak sponge and a uniform digest function `hash`, the probability that the
final verifier passes the checks before the batching root on the transcript of `prefixer`
(`Compose.Ran`) and `Replay.verifyOpen` accepts the bytes is at most the sum of two numbers. The
first number is the probability, in the recording prover on the table `FinalKey30.byteTable` of
the joined keys with a uniform `aux` and a uniform tape, that the checks pass, the byte verifier
accepts and the extractor of the final verifier returns an output from `FinalKey30.finalProver`.
It is not a small term: an output can be a solution of Module-SIS, so
`key30_final_bytes_knowledge_real` is the statement to use. The second number is
`(M + 1)·(runCost + 1622923/(4096·|K|) + (1179 + B)/q²) + (M + 1)·(1190 + B)/budget +
(C(Q_dig + 2, 2) + 2·(Q + 587)·(Q_dig + 2))/2^256`, with `M = max (Q_T + 1) (Q + 587)` and
`B = B_1 + B_2 + B_3`, so the factor `M + 1` also multiplies `runCost`. Limits: an adversary
that queries the sponge or the digest function before it fixes the prefix is not covered
(`Claims.AkitaInterleaved30.key30_final_interleaved_knowledge` has the bound for it, with its
session term `(C(Q_P + 1, 2) + (Q_P + 1)·(Q + 587))/q^4`); the verifier
is `verifyOpen` on the setup array of `base`, not `Replay.verifyProof` on the seed
(`Claims.AkitaSeed30.key30_final_bytes_paged_real` has the knowledge form for uniform page
streams); the message at the batching root has the first Akita page and
the cells of the last compression message, which are separate byte strings in `ns-compress`;
the wire type is `Key30.Wire r K` and the reader is `Page.read`; `session` is a free function;
the bound has no term for the three commitment digests; and no theorem gives an adversary whose
event has a probability that is not zero. Open premise: `registered`, the premise of Akita Lemma
9.1 that the setup rows of `base` are the Lean commitment of the setup prefix.
`Shipped.packageSetup_rows` gives `rows`, `exports`, `complete` and `keyBlocks` from the capacity
facts `EmittedPackages.Emitted` of the packages, which Lean does not prove.
`FinalKey30.final30_guard` gives closed values of `layout`, `terminalSetup`, `expanded`,
`rootShape`, `registered`, `apart`, `coords`, `early`, `inside`, `sizes`, `three`, `fits`,
`boundedT`, `boundedB` and `positive`. -/
theorem key30_final_bytes_sound_real
    {logicalWidth : ℕ}
    {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
          Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth}
    {mode : FinalVerifier.Mode}
    (setup : FinalVerifier.Setup mode logicalWidth publicFits)
    (step : AppState → AppWitness → AppState)
    (control : AppState → AppWitness → Fin 2)
    {relation : ProductionKey.LogicalRelation logicalWidth publicFits}
    {cubeFits : Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth ≤
          2 ^ cubeVariables}
    (exports : TerminalBridge.Exports relation setup.ajtai setup.circuitKeys step cubeFits)
    (complete : StepExtend.Complete exports)
    (shape : FinalVerifier.Claims logicalWidth publicFits)
    {r : Akita.Key30.Row}
    (member : r ∈ Akita.Key30.rows)
    (base : Akita.Replay.Public)
    {Coord : Type}
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    (blocks : Akita.Replay.Blocks30 r Coord)
    {t : ℕ}
    (session : Akita.Extract.Prefix (Akita.Key30.Wire r K) (Option Coord → Akita.Replay.CodeSlot K)
          (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) → ByteArray)
    {L B C S D : ℕ}
    (bytes : Akita.Extract.Prefix (Akita.Key30.Wire r K) (Option Coord → Akita.Replay.CodeSlot K)
          (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) →
        Akita.Digest.Run (Akita.Replay.Sponge.Base L B C) (Akita.Replay.Sponge.Y S C)
          (Akita.Replay.Sponge.Str D) (Akita.Replay.Bytes 32) ByteArray)
    (commitments : Akita.Extract.Prefix (Akita.Key30.Wire r K)
          (Option Coord → Akita.Replay.CodeSlot K)
          (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) → (g : Fin 2) →
        ((Akita.Key30.root r).shape g.succ).Payload)
    (head : Akita.Key30.Wire r K → FinalAkita.First logicalWidth publicFits)
    (prefixer : RandomOracle.OracleComp
          {a : Akita.Extract.Address (Akita.Key30.Wire r K)
              (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) //
            a.rest.length < FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape}
          (Option Coord → Akita.Replay.CodeSlot K) (ℕ → Akita.Key30.Wire r K))
    (rows : ∀ (circuit : Fin 2),
          (setup.rows (↑circuit : ℕ)).matrices =
            (FinalRows.packageRows exports complete circuit).matrices)
    (keyBlocks : setup.keyBlocks = 524288)
    (coords : 40 ≤ Fintype.card Coord)
    (early : ∀ anchor, commitments anchor 0 = commitments (anchor.take 0) 0)
    (apart : blocks.Apart)
    {zMax rice : ℕ}
    (layout : base.layout = Akita.Replay.layout30 r zMax rice)
    {full : Array Akita.Replay.Fq}
    (terminalSetup : base.setupFor base.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (base.setupFor (Akita.Replay.fold30 r ℓ).setupCount).isSome)
    (rootShape : base.root = Akita.Replay.root30 r)
    (registered : Akita.Replay.Registered30 r base)
    (inside : 586 < t)
    (sizes : Akita.Replay.drawBytes30 ≤ C)
    (three : 3 ≤ S)
    (fits : 4128 ≤ D)
    {queriesT : ℕ}
    (boundedT : prefixer.QueryBound queriesT)
    {queries digests : ℕ}
    (boundedB : ∀ p, (bytes p).Bound queries digests)
    {budget : ℕ}
    (positive : 0 < budget) :
    𝔼 table : Akita.Extract.Address (Akita.Key30.Wire r K)
          (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) →
        Option Coord → Akita.Replay.CodeSlot K,
      𝔼 fs : Akita.Replay.Sponge.Base L B C → Akita.Replay.Sponge.Y S C,
      𝔼 hash : Akita.Replay.Sponge.Str D → Akita.Replay.Bytes 32,
        (if Akita.Extract.Compose.Ran
              (FinalAkita.compose (FinalCommon.laidSetup setup shape) complete.packageWidth step
                control shape Akita.Extract.Page.read head
                (FinalKey30.Opening.bound setup
                  (FinalKey30.joinOpening shape member base blocks commitments
                    (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586))))
              ((FinalCommon.laidSetup setup shape).verifier shape)
              (FinalKey30.joinOpening shape member base blocks commitments
                (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.commit
              (FinalKey30.joinOpening shape member base blocks commitments
                (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.value
              (FinalKey30.joinOpening shape member base blocks commitments
                (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.place
              (FinalCommon.played (FinalKey30.relabel Subtype.val prefixer) table) ∧
            Akita.Replay.verifyOpen
              ((@Akita.Replay.pubOf30 K _ _ FinalCommon.instDegree2K r base _ _ session
                (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape)
                (FinalKey30.bytePoint setup shape prefixer table)).withOracles fs hash)
              ((bytes (FinalKey30.bytePoint setup shape prefixer table)).eval fs hash) =
                .verdict .accept
          then (1 : ℝ) else 0) ≤
      (𝔼 table : Akita.Extract.Address (Akita.Key30.Wire r K)
            (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) →
          Option Coord → Akita.Replay.CodeSlot K,
        𝔼 aux : Akita.Replay.Sponge.Base L B C → Akita.Replay.Sponge.Y S C,
        𝔼 hash : Akita.Replay.Sponge.Str D → Akita.Replay.Bytes 32,
        𝔼 tape : Checkpoint.Tape (Akita.Extract.Address (Akita.Key30.Wire r K)
            (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t))
            (Option Coord) (Akita.Replay.CodeSlot K) budget
            (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t),
          (if Akita.Extract.Compose.Ran
                (FinalAkita.compose (FinalCommon.laidSetup setup shape) complete.packageWidth step
                  control shape Akita.Extract.Page.read head
                  (FinalKey30.Opening.bound setup
                    (FinalKey30.joinOpening shape member base blocks commitments
                      (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586))))
                ((FinalCommon.laidSetup setup shape).verifier shape)
                (FinalKey30.joinOpening shape member base blocks commitments
                  (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.commit
                (FinalKey30.joinOpening shape member base blocks commitments
                  (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.value
                (FinalKey30.joinOpening shape member base blocks commitments
                  (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.place
                (FinalCommon.played (FinalKey30.relabel Subtype.val prefixer) table) ∧
              (@Akita.Replay.model30 K _ _ _ FinalCommon.instDegree2K Coord _ _ r member).openAccepted
                blocks
                (@Akita.Replay.pubOf30 K _ _ FinalCommon.instDegree2K r base _ _ session
                  (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape)
                  (FinalKey30.bytePoint setup shape prefixer table))
                (bytes (FinalKey30.bytePoint setup shape prefixer table))
                (FinalKey30.byteTable setup shape prefixer table) aux hash ∧
              Checkpoint.extract
                  (Akita.Extract.Compose.chain
                    (FinalAkita.compose (FinalCommon.laidSetup setup shape) complete.packageWidth
                      step control shape Akita.Extract.Page.read head
                      (FinalKey30.Opening.bound setup
                        (FinalKey30.joinOpening shape member base blocks commitments
                          (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586))))
                    ((FinalCommon.laidSetup setup shape).verifier shape)
                    (FinalKey30.Opening.accepts setup complete.packageWidth step control
                      Akita.Extract.Page.read head
                      (FinalKey30.joinOpening shape member base blocks commitments
                        (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586))
                      (FinalKey30.joinTower_shared member base blocks
                        (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) _))
                    (FinalKey30.Opening.body setup complete.packageWidth step control
                      Akita.Extract.Page.read head
                      (FinalKey30.joinOpening shape member base blocks commitments
                        (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586))
                      (FinalKey30.joinTower_shared member base blocks
                        (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) _))
                    (FinalKey30.joinOpening shape member base blocks commitments
                      (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.key
                    (FinalKey30.joinOpening shape member base blocks commitments
                      (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape +
                        586)).tower.openKey
                    Akita.Key30.mass Sum.inl)
                  (FinalKey30.finalProver setup shape member base blocks session bytes prefixer aux
                    hash)
                  budget table tape ≠ none
            then (1 : ℝ) else 0)) +
        ((↑(max (queriesT + 1) (queries + 587)) + 1) *
              (FinalVerifier.Setup.runCost (FinalCommon.laidSetup setup shape) shape +
                (1622923 / (4096 * Fintype.card K) +
                  (↑(1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
                    (1 / (fieldModulus : ℝ) ^ 2))) +
            (↑(max (queriesT + 1) (queries + 587)) + 1) *
              (↑(2 + (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃) : ℕ) : ℝ) / ↑budget +
          (↑((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
            ↑(Fintype.card (Akita.Replay.Bytes 32))) :=
  FinalKey30.key30_final_bytes_sound_real_rows setup step control exports complete shape member base
    blocks session bytes commitments head prefixer rows keyBlocks coords early apart layout
    terminalSetup expanded rootShape registered inside sizes three fits boundedT boundedB positive

/-- The knowledge form of `key30_final_bytes_sound_real`, with the Module-SIS term, for the same
sequential adversary in the real experiment (`SPEC.md` Algorithm 10; Akita, ePrint 2026/1983,
revision of 2026-11-23, Theorem 10.17 in the form (161), Lemma 9.1, Lemma 10.20, Lemma 10.47
with (213), and Section 10.3; `SECURITY_MODEL.md`, `[KECCAK]`, `[MSIS]`). This is the statement
to use. The probability that the final verifier passes the checks before the batching root on
the transcript of `prefixer` and `Replay.verifyOpen` accepts the bytes of `bytes p` is at most
the sum of three numbers. The first number is the probability, in the recording prover on
`FinalKey30.byteTable` with a uniform `aux` and a uniform tape, that the checks pass, the byte
verifier accepts and the proof `FinalKey30.Opening.proof` of the extractor of the final verifier
satisfies `Verifies` for the statement of the first message of the transcript of `prefixer`. It
is not a small term: it is the event in which the extractor gives a proof. The second number is
the bound of `key30_final_bytes_sound_real`, with the factor `max (Q_T + 1) (Q + 587) + 1` that
also multiplies `runCost`. The third number is the expected `FinalKey30.Opening.breakChance` over
`aux` and `hash`: the probability that the extractor returns a solution of Module-SIS
(`[MSIS]`), on which Lean gives no bound. The adversary, the hypotheses and the limits are those
of `key30_final_bytes_sound_real`: the adversary is sequential, and an adversary that queries the
sponge or the digest function before it fixes the prefix is not covered
(`Claims.AkitaInterleaved30.key30_final_interleaved_knowledge` has the bound for it, with the
session term `(C(Q_P + 1, 2) + (Q_P + 1)·(Q + 587))/q^4`); the verifier is `verifyOpen`, not
`Replay.verifyProof` (`Claims.AkitaSeed30.key30_final_bytes_paged_real` has the form for uniform
page streams); the message at the batching root has the first Akita page and the cells of the last
compression message, which are separate byte strings in `ns-compress`; the wire type is
`Key30.Wire r K` and the reader is `Page.read`; `session` is a free function; and no theorem gives
an adversary whose event has a probability that is not zero. Open premise: `registered` (Akita
Lemma 9.1). `rows`, `exports` and `complete` come only from the capacity facts
`EmittedPackages.Emitted`, which Lean does not prove. -/
theorem key30_final_bytes_knowledge_real
    {logicalWidth : ℕ}
    {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
          Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth}
    {mode : FinalVerifier.Mode}
    (setup : FinalVerifier.Setup mode logicalWidth publicFits)
    (step : AppState → AppWitness → AppState)
    (control : AppState → AppWitness → Fin 2)
    {relation : ProductionKey.LogicalRelation logicalWidth publicFits}
    {cubeFits : Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth ≤
          2 ^ cubeVariables}
    (exports : TerminalBridge.Exports relation setup.ajtai setup.circuitKeys step cubeFits)
    (complete : StepExtend.Complete exports)
    (shape : FinalVerifier.Claims logicalWidth publicFits)
    {r : Akita.Key30.Row}
    (member : r ∈ Akita.Key30.rows)
    (base : Akita.Replay.Public)
    {Coord : Type}
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    (blocks : Akita.Replay.Blocks30 r Coord)
    {t : ℕ}
    (session : Akita.Extract.Prefix (Akita.Key30.Wire r K) (Option Coord → Akita.Replay.CodeSlot K)
          (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) → ByteArray)
    {L B C S D : ℕ}
    (bytes : Akita.Extract.Prefix (Akita.Key30.Wire r K) (Option Coord → Akita.Replay.CodeSlot K)
          (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) →
        Akita.Digest.Run (Akita.Replay.Sponge.Base L B C) (Akita.Replay.Sponge.Y S C)
          (Akita.Replay.Sponge.Str D) (Akita.Replay.Bytes 32) ByteArray)
    (commitments : Akita.Extract.Prefix (Akita.Key30.Wire r K)
          (Option Coord → Akita.Replay.CodeSlot K)
          (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) → (g : Fin 2) →
        ((Akita.Key30.root r).shape g.succ).Payload)
    (head : Akita.Key30.Wire r K → FinalAkita.First logicalWidth publicFits)
    (prefixer : RandomOracle.OracleComp
          {a : Akita.Extract.Address (Akita.Key30.Wire r K)
              (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) //
            a.rest.length < FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape}
          (Option Coord → Akita.Replay.CodeSlot K) (ℕ → Akita.Key30.Wire r K))
    (rows : ∀ (circuit : Fin 2),
          (setup.rows (↑circuit : ℕ)).matrices =
            (FinalRows.packageRows exports complete circuit).matrices)
    (keyBlocks : setup.keyBlocks = 524288)
    (coords : 40 ≤ Fintype.card Coord)
    (early : ∀ anchor, commitments anchor 0 = commitments (anchor.take 0) 0)
    (apart : blocks.Apart)
    {zMax rice : ℕ}
    (layout : base.layout = Akita.Replay.layout30 r zMax rice)
    {full : Array Akita.Replay.Fq}
    (terminalSetup : base.setupFor base.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (base.setupFor (Akita.Replay.fold30 r ℓ).setupCount).isSome)
    (rootShape : base.root = Akita.Replay.root30 r)
    (registered : Akita.Replay.Registered30 r base)
    (inside : 586 < t)
    (sizes : Akita.Replay.drawBytes30 ≤ C)
    (three : 3 ≤ S)
    (fits : 4128 ≤ D)
    {queriesT : ℕ}
    (boundedT : prefixer.QueryBound queriesT)
    {queries digests : ℕ}
    (boundedB : ∀ p, (bytes p).Bound queries digests)
    {budget : ℕ}
    (positive : 0 < budget) :
    𝔼 table : Akita.Extract.Address (Akita.Key30.Wire r K)
          (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) →
        Option Coord → Akita.Replay.CodeSlot K,
      𝔼 fs : Akita.Replay.Sponge.Base L B C → Akita.Replay.Sponge.Y S C,
      𝔼 hash : Akita.Replay.Sponge.Str D → Akita.Replay.Bytes 32,
        (if Akita.Extract.Compose.Ran
              (FinalAkita.compose (FinalCommon.laidSetup setup shape) complete.packageWidth step
                control shape Akita.Extract.Page.read head
                (FinalKey30.Opening.bound setup
                  (FinalKey30.joinOpening shape member base blocks commitments
                    (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586))))
              ((FinalCommon.laidSetup setup shape).verifier shape)
              (FinalKey30.joinOpening shape member base blocks commitments
                (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.commit
              (FinalKey30.joinOpening shape member base blocks commitments
                (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.value
              (FinalKey30.joinOpening shape member base blocks commitments
                (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.place
              (FinalCommon.played (FinalKey30.relabel Subtype.val prefixer) table) ∧
            Akita.Replay.verifyOpen
              ((@Akita.Replay.pubOf30 K _ _ FinalCommon.instDegree2K r base _ _ session
                (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape)
                (FinalKey30.bytePoint setup shape prefixer table)).withOracles fs hash)
              ((bytes (FinalKey30.bytePoint setup shape prefixer table)).eval fs hash) =
                .verdict .accept
          then (1 : ℝ) else 0) ≤
      (𝔼 table : Akita.Extract.Address (Akita.Key30.Wire r K)
            (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) →
          Option Coord → Akita.Replay.CodeSlot K,
        𝔼 aux : Akita.Replay.Sponge.Base L B C → Akita.Replay.Sponge.Y S C,
        𝔼 hash : Akita.Replay.Sponge.Str D → Akita.Replay.Bytes 32,
        𝔼 tape : Checkpoint.Tape (Akita.Extract.Address (Akita.Key30.Wire r K)
            (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t))
            (Option Coord) (Akita.Replay.CodeSlot K) budget
            (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t),
          (if Akita.Extract.Compose.Ran
                (FinalAkita.compose (FinalCommon.laidSetup setup shape) complete.packageWidth step
                  control shape Akita.Extract.Page.read head
                  (FinalKey30.Opening.bound setup
                    (FinalKey30.joinOpening shape member base blocks commitments
                      (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586))))
                ((FinalCommon.laidSetup setup shape).verifier shape)
                (FinalKey30.joinOpening shape member base blocks commitments
                  (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.commit
                (FinalKey30.joinOpening shape member base blocks commitments
                  (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.value
                (FinalKey30.joinOpening shape member base blocks commitments
                  (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.place
                (FinalCommon.played (FinalKey30.relabel Subtype.val prefixer) table) ∧
              (@Akita.Replay.model30 K _ _ _ FinalCommon.instDegree2K Coord _ _ r member).openAccepted
                blocks
                (@Akita.Replay.pubOf30 K _ _ FinalCommon.instDegree2K r base _ _ session
                  (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape)
                  (FinalKey30.bytePoint setup shape prefixer table))
                (bytes (FinalKey30.bytePoint setup shape prefixer table))
                (FinalKey30.byteTable setup shape prefixer table) aux hash ∧
              RunCompleteness.Verifies setup.ajtai setup.circuitKeys step complete.packageWidth
                control
                (head (FinalCommon.played (FinalKey30.relabel Subtype.val prefixer) table).first).statement
                (FinalKey30.Opening.proof setup complete.packageWidth step control
                  Akita.Extract.Page.read head
                  (FinalKey30.joinOpening shape member base blocks commitments
                    (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586))
                  (FinalKey30.joinTower_shared member base blocks
                    (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) _)
                  (FinalKey30.finalProver setup shape member base blocks session bytes prefixer aux
                    hash)
                  budget table tape)
            then (1 : ℝ) else 0)) +
        ((↑(max (queriesT + 1) (queries + 587)) + 1) *
              (FinalVerifier.Setup.runCost (FinalCommon.laidSetup setup shape) shape +
                (1622923 / (4096 * Fintype.card K) +
                  (↑(1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
                    (1 / (fieldModulus : ℝ) ^ 2))) +
            (↑(max (queriesT + 1) (queries + 587)) + 1) *
              (↑(2 + (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃) : ℕ) : ℝ) / ↑budget +
          𝔼 aux : Akita.Replay.Sponge.Base L B C → Akita.Replay.Sponge.Y S C,
            𝔼 hash : Akita.Replay.Sponge.Str D → Akita.Replay.Bytes 32,
              FinalKey30.Opening.breakChance setup complete.packageWidth step control
                Akita.Extract.Page.read head
                (FinalKey30.joinOpening shape member base blocks commitments
                  (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586))
                (FinalKey30.joinTower_shared member base blocks
                  (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) _)
                (FinalKey30.finalProver setup shape member base blocks session bytes prefixer aux
                  hash)
                budget +
          (↑((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
            ↑(Fintype.card (Akita.Replay.Bytes 32))) :=
  FinalKey30.key30_final_bytes_knowledge_real_rows setup step control exports complete shape member
    base blocks session bytes commitments head prefixer rows keyBlocks coords early apart
    layout terminalSetup expanded rootShape registered inside sizes three fits boundedT boundedB
    positive

/-- `key30_final_bytes_knowledge_real` for a uniform flat setup vector, with the Module-SIS term as
the sum over the 54 views of the row (`SPEC.md` Algorithm 10; Akita, ePrint 2026/1983, revision
of 2026-11-23, Theorem 10.17 in the form (161), Lemma 9.1, Lemma 10.20 (i) with (168), Lemma
10.47 with (213), Section 4.3 with (35), and Section 10.3; `SECURITY_MODEL.md`, `[KECCAK]`,
`[MSIS]`). The experiment: `flat` is a uniform vector of `N` cells, `2^23 ≤ N` (`large`), and the
public input of the byte verifier is `(pubF flat).withSetup r flat`: its setup array is `flat`,
and its setup rows are the Lean commitment of the setup prefix, so `Registered30` and the setup
facts are theorems here. The sequential adversary is a function of `flat`, so it can read the
setup: `prefixerF flat` makes at most `Q_T` queries at the stages before the batching root, and
then `bytesF flat p` makes at most `Q` sponge queries and `Q_dig` digest queries for the prefix
`p`. The table, `fs`, `hash`, `aux` and the tape are uniform and independent of `flat`. The
probability that the checks before the batching root pass and `Replay.verifyOpen` accepts is at
most the sum of three numbers. The first number is the probability, in the recording prover,
that the checks pass, the byte verifier accepts and the proof of the extractor satisfies
`Verifies` for the statement of the first message. It is not a small term. The second number is
the bound of `key30_final_bytes_sound_real`, with the factor `max (Q_T + 1) (Q + 587) + 1` that
also multiplies `runCost`. The third number is the sum over the 54 views `I` of the row of
`Adv_I(B_I)`: the probability that `Setup.embedded` of the finder `FinalKey30.finalFinder30`
returns a solution of Module-SIS for a uniform matrix of the view. The finder is a function with
no running time, and Lean has no statement that an instance is hard. The other limits are those
of `key30_final_bytes_sound_real`: the adversary is sequential, and an adversary that queries the
sponge or the digest function before it fixes the prefix is not covered (for it,
`Claims.AkitaInterleaved30.key30_final_interleaved_knowledge` has the knowledge form with the
session term, and `Claims.AkitaSeed30.key30_final_interleaved_paged` the form for uniform page
streams); the verifier is `verifyOpen` on the uniform setup vector, not `Replay.verifyProof` on the
seed, and the adversary reads the vector
(`Claims.AkitaSeed30.key30_final_bytes_paged_real` is the form for uniform page streams that the
adversary reads); the message at the batching root has the first Akita page and the cells of the
last compression message, which are separate byte strings in `ns-compress`; the wire type is
`Key30.Wire r K` and the reader is `Page.read`; `sessionF flat` is a free function; and no theorem
gives an adversary whose event has a probability that is not zero. `rows`, `exports` and `complete`
come only from the capacity facts `EmittedPackages.Emitted`, which Lean does not prove. -/
theorem key30_final_bytes_uniform_real
    {logicalWidth : ℕ}
    {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
          Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth}
    {mode : FinalVerifier.Mode}
    (setup : FinalVerifier.Setup mode logicalWidth publicFits)
    (step : AppState → AppWitness → AppState)
    (control : AppState → AppWitness → Fin 2)
    {relation : ProductionKey.LogicalRelation logicalWidth publicFits}
    {cubeFits : Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth ≤
          2 ^ cubeVariables}
    (exports : TerminalBridge.Exports relation setup.ajtai setup.circuitKeys step cubeFits)
    (complete : StepExtend.Complete exports)
    (shape : FinalVerifier.Claims logicalWidth publicFits)
    {r : Akita.Key30.Row}
    (member : r ∈ Akita.Key30.rows)
    {Coord : Type}
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    (blocks : Akita.Replay.Blocks30 r Coord)
    {t N : ℕ}
    (pubF : (Fin N → Akita.Zq) → Akita.Replay.Public)
    (sessionF : (Fin N → Akita.Zq) →
          Akita.Extract.Prefix (Akita.Key30.Wire r K) (Option Coord → Akita.Replay.CodeSlot K)
          (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) → ByteArray)
    {L B C S D : ℕ}
    (bytesF : (Fin N → Akita.Zq) →
          Akita.Extract.Prefix (Akita.Key30.Wire r K) (Option Coord → Akita.Replay.CodeSlot K)
          (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) →
        Akita.Digest.Run (Akita.Replay.Sponge.Base L B C) (Akita.Replay.Sponge.Y S C)
          (Akita.Replay.Sponge.Str D) (Akita.Replay.Bytes 32) ByteArray)
    (commitments : Akita.Extract.Prefix (Akita.Key30.Wire r K)
          (Option Coord → Akita.Replay.CodeSlot K)
          (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) → (g : Fin 2) →
        ((Akita.Key30.root r).shape g.succ).Payload)
    (head : Akita.Key30.Wire r K → FinalAkita.First logicalWidth publicFits)
    (prefixerF : (Fin N → Akita.Zq) → RandomOracle.OracleComp
          {a : Akita.Extract.Address (Akita.Key30.Wire r K)
              (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) //
            a.rest.length < FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape}
          (Option Coord → Akita.Replay.CodeSlot K) (ℕ → Akita.Key30.Wire r K))
    (rows : ∀ (circuit : Fin 2),
          (setup.rows (↑circuit : ℕ)).matrices =
            (FinalRows.packageRows exports complete circuit).matrices)
    (keyBlocks : setup.keyBlocks = 524288)
    (coords : 40 ≤ Fintype.card Coord)
    (early : ∀ anchor, commitments anchor 0 = commitments (anchor.take 0) 0)
    (apart : blocks.Apart)
    {zMax rice : ℕ}
    (layout : ∀ flat, (pubF flat).layout = Akita.Replay.layout30 r zMax rice)
    (rootShape : ∀ flat, (pubF flat).root = Akita.Replay.root30 r)
    (large : 2 ^ Akita.Key30.setupVars ≤ N)
    (inside : 586 < t)
    (sizes : Akita.Replay.drawBytes30 ≤ C)
    (three : 3 ≤ S)
    (fits : 4128 ≤ D)
    {queriesT : ℕ}
    (boundedT : ∀ flat, (prefixerF flat).QueryBound queriesT)
    {queries digests : ℕ}
    (boundedB : ∀ flat p, (bytesF flat p).Bound queries digests)
    {budget : ℕ}
    (positive : 0 < budget) :
    𝔼 flat : Fin N → Akita.Zq,
    𝔼 table : Akita.Extract.Address (Akita.Key30.Wire r K)
          (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) →
        Option Coord → Akita.Replay.CodeSlot K,
      𝔼 fs : Akita.Replay.Sponge.Base L B C → Akita.Replay.Sponge.Y S C,
      𝔼 hash : Akita.Replay.Sponge.Str D → Akita.Replay.Bytes 32,
        (if Akita.Extract.Compose.Ran
              (FinalAkita.compose (FinalCommon.laidSetup setup shape) complete.packageWidth step
                control shape Akita.Extract.Page.read head
                (FinalKey30.Opening.bound setup
                  (FinalKey30.joinOpening shape member ((pubF flat).withSetup r flat) blocks commitments
                    (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586))))
              ((FinalCommon.laidSetup setup shape).verifier shape)
              (FinalKey30.joinOpening shape member ((pubF flat).withSetup r flat) blocks commitments
                (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.commit
              (FinalKey30.joinOpening shape member ((pubF flat).withSetup r flat) blocks commitments
                (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.value
              (FinalKey30.joinOpening shape member ((pubF flat).withSetup r flat) blocks commitments
                (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.place
              (FinalCommon.played (FinalKey30.relabel Subtype.val (prefixerF flat)) table) ∧
            Akita.Replay.verifyOpen
              ((@Akita.Replay.pubOf30 K _ _ FinalCommon.instDegree2K r ((pubF flat).withSetup r flat) _ _ (sessionF flat)
                (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape)
                (FinalKey30.bytePoint setup shape (prefixerF flat) table)).withOracles fs hash)
              ((bytesF flat (FinalKey30.bytePoint setup shape (prefixerF flat) table)).eval fs hash) =
                .verdict .accept
          then (1 : ℝ) else 0) ≤
      (𝔼 flat : Fin N → Akita.Zq,
        𝔼 table : Akita.Extract.Address (Akita.Key30.Wire r K)
            (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) →
          Option Coord → Akita.Replay.CodeSlot K,
        𝔼 aux : Akita.Replay.Sponge.Base L B C → Akita.Replay.Sponge.Y S C,
        𝔼 hash : Akita.Replay.Sponge.Str D → Akita.Replay.Bytes 32,
        𝔼 tape : Checkpoint.Tape (Akita.Extract.Address (Akita.Key30.Wire r K)
            (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t))
            (Option Coord) (Akita.Replay.CodeSlot K) budget
            (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t),
          (if Akita.Extract.Compose.Ran
                (FinalAkita.compose (FinalCommon.laidSetup setup shape) complete.packageWidth step
                  control shape Akita.Extract.Page.read head
                  (FinalKey30.Opening.bound setup
                    (FinalKey30.joinOpening shape member ((pubF flat).withSetup r flat) blocks commitments
                      (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586))))
                ((FinalCommon.laidSetup setup shape).verifier shape)
                (FinalKey30.joinOpening shape member ((pubF flat).withSetup r flat) blocks commitments
                  (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.commit
                (FinalKey30.joinOpening shape member ((pubF flat).withSetup r flat) blocks commitments
                  (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.value
                (FinalKey30.joinOpening shape member ((pubF flat).withSetup r flat) blocks commitments
                  (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.place
                (FinalCommon.played (FinalKey30.relabel Subtype.val (prefixerF flat)) table) ∧
              (@Akita.Replay.model30 K _ _ _ FinalCommon.instDegree2K Coord _ _ r member).openAccepted
                blocks
                (@Akita.Replay.pubOf30 K _ _ FinalCommon.instDegree2K r ((pubF flat).withSetup r flat) _ _ (sessionF flat)
                  (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape)
                  (FinalKey30.bytePoint setup shape (prefixerF flat) table))
                (bytesF flat (FinalKey30.bytePoint setup shape (prefixerF flat) table))
                (FinalKey30.byteTable setup shape (prefixerF flat) table) aux hash ∧
              RunCompleteness.Verifies setup.ajtai setup.circuitKeys step complete.packageWidth
                control
                (head (FinalCommon.played (FinalKey30.relabel Subtype.val (prefixerF flat)) table).first).statement
                (FinalKey30.Opening.proof setup complete.packageWidth step control
                  Akita.Extract.Page.read head
                  (FinalKey30.joinOpening shape member ((pubF flat).withSetup r flat) blocks commitments
                    (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586))
                  (FinalKey30.joinTower_shared member ((pubF flat).withSetup r flat) blocks
                    (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) _)
                  (FinalKey30.finalProver setup shape member ((pubF flat).withSetup r flat) blocks
                    (sessionF flat) (bytesF flat) (prefixerF flat) aux hash)
                  budget table tape)
            then (1 : ℝ) else 0)) +
        ((↑(max (queriesT + 1) (queries + 587)) + 1) *
              (FinalVerifier.Setup.runCost (FinalCommon.laidSetup setup shape) shape +
                (1622923 / (4096 * Fintype.card K) +
                  (↑(1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
                    (1 / (fieldModulus : ℝ) ^ 2))) +
            (↑(max (queriesT + 1) (queries + 587)) + 1) *
              (↑(2 + (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃) : ℕ) : ℝ) / ↑budget +
          ∑ i, 𝔼 M : Matrix (Fin ((Akita.Key30.views r).get i).rows)
                (Fin ((Akita.Key30.views r).get i).cols)
                (Akita.Rq ((Akita.Key30.views r).get i).degree),
              𝔼 coins : (Fin N → Akita.Zq) × Akita.Replay.Coins30 K Coord L B C S D
                  (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) r budget,
                (if (Akita.Setup.embedded (Akita.Key30.views_fits member large)
                    (FinalKey30.finalFinder30 setup complete.packageWidth step control shape member
                      blocks pubF sessionF bytesF commitments head prefixerF layout large budget)
                    i M coins).isSome
                  then (1 : ℝ) else 0) +
          (↑((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
            ↑(Fintype.card (Akita.Replay.Bytes 32))) :=
  FinalKey30.key30_final_bytes_uniform_real_rows setup step control exports complete shape member
    blocks pubF sessionF bytesF commitments head prefixerF rows keyBlocks coords early apart
    layout rootShape large inside sizes three fits boundedT boundedB positive

end NightstreamFPrime.Claims.AkitaJoin30
