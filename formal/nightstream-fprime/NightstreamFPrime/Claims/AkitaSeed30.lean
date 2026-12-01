import NightstreamFPrime.Export.BoundedDepth.FinalKey30Paged
import NightstreamFPrime.Export.BoundedDepth.FinalKey30Seed

/-! # Claims: the joined bounds of the final verifier for `key30.aks` for the page streams of the
setup, and the link to the seed

The bounds of the final verifier over the schedule file `crates/ns-compress/artifacts/key30.aks` of
the shipped key of `2^19` blocks with the Lean byte verifier of its Akita opening, for each of the
two rows of the file, for the page expansion of the setup of the pinned code and for an adversary
that reads the page streams (Akita, ePrint 2026/1983, revision of 2026-11-23, Theorem 10.17 in the
form (161), Lemma 9.1, Lemma 10.20 (i) with (168), Theorem 10.46 with (210), the paragraph "Setup"
of the proof of Theorem 10.45, Lemma 10.47 with (212) and (213), Section 4.3 with (36), and Section
10.3; Akita revision `d50f700`, `akita-types/src/proof/setup.rs`; `SPEC.md` Algorithm 10 and
section 9; `SECURITY_MODEL.md` adversary 6 and trust item 7). The bounds for a fixed setup are in
`Claims.AkitaJoin30` and `Claims.AkitaInterleaved30`.

- The experiment of `key30_final_bytes_paged_real` and `key30_final_interleaved_paged` has 2048
  independent uniform streams of `count ≥ 4096` words of 64 bits, one for each page of 4096
  elements, and the setup is their rejection `Spec.Compression.Akita.Replay.paged`. The public
  input and the adversary are functions of the streams, so the adversary reads each word: in the
  paper the adversary queries the setup domain, and the paragraph "Setup" answers each query with
  its law given the setup vector. The setup rows of the public input are the
  Lean commitment of the setup prefix, so `Spec.Compression.Akita.Replay.Registered30` is a theorem
  there.
- The term of Module-SIS is the sum over the 54 views of the row of the probability that
  `Setup.embedded` of the finder returns a solution for a uniform matrix of the view. The finder
  draws the streams of the setup vector: its coins have an index of
  `Spec.Compression.Akita.Replay.StreamIndex`, and
  `Spec.Compression.Akita.Replay.sum_streams` states that the streams of a uniform vector and a
  uniform index have the law of uniform streams that each keep 4096 words or more. The term
  `Δ_setup` is 2048 times the chance of a short stream.
- `key30_final_seed` is pointwise and has no probability: at the SHAKE256 page streams of one seed,
  the event of the two bounds is an event of `Spec.Compression.Akita.Replay.verifyProof`, which
  reads the seed. The streams of one seed are fixed words, and they are uniform only by `[KECCAK]`:
  Lean has no ideal model of the stream function, so no claim has a bound for one seed.
- `key30_key_check` and `key30_final_check` have one premise on the verification key: the closed
  Boolean `Spec.Compression.Akita.Replay.keyCheck30` of the seed and of the setup rows of the key is
  true. `key30_key_check` gives the setup premises of the claims for `key30.aks` from it, for each
  row. The run `tests/AkitaKey30Run.lean` executes the Boolean on
  `crates/ns-compress/artifacts/key30.vk`: it is true there. An executed run is a test, so the
  premise `check` is open.
- The adversary of `key30_final_bytes_paged_real` is sequential, and the adversary of
  `key30_final_interleaved_paged` queries its oracles in any order. Its session is the answer of a
  uniform oracle (`Export.BoundedDepth.FinalKey30.sessionOf`), the reading of `[SPONGE]` under
  `[P2-PERM]`, and no theorem joins it to the Poseidon2 transcript.
- Limits: the wire type is `Spec.Compression.Akita.Key30.Wire r K` and the reader is
  `Spec.Compression.Akita.Extract.Page.read`; the message at the batching root has the first Akita
  page and the cells of the last compression message, which are separate byte strings in
  `ns-compress`; the bounds have no term for the three commitment digests; the finders are
  functions with no running time; and Lean has no statement that an instance of Module-SIS is hard.
  No theorem gives an adversary whose event has a probability that is not zero.
- Hypotheses with closed values. `Export.BoundedDepth.Shipped.packageSetup` has `keyBlocks` and
  `premises` from the capacity facts of the packages
  (`Export.BoundedDepth.Shipped.packageSetup_rows`, `packageSetup_premises`); Lean does not prove
  the capacity facts. `Export.BoundedDepth.FinalKey30.final30_guard` gives closed values of
  `layout`, `rootShape`, `apart`, `coords`, `early`, `inside`, `sizes`, `three`, `fits`,
  `boundedT`, `boundedB` and `positive` for a family that does not read the streams,
  `Export.BoundedDepth.FinalKey30.Interleaved.four_bound` gives a closed value of `bounded`, and
  `Spec.Compression.Akita.Replay.streamIndex_nonempty` gives an index for each `count ≥ 4096`. -/

namespace NightstreamFPrime.Claims.AkitaSeed30

open Spec Spec.Compression Lifecycle Lifecycle.BoundedDepth Export.BoundedDepth
open scoped BigOperators Spec.FieldExtensionRing Spec.Compression.Production FinalCommonAlgebra
attribute [local instance low] Classical.propDecidable

/-- Soundness of the final verifier over `crates/ns-compress/artifacts/key30.aks` with the Lean byte
verifier of its Akita opening, for a row `r` of the file and one claim shape, for a SEQUENTIAL
adversary that reads the page streams of the setup, in the real experiment, in the knowledge form
(`SPEC.md` Algorithm 10; Akita, ePrint 2026/1983, revision of 2026-11-23, Theorem 10.17 in the form
(161), Lemma 9.1, Lemma 10.20 (i) with (168), Theorem 10.46 with (210), the paragraph "Setup" of the
proof of Theorem 10.45, Lemma 10.47 with (213), and Section 10.3; `SECURITY_MODEL.md`, `[KECCAK]`,
`[MSIS]`). The experiment: `streams` are 2048 independent uniform streams of `count ≥ 4096` words
of 64 bits, one for each page (`enough`), and the setup vector is `Replay.paged streams`, with the
exact rejection of the code. The public input of the byte verifier is
`(pub streams).withSetup r (Replay.paged streams)`: its setup array is this vector, and its setup
rows are the Lean commitment of the setup prefix, so `Registered30` and the setup facts are
theorems here. The statement `pub`, the session function `session` and the adversary are functions
of the streams. The adversary is sequential: first `prefixer streams` makes at most
`Q_T = queriesT` queries to the table of the final verifier at the stages before the batching root
(`boundedT`); then, for the prefix `p` of its transcript, `bytes streams p` makes at most
`Q = queries` sponge queries and `Q_dig = digests` digest queries (`boundedB`) and gives the bytes.
The table of the final verifier, the table `fs` of the Keccak sponge, the digest function `hash`,
`aux` and the tape are uniform and independent of the streams. The probability that the final
verifier passes the checks before the batching root (`Compose.Ran`) and `Replay.verifyOpen` accepts
the bytes is at most the sum of five numbers. The first number is the probability, in the recording
prover, that the checks pass, the byte verifier accepts and the proof `FinalKey30.Opening.proof` of
the extractor satisfies `Verifies` for the statement of the first message. It is not a small term:
it is the event in which the extractor gives a proof. The second number is
`(M + 1)·(runCost + 1622923/(4096·|K|) + (1179 + B)/q²) + (M + 1)·(1190 + B)/budget`, with
`M = max (Q_T + 1) (Q + 587)` and `B = B_1 + B_2 + B_3`. The third number is the sum over the 54
views `I` of the row of `Adv_I(B_I)` for `FinalKey30.finalStreamsFinder30`, a function with no
running time; Lean has no statement that an instance is hard (`[MSIS]`). The fourth number is the
digest term `(C(Q_dig + 2, 2) + 2·(Q + 587)·(Q_dig + 2))/2^256`. The fifth number is `Δ_setup`:
`2048·C(count, u)·(59/2^64)^u`, `u = count − 4096 + 1`. Limits: the streams are uniform, and
`key30_final_seed` is the link to one seed, with no probability; the adversary is sequential, and
`key30_final_interleaved_paged` is the claim for an adversary that queries in any order; the
message at the batching root has the first Akita page and the cells of the last compression
message, which are separate byte strings in `ns-compress`; the wire type is `Key30.Wire r K` and
the reader is `Page.read`; `session streams` is a free function; the bound has no term for the
three commitment digests; and no theorem gives an adversary whose event has a probability that is
not zero. The claim has no open premise on the setup rows. `Shipped.packageSetup_rows` and
`Shipped.packageSetup_premises` give `keyBlocks` and `premises` from the capacity facts of the
packages, which Lean does not prove. -/
theorem key30_final_bytes_paged_real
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
    {Coord : Type}
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    (blocks : Akita.Replay.Blocks30 r Coord)
    {t count : ℕ}
    (pub : (Fin 2048 → Fin count → AjtaiSetupV1.Rejection.Word) → Akita.Replay.Public)
    (session : (Fin 2048 → Fin count → AjtaiSetupV1.Rejection.Word) →
          Akita.Extract.Prefix (Akita.Key30.Wire r K) (Option Coord → Akita.Replay.CodeSlot K)
          (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) → ByteArray)
    {L B C S D : ℕ}
    (bytes : (Fin 2048 → Fin count → AjtaiSetupV1.Rejection.Word) →
          Akita.Extract.Prefix (Akita.Key30.Wire r K) (Option Coord → Akita.Replay.CodeSlot K)
          (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) →
        Akita.Digest.Run (Akita.Replay.Sponge.Base L B C) (Akita.Replay.Sponge.Y S C)
          (Akita.Replay.Sponge.Str D) (Akita.Replay.Bytes 32) ByteArray)
    (commitments : Akita.Extract.Prefix (Akita.Key30.Wire r K)
          (Option Coord → Akita.Replay.CodeSlot K)
          (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) → (g : Fin 2) →
        ((Akita.Key30.root r).shape g.succ).Payload)
    (head : Akita.Key30.Wire r K → FinalAkita.First logicalWidth publicFits)
    (prefixer : (Fin 2048 → Fin count → AjtaiSetupV1.Rejection.Word) → RandomOracle.OracleComp
          {a : Akita.Extract.Address (Akita.Key30.Wire r K)
              (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) //
            a.rest.length < FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape}
          (Option Coord → Akita.Replay.CodeSlot K) (ℕ → Akita.Key30.Wire r K))
    (premises : FinalVerifier.Premises setup packageWidths)
    (keyBlocks : setup.keyBlocks = 524288)
    (coords : 40 ≤ Fintype.card Coord)
    (early : ∀ anchor, commitments anchor 0 = commitments (anchor.take 0) 0)
    (apart : blocks.Apart)
    {zMax rice : ℕ}
    (layout : ∀ streams, (pub streams).layout = Akita.Replay.layout30 r zMax rice)
    (rootShape : ∀ streams, (pub streams).root = Akita.Replay.root30 r)
    (enough : Akita.Replay.Setup.pageSize ≤ count)
    (inside : 586 < t)
    (sizes : Akita.Replay.drawBytes30 ≤ C)
    (three : 3 ≤ S)
    (fits : 4128 ≤ D)
    {queriesT : ℕ}
    (boundedT : ∀ streams, (prefixer streams).QueryBound queriesT)
    {queries digests : ℕ}
    (boundedB : ∀ streams p, (bytes streams p).Bound queries digests)
    {budget : ℕ}
    (positive : 0 < budget) :
    𝔼 streams : Fin 2048 → Fin count → AjtaiSetupV1.Rejection.Word,
    𝔼 table : Akita.Extract.Address (Akita.Key30.Wire r K)
          (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) →
        Option Coord → Akita.Replay.CodeSlot K,
      𝔼 fs : Akita.Replay.Sponge.Base L B C → Akita.Replay.Sponge.Y S C,
      𝔼 hash : Akita.Replay.Sponge.Str D → Akita.Replay.Bytes 32,
        (if Akita.Extract.Compose.Ran
              (FinalAkita.compose (FinalCommon.laidSetup setup shape) packageWidths step
                control shape Akita.Extract.Page.read head
                (FinalKey30.Opening.bound setup
                  (FinalKey30.joinOpening shape member
                    ((pub streams).withSetup r (Akita.Replay.paged streams)) blocks commitments
                    (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586))))
              ((FinalCommon.laidSetup setup shape).verifier shape)
              (FinalKey30.joinOpening shape member
                ((pub streams).withSetup r (Akita.Replay.paged streams)) blocks commitments
                (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.commit
              (FinalKey30.joinOpening shape member
                ((pub streams).withSetup r (Akita.Replay.paged streams)) blocks commitments
                (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.value
              (FinalKey30.joinOpening shape member
                ((pub streams).withSetup r (Akita.Replay.paged streams)) blocks commitments
                (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.place
              (FinalCommon.played (FinalKey30.relabel Subtype.val (prefixer streams)) table) ∧
            Akita.Replay.verifyOpen
              ((@Akita.Replay.pubOf30 K _ _ FinalCommon.instDegree2K r
                ((pub streams).withSetup r (Akita.Replay.paged streams)) _ _ (session streams)
                (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape)
                (FinalKey30.bytePoint setup shape (prefixer streams) table)).withOracles fs hash)
              ((bytes streams (FinalKey30.bytePoint setup shape (prefixer streams) table)).eval fs
                hash) =
                .verdict .accept
          then (1 : ℝ) else 0) ≤
      (𝔼 streams : Fin 2048 → Fin count → AjtaiSetupV1.Rejection.Word,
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
                (FinalAkita.compose (FinalCommon.laidSetup setup shape) packageWidths step
                  control shape Akita.Extract.Page.read head
                  (FinalKey30.Opening.bound setup
                    (FinalKey30.joinOpening shape member
                      ((pub streams).withSetup r (Akita.Replay.paged streams)) blocks commitments
                      (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586))))
                ((FinalCommon.laidSetup setup shape).verifier shape)
                (FinalKey30.joinOpening shape member
                  ((pub streams).withSetup r (Akita.Replay.paged streams)) blocks commitments
                  (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape +
                    586)).tower.commit
                (FinalKey30.joinOpening shape member
                  ((pub streams).withSetup r (Akita.Replay.paged streams)) blocks commitments
                  (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape +
                    586)).tower.value
                (FinalKey30.joinOpening shape member
                  ((pub streams).withSetup r (Akita.Replay.paged streams)) blocks commitments
                  (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape +
                    586)).tower.place
                (FinalCommon.played (FinalKey30.relabel Subtype.val (prefixer streams)) table) ∧
              (@Akita.Replay.model30 K _ _ _ FinalCommon.instDegree2K Coord _ _ r
                member).openAccepted
                blocks
                (@Akita.Replay.pubOf30 K _ _ FinalCommon.instDegree2K r
                  ((pub streams).withSetup r (Akita.Replay.paged streams)) _ _ (session streams)
                  (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape)
                  (FinalKey30.bytePoint setup shape (prefixer streams) table))
                (bytes streams (FinalKey30.bytePoint setup shape (prefixer streams) table))
                (FinalKey30.byteTable setup shape (prefixer streams) table) aux hash ∧
              RunCompleteness.Verifies setup.ajtai setup.circuitKeys step packageWidths
                control
                (head (FinalCommon.played (FinalKey30.relabel Subtype.val (prefixer streams))
                  table).first).statement
                (FinalKey30.Opening.proof setup packageWidths step control
                  Akita.Extract.Page.read head
                  (FinalKey30.joinOpening shape member
                    ((pub streams).withSetup r (Akita.Replay.paged streams)) blocks commitments
                    (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586))
                  (FinalKey30.joinTower_shared member
                    ((pub streams).withSetup r (Akita.Replay.paged streams)) blocks
                    (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) _)
                  (FinalKey30.finalProver setup shape member
                    ((pub streams).withSetup r (Akita.Replay.paged streams)) blocks
                    (session streams) (bytes streams) (prefixer streams) aux hash)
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
              𝔼 coins : (Fin (2048 * Akita.Replay.Setup.pageSize) → Akita.Zq) ×
                  (Akita.Replay.StreamIndex count 2048 × Akita.Replay.Coins30 K Coord L B C S D
                    (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) r budget),
                (if (Akita.Setup.embedded
                    (Akita.Key30.views_fits member Akita.Replay.pages30_large)
                    (FinalKey30.finalStreamsFinder30 setup packageWidths step control shape member
                      blocks pub session bytes commitments head prefixer layout budget)
                    i M coins).isSome
                  then (1 : ℝ) else 0) +
          (↑((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
            ↑(Fintype.card (Akita.Replay.Bytes 32))) +
        (2048 : ℕ) * ((count.choose (count - Akita.Replay.Setup.pageSize + 1) : ℝ) *
          ((AjtaiSetupV1.Rejection.wordCount - fieldModulus : ℕ) : ℝ) ^
            (count - Akita.Replay.Setup.pageSize + 1) /
          (AjtaiSetupV1.Rejection.wordCount : ℝ) ^ (count - Akita.Replay.Setup.pageSize + 1)) :=
  FinalKey30.key30_final_bytes_paged_real setup packageWidths step control shape member blocks pub
    session bytes commitments head prefixer premises keyBlocks coords early apart layout rootShape
    inside enough sizes three fits boundedT boundedB positive

/-- `key30_final_bytes_paged_real` for an INTERLEAVED adversary (`SPEC.md` Algorithm 10; Akita,
ePrint 2026/1983, revision of 2026-11-23, Theorem 10.17 in the form (161), Lemma 9.1, Lemma 10.20
(i) with (168), Theorem 10.46 with (210), the paragraph "Setup" of the proof of Theorem 10.45, Lemma
10.47 with (212) and (213), and Section 10.3; `SECURITY_MODEL.md`, `[SPONGE]` under `[P2-PERM]`,
`[KECCAK]`, `[MSIS]`). The streams, the setup vector and the public input are those of
`key30_final_bytes_paged_real`. The adversary `A streams` reads the streams and is one algorithm
with four oracles in any order: the table `T` of the final verifier at the keys of the stages
before the batching root `s₀ = FinalKey30.finalRoot`, the session oracle `H`, the Keccak sponge
`fs` and the digest function `hash`, with at most `Q_T = tables`, `Q_P = sessions`, `Q = queries`
and `Q_dig = digests` queries (`bounded`). The session is the answer of `H` at the view
`FinalKey30.viewAt` of the stage input of `s₀`. With four uniform tables that are independent of
the streams, the probability that the final verifier passes the checks before the batching root and
`Replay.verifyOpen` accepts the bytes is at most the sum of seven numbers, with
`Q' = Q_T + Q + s₀ + 587`. The first number is the probability, in the joint recording prover
`FinalKey30.jointProver`, that these checks pass, the byte verifier accepts and the proof
`FinalKey30.Opening.proof` of the extractor satisfies `Verifies` for the statement of the first
message. It is not a small term. The second and third numbers are
`(Q' + 1)·(runCost + 1622923/(4096·|K|) + (1179 + B)/q²)` and `(Q' + 1)·(1190 + B)/budget`, with
`B = B_1 + B_2 + B_3`. The fourth number is the sum over the 54 views `I` of the row of
`Adv_I(B_I)` for `FinalKey30.jointFinder30`, a function with no running time; Lean has no statement
that an instance is hard. The fifth number is the digest term
`(Q_P + Q_dig + 3)·(Q_P + Q_dig + 3 + 2·Q')/2^256`. The sixth number is the session term
`(C(Q_P + 1, 2) + (Q_P + 1)·(Q + 587))/q^4`. The seventh number is `Δ_setup`:
`2048·C(count, u)·(59/2^64)^u`, `u = count − 4096 + 1`. The count `Q'` is a sum, which is weaker
than the count of `key30_final_bytes_paged_real`. The other limits are those of
`key30_final_bytes_paged_real`, and no theorem joins `H` to `CompressionSponge.finalState` of the
Poseidon2 transcript. The claim has no open premise on the setup rows. -/
theorem key30_final_interleaved_paged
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
    {Coord : Type}
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    (blocks : Akita.Replay.Blocks30 r Coord)
    {t count L B C S D : ℕ}
    (pub : (Fin 2048 → Fin count → AjtaiSetupV1.Rejection.Word) → Akita.Replay.Public)
    (commitments : Akita.Extract.Prefix (Akita.Key30.Wire r K)
          (Option Coord → Akita.Replay.CodeSlot K)
          (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) → (g : Fin 2) →
        ((Akita.Key30.root r).shape g.succ).Payload)
    (head : Akita.Key30.Wire r K → FinalAkita.First logicalWidth publicFits)
    (A : (Fin 2048 → Fin count → AjtaiSetupV1.Rejection.Word) → FinalKey30.Interleaved
          {a : Akita.Extract.Address (Akita.Key30.Wire r K)
              (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) //
            a.rest.length < FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape}
          (Option Coord → Akita.Replay.CodeSlot K)
          (Akita.Extract.Address (Akita.Key30.Wire r K)
            (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t))
          (Fin 4 → F) (Akita.Replay.Sponge.Base L B C) (Akita.Replay.Sponge.Y S C)
          (Akita.Replay.Sponge.Str D) (Akita.Replay.Bytes 32)
          ((ℕ → Akita.Key30.Wire r K) × ByteArray))
    (premises : FinalVerifier.Premises setup packageWidths)
    (keyBlocks : setup.keyBlocks = 524288)
    (coords : 40 ≤ Fintype.card Coord)
    (early : ∀ anchor, commitments anchor 0 = commitments (anchor.take 0) 0)
    (apart : blocks.Apart)
    {zMax rice : ℕ}
    (layout : ∀ streams, (pub streams).layout = Akita.Replay.layout30 r zMax rice)
    (rootShape : ∀ streams, (pub streams).root = Akita.Replay.root30 r)
    (inside : 586 < t)
    (enough : Akita.Replay.Setup.pageSize ≤ count)
    (sizes : Akita.Replay.drawBytes30 ≤ C)
    (three : 3 ≤ S)
    (fits : 4128 ≤ D)
    {tables sessions queries digests : ℕ}
    (bounded : ∀ streams, (A streams).Bound tables sessions queries digests)
    {budget : ℕ}
    (positive : 0 < budget) :
    𝔼 streams : Fin 2048 → Fin count → AjtaiSetupV1.Rejection.Word,
      𝔼 T : Akita.Extract.Address (Akita.Key30.Wire r K)
          (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) →
        Option Coord → Akita.Replay.CodeSlot K,
      𝔼 H : Akita.Extract.Address (Akita.Key30.Wire r K)
            (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) → Fin 4 → F,
        𝔼 fs : Akita.Replay.Sponge.Base L B C → Akita.Replay.Sponge.Y S C,
          𝔼 hash : Akita.Replay.Sponge.Str D → Akita.Replay.Bytes 32,
            (if Akita.Extract.Compose.Ran
                  (FinalAkita.compose (FinalCommon.laidSetup setup shape) packageWidths step control
                    shape Akita.Extract.Page.read head
                    (FinalKey30.Opening.bound setup
                      (FinalKey30.joinOpening shape member
                        ((pub streams).withSetup r (Akita.Replay.paged streams)) blocks commitments
                        (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586))))
                  ((FinalCommon.laidSetup setup shape).verifier shape)
                  (FinalKey30.joinOpening shape member
                    ((pub streams).withSetup r (Akita.Replay.paged streams)) blocks commitments
                    (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape +
                      586)).tower.commit
                  (FinalKey30.joinOpening shape member
                    ((pub streams).withSetup r (Akita.Replay.paged streams)) blocks commitments
                    (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape +
                      586)).tower.value
                  (FinalKey30.joinOpening shape member
                    ((pub streams).withSetup r (Akita.Replay.paged streams)) blocks commitments
                    (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape +
                      586)).tower.place
                  (FinalKey30.pointOf (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape)
                    shape)
                    ((A streams).eval (fun point => T point.val) H fs hash).1 T) ∧
                Akita.Replay.verifyOpen
                  ((@Akita.Replay.pubOf30 K _ _ FinalCommon.instDegree2K r
                    ((pub streams).withSetup r (Akita.Replay.paged streams)) _ _
                    (FinalKey30.sessionOf
                      (FinalKey30.finalRoot_pos (FinalCommon.laidSetup setup shape) shape) H)
                    (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape)
                    (FinalKey30.pointOf (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape)
                      shape)
                      ((A streams).eval (fun point => T point.val) H fs hash).1 T)).withOracles fs
                        hash)
                  ((A streams).eval (fun point => T point.val) H fs hash).2 = .verdict .accept
              then (1 : ℝ) else 0) ≤
      (𝔼 streams : Fin 2048 → Fin count → AjtaiSetupV1.Rejection.Word,
        𝔼 table : Akita.Extract.Address (Akita.Key30.Wire r K)
            (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) →
          Option Coord → Akita.Replay.CodeSlot K,
        Finset.expect (@Finset.univ (Akita.Replay.Sponge.Base L B C ⊕
                Akita.Extract.Address (Akita.Key30.Wire r K)
                  (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) →
              Akita.Replay.Sponge.Y S C × (Option Coord → Akita.Replay.CodeSlot K))
            (FinalKey30.jointTables _ _)) fun aux =>
          𝔼 hashJ : Akita.Replay.Sponge.Str D ⊕ Akita.Extract.Address (Akita.Key30.Wire r K)
                (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) →
              Akita.Replay.Bytes 32 × (Fin 4 → F),
            𝔼 tape : Checkpoint.Tape (Akita.Extract.Address (Akita.Key30.Wire r K)
                (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t))
                (Option Coord) (Akita.Replay.CodeSlot K) budget
                (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t),
              (if Akita.Extract.Compose.Ran
                    (FinalAkita.compose (FinalCommon.laidSetup setup shape) packageWidths step
                      control shape Akita.Extract.Page.read head
                      (FinalKey30.Opening.bound setup
                        (FinalKey30.joinOpening shape member
                          ((pub streams).withSetup r (Akita.Replay.paged streams)) blocks
                          commitments
                          (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586))))
                    ((FinalCommon.laidSetup setup shape).verifier shape)
                    (FinalKey30.joinOpening shape member
                      ((pub streams).withSetup r (Akita.Replay.paged streams)) blocks commitments
                      (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape +
                        586)).tower.commit
                    (FinalKey30.joinOpening shape member
                      ((pub streams).withSetup r (Akita.Replay.paged streams)) blocks commitments
                      (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape +
                        586)).tower.value
                    (FinalKey30.joinOpening shape member
                      ((pub streams).withSetup r (Akita.Replay.paged streams)) blocks commitments
                      (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape +
                        586)).tower.place
                    (FinalKey30.simPoint setup shape member
                      ((pub streams).withSetup r (Akita.Replay.paged streams)) blocks (A streams)
                      table aux hashJ) ∧
                  Akita.Replay.verifyOpen
                    ((FinalKey30.simPub setup shape member
                      ((pub streams).withSetup r (Akita.Replay.paged streams)) blocks (A streams)
                      table aux
                        hashJ).withOracles
                      (FinalKey30.jointFs setup shape member
                        ((pub streams).withSetup r (Akita.Replay.paged streams)) blocks (A streams)
                        table aux hashJ)
                      (fun x => (hashJ (.inl x)).1))
                    (FinalKey30.jointOut setup shape (A streams)
                      (FinalKey30.jointSeen setup shape member
                        ((pub streams).withSetup r (Akita.Replay.paged streams)) blocks (A streams)
                        table aux hashJ)
                      hashJ).2 = .verdict .accept ∧
                  RunCompleteness.Verifies setup.ajtai setup.circuitKeys step packageWidths control
                    (head (FinalCommon.played
                      (FinalKey30.jointProver setup shape member
                        ((pub streams).withSetup r (Akita.Replay.paged streams)) blocks (A streams)
                        aux hashJ)
                      table).first).statement
                    (FinalKey30.Opening.proof setup packageWidths step control
                      Akita.Extract.Page.read head
                      (FinalKey30.joinOpening shape member
                        ((pub streams).withSetup r (Akita.Replay.paged streams)) blocks commitments
                        (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586))
                      (FinalKey30.joinTower_shared member
                        ((pub streams).withSetup r (Akita.Replay.paged streams)) blocks
                        (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) _)
                      (FinalKey30.jointProver setup shape member
                        ((pub streams).withSetup r (Akita.Replay.paged streams)) blocks (A streams)
                        aux hashJ) budget
                      table tape)
                then (1 : ℝ) else 0)) +
        (((tables + queries + FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 587 :
                ℕ) + 1) *
              (FinalVerifier.Setup.runCost (FinalCommon.laidSetup setup shape) shape +
                (1622923 / (4096 * Fintype.card K) +
                  ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
                    (1 / (fieldModulus : ℝ) ^ 2))) +
            ((tables + queries + FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape +
                587 : ℕ) + 1) *
              (2 + (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃) : ℕ) / budget +
            (∑ i, 𝔼 M : Matrix (Fin ((Akita.Key30.views r).get i).rows)
                  (Fin ((Akita.Key30.views r).get i).cols)
                  (Akita.Rq ((Akita.Key30.views r).get i).degree),
                𝔼 coins : (Fin (2048 * Akita.Replay.Setup.pageSize) → Akita.Zq) ×
                    (Akita.Replay.StreamIndex count 2048 ×
                      FinalKey30.JointCoins30 r Coord t L B C S D
                        (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape) budget),
                  (if (Akita.Setup.embedded
                      (Akita.Key30.views_fits member Akita.Replay.pages30_large)
                      (FinalKey30.jointFinder30 setup packageWidths step control shape member
                        blocks pub commitments head A layout budget) i M coins).isSome
                    then (1 : ℝ) else 0)) +
            (((sessions + digests + 3 : ℕ) : ℝ) *
              ((((sessions + digests + 3) + 2 * (tables + queries +
                  FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 587) : ℕ) : ℝ) /
                Fintype.card (Akita.Replay.Bytes 32)) +
            (((sessions + 1).choose 2 + (sessions + 1) * (queries + 587) : ℕ) : ℝ) /
              (fieldModulus : ℝ) ^ 4)) +
        (2048 : ℕ) * ((count.choose (count - Akita.Replay.Setup.pageSize + 1) : ℝ) *
          ((AjtaiSetupV1.Rejection.wordCount - fieldModulus : ℕ) : ℝ) ^
            (count - Akita.Replay.Setup.pageSize + 1) /
          (AjtaiSetupV1.Rejection.wordCount : ℝ) ^ (count - Akita.Replay.Setup.pageSize + 1)) :=
  FinalKey30.key30_final_interleaved_paged setup packageWidths step control shape member blocks pub
    commitments head A premises keyBlocks coords early apart layout rootShape inside enough sizes
    three fits bounded positive

/-- The link to the seed of the event of `key30_final_bytes_paged_real` and of
`key30_final_interleaved_paged`, for a row `r` of `crates/ns-compress/artifacts/key30.aks` and one
claim shape (Akita Section 4.3 with (36), Lemma 9.1 and Theorem 10.46, ePrint 2026/1983, revision of
2026-11-23; `SPEC.md` Algorithm 10). For the fixed public input `base`, each session function, all
transcripts `point₀` and `point` and each proof: the checks before the batching root pass on
`point₀` and `Replay.verifyOpen` accepts, for the setup `base.withSetup r (Replay.seedFlat30
base.seed)`, exactly when the checks pass for `base.withArray wide`, with the expansion `wide` of
the seed as the setup array, and `Replay.verifyProof`, which reads the seed, accepts for the public
input `Replay.pubOf30` of `base` and `point`. `Replay.seedFlat30 base.seed` is `Replay.paged` of the
first 4160 words of the SHAKE256 stream of each of the 2048 pages of the seed, so it is the setup
vector of the two bounds at these streams. `found`: `Replay.Setup.expand` gives the `2^23` elements
for the seed. `registered`, `size`, `canonical`: the setup rows of `base` are 32 canonical words,
  and
their payload is the Lean commitment of the setup prefix of the seed (the open premise of Akita
Lemma 9.1). The executed run `tests/AkitaSound30Run.lean` executes `found`, `size` and `canonical`
for the seed and the rows of the two proof vectors. The statement has no probability: the streams of
one seed are fixed words, and they are uniform only by `[KECCAK]`. The other limits are those of
`Claims.AkitaSound30.key30_verify_seed`. -/
theorem key30_final_seed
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
    {total L B C S D : ℕ}
    (commitments : Akita.Extract.Prefix (Akita.Key30.Wire r K) (Option Coord →
      Akita.Replay.CodeSlot K) total →
          (g : Fin 2) → ((Akita.Key30.root r).shape g.succ).Payload)
    (head : Akita.Key30.Wire r K → FinalAkita.First logicalWidth publicFits)
    {zMax rice : ℕ}
    (layout : base.layout = Akita.Replay.layout30 r zMax rice)
    {wide : Array Akita.Replay.Fq}
    (found : Akita.Replay.Setup.expand base.seed (2 ^ Akita.Key30.setupVars) = some wide)
    (registered : Akita.Replay.Registered30 r base.sealed)
    (size : base.setupRows.size = 32)
    (canonical : ∀ a ∈ base.setupRows, a.word.toNat < fieldModulus)
    (session : Akita.Extract.Prefix (Akita.Key30.Wire r K) (Option Coord → Akita.Replay.CodeSlot K)
      total →
          ByteArray)
    (point₀ point : Akita.Extract.Prefix (Akita.Key30.Wire r K)
          (Option Coord → Akita.Replay.CodeSlot K) total)
    (fs : Akita.Replay.Sponge.Base L B C → Akita.Replay.Sponge.Y S C)
    (hash : Akita.Replay.Sponge.Str D → Akita.Replay.Bytes 32)
    (proof : ByteArray) :
    (Akita.Extract.Compose.Ran
          (FinalAkita.compose (FinalCommon.laidSetup setup shape) packageWidths step control shape
            Akita.Extract.Page.read head
            (FinalKey30.Opening.bound setup
              (FinalKey30.joinOpening shape member
                (base.withSetup r (Akita.Replay.seedFlat30 base.seed)) blocks commitments
                (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586))))
          ((FinalCommon.laidSetup setup shape).verifier shape)
          (FinalKey30.joinOpening shape member
            (base.withSetup r (Akita.Replay.seedFlat30 base.seed)) blocks commitments
            (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.commit
          (FinalKey30.joinOpening shape member
            (base.withSetup r (Akita.Replay.seedFlat30 base.seed)) blocks commitments
            (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.value
          (FinalKey30.joinOpening shape member
            (base.withSetup r (Akita.Replay.seedFlat30 base.seed)) blocks commitments
            (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.place
          point₀ ∧
        Akita.Replay.verifyOpen
          ((@Akita.Replay.pubOf30 K _ _ FinalCommon.instDegree2K r
            (base.withSetup r (Akita.Replay.seedFlat30 base.seed)) _ _ session
            (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape) point).withOracles fs
            hash)
          proof = .verdict .accept) ↔
      (Akita.Extract.Compose.Ran
          (FinalAkita.compose (FinalCommon.laidSetup setup shape) packageWidths step control shape
            Akita.Extract.Page.read head
            (FinalKey30.Opening.bound setup
              (FinalKey30.joinOpening shape member (base.withArray wide) blocks commitments
                (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586))))
          ((FinalCommon.laidSetup setup shape).verifier shape)
          (FinalKey30.joinOpening shape member (base.withArray wide) blocks commitments
            (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.commit
          (FinalKey30.joinOpening shape member (base.withArray wide) blocks commitments
            (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.value
          (FinalKey30.joinOpening shape member (base.withArray wide) blocks commitments
            (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.place
          point₀ ∧
        Akita.Replay.verifyProof
          ((@Akita.Replay.pubOf30 K _ _ FinalCommon.instDegree2K r base _ _ session
            (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape) point).withOracles fs
            hash)
          proof = .verdict .accept) :=
  FinalKey30.final_event_seed setup packageWidths step control shape member blocks commitments head
    base layout found registered size canonical session point₀ point fs hash proof

/-- The setup premises of the claims for `crates/ns-compress/artifacts/key30.aks` from one closed
Boolean on the verification key, for each row `r` of the file (Akita Lemma 9.1 with the honest
commitment algorithm of Section 4.5, and Section 4.3 with (35) and (36), ePrint 2026/1983, revision
of 2026-11-23). `check`: `Replay.keyCheck30` is true for the seed and the setup rows of the key. The
Boolean expands the seed to `2^23` elements, commits to them with the Lean algorithm, and compares
the 32 words of the payload with the setup rows. `Replay.keyCheck30_iff` states that it is true
exactly when the seed expands, the setup rows satisfy `Replay.Registered30` for the seed, and they
are 32 canonical words, so `check` has no other condition. The results: the seed expands to `wide`
(the premise `found`), and `Replay.KeyFacts30` holds for the public input that reads its setup from
the seed (`base.sealed`) and for the public input with `wide` as its setup array. `KeyFacts30` has
the premises `registered`, `size`, `canonical`, `terminalSetup` and `expanded` of the claims. One
Boolean gives the facts for the two rows. `check` is a premise: the kernel does not evaluate the
Boolean, and the executed run `tests/AkitaKey30Run.lean` evaluates it on
`crates/ns-compress/artifacts/key30.vk`. -/
theorem key30_key_check
    {r : Akita.Key30.Row}
    (member : r ∈ Akita.Key30.rows)
    (base : Akita.Replay.Public)
    {zMax rice : ℕ}
    (layout : base.layout = Akita.Replay.layout30 r zMax rice)
    (check : Akita.Replay.keyCheck30 base.seed base.setupRows = true) :
    ∃ wide, Akita.Replay.Setup.expand base.seed (2 ^ Akita.Key30.setupVars) = some wide ∧
      Akita.Replay.KeyFacts30 r base.sealed ∧ Akita.Replay.KeyFacts30 r (base.withArray wide) :=
  Akita.Replay.registered30_of_check member base layout check

/-- `key30_final_seed` for a verification key that passes the check `Replay.keyCheck30` (`check`), in
place of the four premises `found`, `registered`, `size` and `canonical`: the byte verifier
`Replay.verifyOpen` of `key30_final_bytes_paged_real` and `key30_final_interleaved_paged`, at the
SHAKE256 page streams of the seed of the fixed public input `base`, is `Replay.verifyProof`, which
reads the seed, for each session function, each transcript `point` and each proof. The setup of the
two experiments at these streams is the same on the two sides, so the checks before the batching
root are the same checks, and the events of the two bounds are events of `Replay.verifyProof`. The
statement has no probability: the streams of one seed are fixed words, and they are uniform only by
`[KECCAK]`. The other limits are those of `key30_final_seed`. -/
theorem key30_final_check
    {r : Akita.Key30.Row}
    (member : r ∈ Akita.Key30.rows)
    (base : Akita.Replay.Public)
    {Reply : Type}
    {total L B C S D : ℕ}
    {zMax rice : ℕ}
    (layout : base.layout = Akita.Replay.layout30 r zMax rice)
    (check : Akita.Replay.keyCheck30 base.seed base.setupRows = true)
    (session : Akita.Extract.Prefix (Akita.Key30.Wire r K) Reply total → ByteArray)
    (root : ℕ)
    (point : Akita.Extract.Prefix (Akita.Key30.Wire r K) Reply total)
    (fs : Akita.Replay.Sponge.Base L B C → Akita.Replay.Sponge.Y S C)
    (hash : Akita.Replay.Sponge.Str D → Akita.Replay.Bytes 32)
    (proof : ByteArray) :
    Akita.Replay.verifyOpen
        ((@Akita.Replay.pubOf30 K _ _ FinalCommon.instDegree2K r
          (base.withSetup r (Akita.Replay.seedFlat30 base.seed)) _ _ session root
          point).withOracles fs hash) proof =
      Akita.Replay.verifyProof
        ((@Akita.Replay.pubOf30 K _ _ FinalCommon.instDegree2K r base _ _ session root
          point).withOracles fs hash) proof :=
  FinalKey30.final_verify_check member base layout session root point fs hash proof check

end NightstreamFPrime.Claims.AkitaSeed30
