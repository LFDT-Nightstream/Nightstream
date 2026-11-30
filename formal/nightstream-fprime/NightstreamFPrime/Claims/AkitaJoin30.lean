import NightstreamFPrime.Export.BoundedDepth.FinalKey30Join

/-! # Claims: the join of the byte verifier to the final verifier for `key30.aks`

The pointwise join of the Lean byte verifier of the Akita opening with the opening check of the
final verifier, for each of the two rows of the schedule file
`crates/ns-compress/artifacts/key30.aks` of the shipped key of `2^19` blocks (Akita, ePrint
2026/1983, revision of 2026-11-23, Section 9 with Lemma 9.1, and Section 10.3; `SPEC.md`
Algorithm 10 and section 9; `SECURITY_MODEL.md` adversary 6 and trust item 7). The claims of the
byte verifier are in `Claims.AkitaSound30`, and the claims of the final verifier are in
`Claims.AkitaKey30`.

- The join is pointwise: it is for one transcript and one proof, and it has no probability. No
  claim joins the bound of `Claims.AkitaSound30` with the bound of `Claims.AkitaKey30`.
- The verifier on bytes is the replay `Spec.Compression.Akita.Replay.runProof`, not the verifier
  `Spec.Compression.Akita.Replay.verifyProof`: Lean does not prove that the public input
  `Spec.Compression.Akita.Replay.pubOf30` passes the checks `Public.shaped` of the statement.
- The final verifier is `Export.BoundedDepth.FinalKey30.Opening.accepts` of one claim shape, for
  the wire type `Spec.Compression.Akita.Key30.Wire r K` and the reader
  `Spec.Compression.Akita.Extract.Page.read`. The claims of `Claims.AkitaKey30` are for each wire
  type and each reader, and no theorem shows that the messages of the compression transcript
  before the batching root fit this wire type.
- The session bytes of the public input are a free function of the transcript. Lean has no model
  of the link of the Poseidon2 transcript of the argument to the Keccak sponge of Akita.
- The commitment bytes of `pubOf30` are the Lean encoding
  `Spec.Compression.Akita.Replay.commitBytes30`: the header of the group of the base public input
  and the `le64` words of the payload. No result compares this encoding with `write_group` of the
  pinned Akita code (`akita-types/src/proof/commitment.rs`).
- Open premise: `Spec.Compression.Akita.Replay.Registered30`, the premise "correct
  preprocessing" of Akita Lemma 9.1: the setup rows of the base public input are the Lean
  commitment of the setup prefix.
- Guard against a vacuous statement: no theorem gives a transcript and bytes that satisfy all the
  hypotheses, because no theorem gives a proof that `runProof` accepts. The guard of the final
  chain is `Export.BoundedDepth.FinalKey30.joinGuard`: the opening of this claim with the block
  maps `Spec.Compression.Akita.Replay.guardBlocks30` and the commitments of the zero tables has
  the hypotheses `shared` and `Export.BoundedDepth.FinalKey30.Opening.Drawn` of
  `Claims.AkitaKey30.key30_verifier_sound` when the shape passes the layout (`laid`) and `W` has
  the variables of the row (`row`). -/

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
function, and Lean has no model of the link of the Poseidon2 transcript to the Keccak sponge;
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

end NightstreamFPrime.Claims.AkitaJoin30
