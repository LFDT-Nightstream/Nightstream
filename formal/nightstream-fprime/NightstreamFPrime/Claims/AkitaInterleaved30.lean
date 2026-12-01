import NightstreamFPrime.Export.BoundedDepth.FinalKey30InterleavedBound

/-! # Claims: the joined bound of the final verifier for `key30.aks` for an interleaved adversary

The bound of the final verifier over the schedule file `crates/ns-compress/artifacts/key30.aks` of
the shipped key of `2^19` blocks with the Lean byte verifier of its Akita opening, for each of the
two rows of the file, for an adversary that queries its oracles in any order (Akita, ePrint
2026/1983, revision of 2026-11-23, Theorem 10.17 in the form (161), Lemma 9.1, Lemma 10.20, Lemma
10.47 with (212) and (213), and Section 10.3; `SPEC.md` Algorithm 10 and section 9;
`SECURITY_MODEL.md` adversary 6 and trust item 7; `decisions/akita-compression.md`, difference
(a)). The pointwise join and the bounds for a sequential adversary are in `Claims.AkitaJoin30`.

- The adversary is one algorithm `Export.BoundedDepth.FinalKey30.Interleaved` with four oracles in
  any order: the table `T` of the final verifier at the stages before the batching root, the
  session oracle `H`, the Keccak sponge and the digest function. It makes at most `Q_T`, `Q_P`, `Q`
  and `Q_dig` queries to them, and it gives the messages of the compression transcript and the
  bytes. `Export.BoundedDepth.FinalKey30.Interleaved.four_bound` is a closed instance of the class.
- The session is `Export.BoundedDepth.FinalKey30.sessionOf`: the 88 session bytes of `ns-compress`
  for the answer of `H` at the view `Export.BoundedDepth.FinalKey30.viewAt` of the stage input of
  the batching root. The view has the messages before the root, and of the root message only the
  part that `Export.BoundedDepth.FinalKey30.normalWire` keeps (the statement, the cells and the
  nonce). `H` is a uniform function: this is the reading of `[SPONGE]` under `[P2-PERM]` for the
  lanes 0 to 3 of the Poseidon2 state after the last absorb. No theorem joins `H` to
  `Export.BoundedDepth.CompressionSponge.finalState` of the Poseidon2 transcript.
- The bound has a session term and a digest term. The count `Q_T + Q + s₀ + 587` is a sum, which
  is weaker than the count `max (Q_T + 1) (Q + 587)` of the sequential claims, and the digest term
  is weaker than the digest term of the sequential claims.
- Limits that stay from `Claims.AkitaJoin30.key30_final_bytes_knowledge_real`: the byte verifier
  is `Spec.Compression.Akita.Replay.verifyOpen` on the setup array of the public input
  (`Claims.AkitaSeed30` has this bound for uniform page streams that the adversary reads, and the
  link to the seed); `Spec.Compression.Akita.Replay.Registered30` is open; the wire type is
  `Spec.Compression.Akita.Key30.Wire r K` and the reader is
  `Spec.Compression.Akita.Extract.Page.read`; the message at the batching root has the first
  Akita page and the cells of the last compression message, which are separate byte strings in
  `ns-compress`; `premises` comes only from the capacity facts of the packages
  (`Export.BoundedDepth.Shipped.packageSetup_premises`), which Lean does not prove; and no theorem
  gives an adversary whose event has a probability that is not zero. The setup is fixed, so the
  Module-SIS term is the expected `breakChance`, on which Lean gives no bound. -/

namespace NightstreamFPrime.Claims.AkitaInterleaved30

open Spec Spec.Compression Lifecycle Lifecycle.BoundedDepth Export.BoundedDepth
open scoped BigOperators Spec.FieldExtensionRing Spec.Compression.Production FinalCommonAlgebra
attribute [local instance low] Classical.propDecidable

/-- Soundness of the final verifier over `crates/ns-compress/artifacts/key30.aks` with the Lean
byte verifier of its Akita opening, for a row `r` of the file and one claim shape, for an
INTERLEAVED adversary, in the real experiment, in the knowledge form (`SPEC.md` Algorithm 10;
Akita, ePrint 2026/1983, revision of 2026-11-23, Theorem 10.17 in the form (161), Lemma 9.1, Lemma
10.20, Lemma 10.47 with (212) and (213), and Section 10.3; `SECURITY_MODEL.md`, `[SPONGE]` under
`[P2-PERM]`, `[KECCAK]`, `[MSIS]`). The adversary `A` is one algorithm with four oracles in any
order: the table `T` of the final verifier at the keys of the stages before the batching root
`s₀ = FinalKey30.finalRoot`, the session oracle `H`, the Keccak sponge `fs` and the digest function
`hash`. It makes at most `Q_T = tables`, `Q_P = sessions`, `Q = queries` and `Q_dig = digests`
queries to them (`bounded`), and it gives the messages `w` of the compression transcript and the
bytes. The session is the answer of `H` at the view `FinalKey30.viewAt` of the stage input `p` of
`s₀` of the transcript of `w`: the messages before the root, and of the root message only what
`FinalKey30.normalWire` keeps. `H` is uniform: this is the reading of `[SPONGE]` under
`[P2-PERM]`, and no theorem joins `H` to `CompressionSponge.finalState` of the Poseidon2
transcript. With four uniform tables `T`, `H`, `fs` and `hash`, the probability that the final
verifier passes the checks before the batching root on `p` (`Compose.Ran`) and `Replay.verifyOpen`
accepts the bytes for `Replay.pubOf30 r base (FinalKey30.sessionOf one H) s₀ p` is at most the sum
of six numbers, with `Q' = Q_T + Q + s₀ + 587`. The first number is the probability, in the joint
recording prover `FinalKey30.jointProver` with a uniform table, a uniform `aux`, a uniform pair of
digest oracles and a uniform tape, that these checks pass, the byte verifier accepts and the proof
`FinalKey30.Opening.proof` of the extractor satisfies `Verifies` for the statement of the first
message. It is not a small term: it is the event in which the extractor gives a proof. The second
and third numbers are `(Q' + 1)·(runCost + 1622923/(4096·|K|) + (1179 + B)/q²)` and
`(Q' + 1)·(1190 + B)/budget`, with `B = B_1 + B_2 + B_3`, so the factor `Q' + 1` also multiplies
`runCost`. The fourth number is the expected `FinalKey30.Opening.breakChance` over `aux` and the
digest oracles: the probability that the extractor returns a solution of Module-SIS (`[MSIS]`), on
which Lean gives no bound. The fifth number is the digest term
`(Q_P + Q_dig + 3)·(Q_P + Q_dig + 3 + 2·Q')/2^256`. The sixth number is the session term
`(C(Q_P + 1, 2) + (Q_P + 1)·(Q + 587))/q^4`: two inputs of `H` with one answer, or a first answer
of `H` that is the session of an earlier sponge query. The count `Q'` is a sum, which is weaker
than the count `max (Q_T + 1) (Q + 587)` of `Claims.AkitaJoin30.key30_final_bytes_knowledge_real`,
and the digest term is weaker than its digest term `(C(Q_dig + 2, 2) + 2·(Q + 587)·(Q_dig + 2))/2^256`.
Limits: the verifier is `verifyOpen` on the setup array of `base`, not `Replay.verifyProof` on the
seed (`Claims.AkitaSeed30.key30_final_interleaved_paged` is the form for uniform page streams); the
message at the batching root has the first Akita page and the cells of the last
compression message, which are separate byte strings in `ns-compress`; the wire type is
`Key30.Wire r K` and the reader is `Page.read`; the bound has no term for the three commitment
digests; and no theorem gives an adversary whose event has a probability that is not zero. Open
premise: `registered`, the premise of Akita Lemma 9.1 that the setup rows of `base` are the Lean
commitment of the setup prefix. `premises` takes the place of `rows`, `exports` and `complete` of
`key30_final_bytes_knowledge_real` (`FinalRows.premises_of_rows` gives it from them, and
`Shipped.packageSetup_premises` from the capacity facts of the packages, which Lean does not prove).
`FinalKey30.final30_guard` gives closed values of `layout`, `terminalSetup`, `expanded`,
`rootShape`, `registered`, `apart`, `coords`, `early`, `inside`, `sizes`, `three`, `fits` and
`positive`, and `FinalKey30.Interleaved.four_bound` gives a closed value of `bounded`. -/
theorem key30_final_interleaved_knowledge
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
    {t L B C S D : ℕ}
    (commitments : Akita.Extract.Prefix (Akita.Key30.Wire r K)
          (Option Coord → Akita.Replay.CodeSlot K)
          (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) → (g : Fin 2) →
        ((Akita.Key30.root r).shape g.succ).Payload)
    (head : Akita.Key30.Wire r K → FinalAkita.First logicalWidth publicFits)
    (A : FinalKey30.Interleaved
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
    {tables sessions queries digests : ℕ}
    (bounded : A.Bound tables sessions queries digests)
    {budget : ℕ}
    (positive : 0 < budget) :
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
                      (FinalKey30.joinOpening shape member base blocks commitments
                        (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586))))
                  ((FinalCommon.laidSetup setup shape).verifier shape)
                  (FinalKey30.joinOpening shape member base blocks commitments
                    (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.commit
                  (FinalKey30.joinOpening shape member base blocks commitments
                    (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.value
                  (FinalKey30.joinOpening shape member base blocks commitments
                    (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586)).tower.place
                  (FinalKey30.pointOf (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape)
                    (A.eval (fun point => T point.val) H fs hash).1 T) ∧
                Akita.Replay.verifyOpen
                  ((@Akita.Replay.pubOf30 K _ _ FinalCommon.instDegree2K r base _ _
                    (FinalKey30.sessionOf
                      (FinalKey30.finalRoot_pos (FinalCommon.laidSetup setup shape) shape) H)
                    (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape)
                    (FinalKey30.pointOf (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape)
                      (A.eval (fun point => T point.val) H fs hash).1 T)).withOracles fs hash)
                  (A.eval (fun point => T point.val) H fs hash).2 = .verdict .accept
              then (1 : ℝ) else 0) ≤
      (𝔼 table : Akita.Extract.Address (Akita.Key30.Wire r K)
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
                        (FinalKey30.joinOpening shape member base blocks commitments
                          (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586))))
                    ((FinalCommon.laidSetup setup shape).verifier shape)
                    (FinalKey30.joinOpening shape member base blocks commitments
                      (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape +
                        586)).tower.commit
                    (FinalKey30.joinOpening shape member base blocks commitments
                      (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape +
                        586)).tower.value
                    (FinalKey30.joinOpening shape member base blocks commitments
                      (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape +
                        586)).tower.place
                    (FinalKey30.simPoint setup shape member base blocks A table aux hashJ) ∧
                  Akita.Replay.verifyOpen
                    ((FinalKey30.simPub setup shape member base blocks A table aux
                        hashJ).withOracles
                      (FinalKey30.jointFs setup shape member base blocks A table aux hashJ)
                      (fun x => (hashJ (.inl x)).1))
                    (FinalKey30.jointOut setup shape A
                      (FinalKey30.jointSeen setup shape member base blocks A table aux hashJ)
                      hashJ).2 = .verdict .accept ∧
                  RunCompleteness.Verifies setup.ajtai setup.circuitKeys step packageWidths control
                    (head (FinalCommon.played
                      (FinalKey30.jointProver setup shape member base blocks A aux hashJ)
                      table).first).statement
                    (FinalKey30.Opening.proof setup packageWidths step control
                      Akita.Extract.Page.read head
                      (FinalKey30.joinOpening shape member base blocks commitments
                        (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586))
                      (FinalKey30.joinTower_shared member base blocks
                        (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) _)
                      (FinalKey30.jointProver setup shape member base blocks A aux hashJ) budget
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
            (Finset.expect (@Finset.univ (Akita.Replay.Sponge.Base L B C ⊕
                Akita.Extract.Address (Akita.Key30.Wire r K)
                  (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) →
              Akita.Replay.Sponge.Y S C × (Option Coord → Akita.Replay.CodeSlot K))
                (FinalKey30.jointTables _ _)) fun aux =>
              𝔼 hashJ : Akita.Replay.Sponge.Str D ⊕ Akita.Extract.Address (Akita.Key30.Wire r K)
                    (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) →
                  Akita.Replay.Bytes 32 × (Fin 4 → F),
                FinalKey30.Opening.breakChance setup packageWidths step control
                  Akita.Extract.Page.read head
                  (FinalKey30.joinOpening shape member base blocks commitments
                    (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 586))
                  (FinalKey30.joinTower_shared member base blocks
                    (FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + t) _)
                  (FinalKey30.jointProver setup shape member base blocks A aux hashJ) budget) +
            ((sessions + digests + 3 : ℕ) : ℝ) *
              ((((sessions + digests + 3) + 2 * (tables + queries +
                  FinalKey30.finalRoot (FinalCommon.laidSetup setup shape) shape + 587) : ℕ) : ℝ) /
                Fintype.card (Akita.Replay.Bytes 32)) +
            (((sessions + 1).choose 2 + (sessions + 1) * (queries + 587) : ℕ) : ℝ) /
              (fieldModulus : ℝ) ^ 4) :=
  FinalKey30.key30_final_bytes_knowledge_interleaved setup packageWidths step control shape member
    base blocks commitments head A premises keyBlocks coords early apart layout
    terminalSetup expanded rootShape registered inside sizes three fits bounded positive

end NightstreamFPrime.Claims.AkitaInterleaved30
