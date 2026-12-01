import NightstreamFPrime.Export.BoundedDepth.FinalKey30All

/-! # Claims: the final verifier over the Akita openings of the schedule `key30.aks`

The results for the final verifier over the Akita openings of the compressed proof under the
schedule file `crates/ns-compress/artifacts/key30.aks`, the file of the key of `2^19` blocks
(Akita, ePrint 2026/1983, revision of 2026-11-23, Section 9; `SPEC.md` Algorithm 10 and section 9;
`SECURITY_MODEL.md` adversary 6 and trust item 7). The claims for each schedule are in
`Claims.Akita`, the claims for the Lean verifier of the opening of one row are in
`Claims.AkitaOpening30`, and the claims for the byte verifier are in `Claims.AkitaSound30`.

- Model: the model of `Claims.Akita`. The answers of the stages are one uniform table on the keys
  of the stage inputs, with independent slots `Spec.Compression.Akita.Replay.CodeSlot K`. The
  verifier of the opening is the Lean verifier with an offloaded root and the fold decoders
  `slotDecode` of the code. It is not the verifier of the pinned Akita code.
- Bounds: Nightstream results, not Akita Theorem 10.46. One query returns all the slots of a key,
  and the paper counts a query for each indexed coordinate stream (Akita Section 10.3). The file
  has no `(λ_FS, Q_max)`. Each bound has the term `breakChance`, the probability that the
  extractor returns a solution of Module-SIS.
- Assumptions: `[MSIS]` and `[KECCAK]`. `key30_instances` and `key30_instance_list` give the
  instances of Module-SIS that `breakChance` is about, and Lean does not prove their hardness.
  `key30_instances_shared` gives a solution for the view of one setup vector of an instance of
  the 54 views of the row, when the matrices are these views.
- Setup: the hypothesis `shared` states that the matrices `A`, `B` and `D` of the root are the
  views of the setup prefix (Akita (35)). From it Lean proves the split of the public weight of
  the root into the setup part (Akita (132)) in the form of the pinned Akita code, with the
  factor `powerScale` (`Batch.codeScan`).
- The filters of the challenge families are the predicate of the pinned Akita code
  (`Spec.Compression.Akita.TrigTable.codeAccepts`), and the operator bound `Γ` is a theorem for
  it (`Spec.Compression.Akita.TrigTable.filtered_code`).
- Verifier keys: the claims are for the honest preprocessing (Akita Lemma 9.1). The key
  commitment and the commitment of the setup prefix are the outputs of the Lean commitment
  algorithm, so their decommitments are theorems. No result compares them with the bytes of
  `crates/ns-compress/artifacts/key30.vk`. -/

namespace NightstreamFPrime.Claims.AkitaKey30

open Spec Spec.Compression Lifecycle Lifecycle.BoundedDepth Export.BoundedDepth
open scoped BigOperators Spec.FieldExtensionRing Spec.Compression.Production FinalCommonAlgebra
attribute [local instance low] Classical.propDecidable

/-- Soundness of the final verifier with the Akita openings of
`crates/ns-compress/artifacts/key30.aks`, the file of the key of `2^19` blocks:
`Claims.Final.verifier_sound` in the game with Akita openings (Akita Theorem 10.17 with
Section 9). The claim is for each claim shape of the family and for the proof of zero steps, and
for the two rows of the file. The verifier is the Lean verifier `FinalKey30.finalAccepts`, not
the verifier of the pinned Akita code. For each prover with at most `Q` queries to the oracle,
the probability that the verifier accepts and no proof with witnesses satisfies `Verifies` is at
most the Nightstream bound `FinalKey30.shapesBound` (Bounds above): for each shape,
`(Q + 1)·(runCost + 1622923/(4096·q²) + (1179 + B_1 + B_2 + B_3)/q²) +
(Q + 1)·(1190 + B_1 + B_2 + B_3)/budget + breakChance`. Lean gives no bound on `breakChance`, the
probability that the extractor returns a solution of Module-SIS (`[MSIS]`). The verifier keys are
those of the honest preprocessing: the key commitment and the commitment of the setup prefix are
the outputs of the Lean commitment algorithm (`FinalKey30.Opening.keyCommit`,
`Spec.Compression.Akita.Key30.Tower.preprocessed`), and no result compares them with the bytes
of `key30.vk`. `drawn`: the hypotheses `FinalKey30.Opening.Drawn` on the stages and the slots of
the opening of each shape. `shared`: for each shape,
the matrices `A`, `B` and `D` of the root are the views of the setup prefix (Akita (35)), so Lean
proves the split (132) of the public weight of the root. -/
theorem key30_verifier_sound
    {logicalWidth : ℕ}
    {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
          Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth}
    {mode : FinalVerifier.Mode}
    (setup : FinalVerifier.Setup mode logicalWidth publicFits)
    (step : AppState → AppWitness → AppState)
    (control : AppState → AppWitness → Fin 2)
    {Wire : Type}
    {Coord : Type}
    {total : ℕ}
    (read : Akita.Extract.Reader Wire)
    (head : Wire → FinalAkita.First logicalWidth publicFits)
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    [nonemptyCoord : Nonempty Coord]
    {ι : Type}
    [fintypeι : Fintype ι]
    (kind : Wire → Option ι)
    (family : ι → FinalKey30.Opening logicalWidth publicFits Wire Coord total)
    (shared : ∀ (index : ι), (family index).tower.Shared)
    (prover : RandomOracle.OracleComp (Akita.Extract.Address Wire total) (Option Coord → Akita.Replay.CodeSlot K) (ℕ → Wire))
    [finiteWire : Finite Wire]
    {relation : ProductionKey.LogicalRelation logicalWidth publicFits}
    {cubeFits : Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth ≤ 2 ^ cubeVariables}
    (exports : TerminalBridge.Exports relation setup.ajtai setup.circuitKeys step cubeFits)
    (complete : StepExtend.Complete exports)
    (rows : ∀ (circuit : Fin 2),
          (setup.rows (↑circuit : ℕ)).matrices = (FinalRows.packageRows exports complete circuit).matrices)
    (blocks : setup.keyBlocks = 524288)
    (coords : 40 ≤ Fintype.card Coord)
    (drawn : ∀ (index : ι),
          FinalKey30.Opening.Drawn setup complete.packageWidth step control read head (family index)
            (shared index))
    {queries : ℕ}
    (bounded : prover.QueryBound queries)
    {budget : ℕ}
    (positive : 0 < budget) :
    (𝔼 table,
        if
            FinalKey30.finalAccepts setup complete.packageWidth step control read head kind family
                shared (FinalCommon.played prover table) ∧
              ¬∃ proof,
                  RunCompleteness.Verifies setup.ajtai setup.circuitKeys step complete.packageWidth
                    control (head (FinalCommon.played prover table).first).statement proof then
          1
        else 0) ≤
      FinalKey30.shapesBound setup complete.packageWidth step control read head family shared prover
        queries budget :=
  @NightstreamFPrime.Export.BoundedDepth.FinalKey30.verifier_sound_drawn logicalWidth publicFits mode setup
    step control Wire Coord total read head fintypeCoord decidableEqCoord nonemptyCoord ι fintypeι kind
    family shared prover finiteWire relation cubeFits exports complete rows blocks coords drawn queries
    bounded budget positive

/-- The final verifier with the Akita openings of `crates/ns-compress/artifacts/key30.aks`
against a false history: `Claims.Final.history_sound` in the game with Akita openings (Akita
Theorem 10.17 with Section 9). The model, the verifier and its keys of the honest preprocessing
are those of `key30_verifier_sound`: no result compares the keys with the bytes of `key30.vk`.
For each prover with at most `Q` queries, the probability that the verifier accepts
`(i, z0, zi)` and no `i` valid steps lead from `z0` to `zi` is at most `FinalKey30.shapesBound`
plus `IvcSecurity.walkBound` under `[HN-A1]`. `depthBound`: the prover controls the iteration of
its statement, and the claim is for provers whose accepted statement has an iteration of at most
`depth` for each table, as in `Claims.Final.history_sound`. Lean gives no bound on the term
`breakChance` of `shapesBound` (`[MSIS]`). -/
theorem key30_history_sound
    {logicalWidth : ℕ}
    {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
          Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth}
    {mode : FinalVerifier.Mode}
    (setup : FinalVerifier.Setup mode logicalWidth publicFits)
    (step : AppState → AppWitness → AppState)
    (control : AppState → AppWitness → Fin 2)
    {Wire : Type}
    {Coord : Type}
    {total : ℕ}
    (read : Akita.Extract.Reader Wire)
    (head : Wire → FinalAkita.First logicalWidth publicFits)
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    [nonemptyCoord : Nonempty Coord]
    {ι : Type}
    [fintypeι : Fintype ι]
    (kind : Wire → Option ι)
    (family : ι → FinalKey30.Opening logicalWidth publicFits Wire Coord total)
    (shared : ∀ (index : ι), (family index).tower.Shared)
    (prover : RandomOracle.OracleComp (Akita.Extract.Address Wire total) (Option Coord → Akita.Replay.CodeSlot K) (ℕ → Wire))
    [finiteWire : Finite Wire]
    {relation : ProductionKey.LogicalRelation logicalWidth publicFits}
    {cubeFits : Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth ≤ 2 ^ cubeVariables}
    (exports : TerminalBridge.Exports relation setup.ajtai setup.circuitKeys step cubeFits)
    (complete : StepExtend.Complete exports)
    (budget : ℕ)
    {Admitted : HyperNova.ReverseStages.NifsAdversary (IvcWalk.WalkAttempt logicalWidth publicFits) → Prop}
    {StageAdmitted : HyperNova.ReverseStages.Stage (IvcWalk.Visit logicalWidth publicFits)
            (IvcWalk.Answer logicalWidth publicFits) →
          Prop}
    {Efficient : (adversary :
            HyperNova.ReverseStages.NifsAdversary (IvcWalk.WalkAttempt logicalWidth publicFits)) →
          HyperNova.ReverseStages.NifsExtractor (IvcWalk.Answer logicalWidth publicFits) adversary → Prop}
    {error : HyperNova.ReverseStages.NifsAdversary (IvcWalk.WalkAttempt logicalWidth publicFits) → ℝ}
    (assumption : HyperNova.ReverseStages.Assumption1 (IvcWalk.WalkSucceeds setup.ajtai)
          (IvcWalk.WalkExtracted setup.ajtai) Admitted Efficient error)
    (closed : HyperNova.ReverseStages.Closed (IvcWalk.attemptOf setup.ajtai setup.circuitKeys exports)
          (IvcWalk.back setup.ajtai setup.circuitKeys exports) Admitted StageAdmitted Efficient)
    (rows : ∀ (circuit : Fin 2),
          (setup.rows (↑circuit : ℕ)).matrices = (FinalRows.packageRows exports complete circuit).matrices)
    (keysShaped : ∀ (key : Fin 2), List.length (setup.circuitKeys key).digest = 4)
    (blocks : setup.keyBlocks = 524288)
    (coords : 40 ≤ Fintype.card Coord)
    (drawn : ∀ (index : ι),
          FinalKey30.Opening.Drawn setup complete.packageWidth step control read head (family index)
            (shared index))
    {queries : ℕ}
    (bounded : prover.QueryBound queries)
    (positive : 0 < budget)
    (admitted : StageAdmitted
          (HyperNova.ReverseStages.Stage.start
            (IvcSecurity.walkAdversary
              (FinalKey30.adversary setup complete.packageWidth step control read head kind family shared
                prover budget))))
    (depth : ℕ)
    (depthBound : ∀ (table : Akita.Extract.Address Wire total → Option Coord → Akita.Replay.CodeSlot K),
          FinalKey30.finalAccepts setup complete.packageWidth step control read head kind family shared
              (FinalCommon.played prover table) →
            (head (FinalCommon.played prover table).first).statement.iteration ≤ depth) :
    (((FinalKey30.adversary setup complete.packageWidth step control read head kind family shared prover
                  budget).tape.toOuterMeasure :
            Set
                (FinalKey30.adversary setup complete.packageWidth step control read head kind family
                    shared prover budget).Tape →
              ENNReal)
          {sample |
            FinalKey30.FalseHistory setup complete.packageWidth step control read head kind family
              shared prover exports.program sample.1}).toReal ≤
      FinalKey30.shapesBound setup complete.packageWidth step control read head family shared prover
          queries budget +
        IvcSecurity.walkBound setup.ajtai setup.circuitKeys exports assumption closed
          (FinalKey30.adversary setup complete.packageWidth step control read head kind family shared
            prover budget)
          admitted depth :=
  @NightstreamFPrime.Export.BoundedDepth.FinalKey30.history_sound_drawn logicalWidth publicFits mode setup
    step control Wire Coord total read head fintypeCoord decidableEqCoord nonemptyCoord ι fintypeι kind
    family shared prover finiteWire relation cubeFits exports complete budget Admitted StageAdmitted
    Efficient error assumption closed rows keysShaped blocks coords drawn queries bounded positive
    admitted depth depthBound

/-- The knowledge form of `key30_history_sound`: `Claims.Final.history_knowledge` in the game
with the Akita openings of `crates/ns-compress/artifacts/key30.aks`. The probability that the
final verifier accepts and the witnesses that the reverse extractor returns are not a history of
the accepted statement is at most `FinalKey30.shapesBound` plus `IvcSecurity.walkBound` under
`[HN-A1]`. The verifier keys are those of the honest preprocessing of `key30_verifier_sound`, and
no result compares them with the bytes of `key30.vk`. `depthBound` is that of
`key30_history_sound`. Lean gives no bound on the term
`breakChance` of `shapesBound` (`[MSIS]`). -/
theorem key30_history_knowledge
    {logicalWidth : ℕ}
    {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
          Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth}
    {mode : FinalVerifier.Mode}
    (setup : FinalVerifier.Setup mode logicalWidth publicFits)
    (step : AppState → AppWitness → AppState)
    (control : AppState → AppWitness → Fin 2)
    {Wire : Type}
    {Coord : Type}
    {total : ℕ}
    (read : Akita.Extract.Reader Wire)
    (head : Wire → FinalAkita.First logicalWidth publicFits)
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    [nonemptyCoord : Nonempty Coord]
    {ι : Type}
    [fintypeι : Fintype ι]
    (kind : Wire → Option ι)
    (family : ι → FinalKey30.Opening logicalWidth publicFits Wire Coord total)
    (shared : ∀ (index : ι), (family index).tower.Shared)
    (prover : RandomOracle.OracleComp (Akita.Extract.Address Wire total) (Option Coord → Akita.Replay.CodeSlot K) (ℕ → Wire))
    [finiteWire : Finite Wire]
    {relation : ProductionKey.LogicalRelation logicalWidth publicFits}
    {cubeFits : Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth ≤ 2 ^ cubeVariables}
    (exports : TerminalBridge.Exports relation setup.ajtai setup.circuitKeys step cubeFits)
    (complete : StepExtend.Complete exports)
    (budget : ℕ)
    {Admitted : HyperNova.ReverseStages.NifsAdversary (IvcWalk.WalkAttempt logicalWidth publicFits) → Prop}
    {StageAdmitted : HyperNova.ReverseStages.Stage (IvcWalk.Visit logicalWidth publicFits)
            (IvcWalk.Answer logicalWidth publicFits) →
          Prop}
    {Efficient : (adversary :
            HyperNova.ReverseStages.NifsAdversary (IvcWalk.WalkAttempt logicalWidth publicFits)) →
          HyperNova.ReverseStages.NifsExtractor (IvcWalk.Answer logicalWidth publicFits) adversary → Prop}
    {error : HyperNova.ReverseStages.NifsAdversary (IvcWalk.WalkAttempt logicalWidth publicFits) → ℝ}
    (assumption : HyperNova.ReverseStages.Assumption1 (IvcWalk.WalkSucceeds setup.ajtai)
          (IvcWalk.WalkExtracted setup.ajtai) Admitted Efficient error)
    (closed : HyperNova.ReverseStages.Closed (IvcWalk.attemptOf setup.ajtai setup.circuitKeys exports)
          (IvcWalk.back setup.ajtai setup.circuitKeys exports) Admitted StageAdmitted Efficient)
    (rows : ∀ (circuit : Fin 2),
          (setup.rows (↑circuit : ℕ)).matrices = (FinalRows.packageRows exports complete circuit).matrices)
    (keysShaped : ∀ (key : Fin 2), List.length (setup.circuitKeys key).digest = 4)
    (blocks : setup.keyBlocks = 524288)
    (coords : 40 ≤ Fintype.card Coord)
    (drawn : ∀ (index : ι),
          FinalKey30.Opening.Drawn setup complete.packageWidth step control read head (family index)
            (shared index))
    {queries : ℕ}
    (bounded : prover.QueryBound queries)
    (positive : 0 < budget)
    (admitted : StageAdmitted
          (HyperNova.ReverseStages.Stage.start
            (IvcSecurity.walkAdversary
              (FinalKey30.adversary setup complete.packageWidth step control read head kind family shared
                prover budget))))
    (depth : ℕ)
    (depthBound : ∀ (table : Akita.Extract.Address Wire total → Option Coord → Akita.Replay.CodeSlot K),
          FinalKey30.finalAccepts setup complete.packageWidth step control read head kind family shared
              (FinalCommon.played prover table) →
            (head (FinalCommon.played prover table).first).statement.iteration ≤ depth) :
    (((↑(HyperNova.ReverseStages.reverseStages assumption closed
                      (IvcSecurity.walkAdversary
                        (FinalKey30.adversary setup complete.packageWidth step control read head kind
                          family shared prover budget))
                      admitted depth) :
                  HyperNova.ReverseStages.Stage (IvcWalk.Visit logicalWidth publicFits)
                    (IvcWalk.Answer logicalWidth publicFits)).tape.toOuterMeasure :
            Set
                (↑(HyperNova.ReverseStages.reverseStages assumption closed
                        (IvcSecurity.walkAdversary
                          (FinalKey30.adversary setup complete.packageWidth step control read head
                            kind family shared prover budget))
                        admitted depth) :
                    HyperNova.ReverseStages.Stage (IvcWalk.Visit logicalWidth publicFits)
                      (IvcWalk.Answer logicalWidth publicFits)).Tape →
              ENNReal)
          {tape |
            FinalKey30.AdviceFailure setup step control read head kind family shared prover exports
              complete budget assumption closed admitted depth tape}).toReal ≤
      FinalKey30.shapesBound setup complete.packageWidth step control read head family shared prover
          queries budget +
        IvcSecurity.walkBound setup.ajtai setup.circuitKeys exports assumption closed
          (FinalKey30.adversary setup complete.packageWidth step control read head kind family shared
            prover budget)
          admitted depth :=
  @NightstreamFPrime.Export.BoundedDepth.FinalKey30.history_knowledge_drawn logicalWidth publicFits mode setup
    step control Wire Coord total read head fintypeCoord decidableEqCoord nonemptyCoord ι fintypeι kind
    family shared prover finiteWire relation cubeFits exports complete budget Admitted StageAdmitted
    Efficient error assumption closed rows keysShaped blocks coords drawn queries bounded positive
    admitted depth depthBound

/-- The memory verifier with the Akita openings of `crates/ns-compress/artifacts/key30.aks`
against a false memory statement: `Claims.Final.memory_sound` in the game with Akita openings
(Akita Theorem 10.17 with Section 9). The model, the verifier and its keys of the honest
preprocessing are those of `key30_verifier_sound`: no result compares the keys with the bytes of
`key30.vk`. The prover names a memory statement with the law `claim` for each table
of the oracle. Over the walk's `S_max · N` stages, the probability that the verifier accepts
`(i, z0, zi)`, the checks of SPEC.md Algorithm 8 hold, and the decoded history does not attest
the memory statement is at most `FinalKey30.shapesBound` plus the terms of
`Claims.Nebula.memory_sound`: `IvcSecurity.walkBound` under `[HN-A1]`, the state-link and chain
collision masses, and the memory-round error. The checks of Algorithm 8 bound the iteration by
`S_max · N`, so no premise bounds it. Lean gives no bound on the term `breakChance` of
`shapesBound` (`[MSIS]`). -/
theorem key30_memory_sound
    {logicalWidth : ℕ}
    {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
          Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth}
    {mode : FinalVerifier.Mode}
    (setup : FinalVerifier.Setup mode logicalWidth publicFits)
    (step : AppState → AppWitness → AppState)
    (control : AppState → AppWitness → Fin 2)
    {Wire : Type}
    {Coord : Type}
    {total : ℕ}
    (read : Akita.Extract.Reader Wire)
    (head : Wire → FinalAkita.First logicalWidth publicFits)
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    [nonemptyCoord : Nonempty Coord]
    {ι : Type}
    [fintypeι : Fintype ι]
    (kind : Wire → Option ι)
    (family : ι → FinalKey30.Opening logicalWidth publicFits Wire Coord total)
    (shared : ∀ (index : ι), (family index).tower.Shared)
    (prover : RandomOracle.OracleComp (Akita.Extract.Address Wire total)
          (Option Coord → Akita.Replay.CodeSlot K) (ℕ → Wire))
    [finiteWire : Finite Wire]
    {relation : ProductionKey.LogicalRelation logicalWidth publicFits}
    {cubeFits : Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth ≤
          2 ^ cubeVariables}
    (exports : TerminalBridge.Exports relation setup.ajtai setup.circuitKeys step cubeFits)
    (complete : StepExtend.Complete exports)
    (budget : ℕ)
    {Admitted : HyperNova.ReverseStages.NifsAdversary
            (IvcWalk.WalkAttempt logicalWidth publicFits) →
          Prop}
    {StageAdmitted : HyperNova.ReverseStages.Stage (IvcWalk.Visit logicalWidth publicFits)
            (IvcWalk.Answer logicalWidth publicFits) →
          Prop}
    {Efficient : (adversary :
            HyperNova.ReverseStages.NifsAdversary (IvcWalk.WalkAttempt logicalWidth publicFits)) →
          HyperNova.ReverseStages.NifsExtractor (IvcWalk.Answer logicalWidth publicFits)
              adversary →
            Prop}
    {error : HyperNova.ReverseStages.NifsAdversary (IvcWalk.WalkAttempt logicalWidth publicFits) →
          ℝ}
    (assumption : HyperNova.ReverseStages.Assumption1 (IvcWalk.WalkSucceeds setup.ajtai)
          (IvcWalk.WalkExtracted setup.ajtai) Admitted Efficient error)
    (closed : HyperNova.ReverseStages.Closed
          (IvcWalk.attemptOf setup.ajtai setup.circuitKeys exports)
          (IvcWalk.back setup.ajtai setup.circuitKeys exports) Admitted StageAdmitted Efficient)
    {p : Nebula.Plan}
    (app : Nebula.PortApp p.toGeometry)
    (claim : (Akita.Extract.Address Wire total → Option Coord → Akita.Replay.CodeSlot K) →
          PMF (Nebula.EndToEnd.MemoryStatement app.width))
    (rows : ∀ (circuit : Fin 2),
          (setup.rows (↑circuit : ℕ)).matrices =
            (FinalRows.packageRows exports complete circuit).matrices)
    (keysShaped : ∀ (key : Fin 2), List.length (setup.circuitKeys key).digest = 4)
    (blocks : setup.keyBlocks = 524288)
    (coords : 40 ≤ Fintype.card Coord)
    (drawn : ∀ (index : ι),
          FinalKey30.Opening.Drawn setup complete.packageWidth step control read head
            (family index) (shared index))
    {queries : ℕ}
    (bounded : prover.QueryBound queries)
    (positive : 0 < budget)
    (admitted : StageAdmitted
          (HyperNova.ReverseStages.Stage.start
            (IvcSecurity.walkAdversary
              (FinalMemory.adversary head kind
                (fun index =>
                  FinalKey30.Opening.accepts setup complete.packageWidth step control read
                    head (family index) (shared index))
                (fun index =>
                  FinalKey30.Opening.proof setup complete.packageWidth step control read head
                    (family index) (shared index) prover)
                prover budget app claim))))
    (valid : p.Valid)
    (programEq : exports.program = Nebula.MemoryApp.program p.toGeometry app)
    {memoryError : NebulaSecurity.ClaimedStage (logicalWidth := logicalWidth)
          (publicFits := publicFits) app → ℝ}
    (round : NebulaSecurity.MemoryRound app setup.ajtai setup.circuitKeys exports StageAdmitted
          memoryError) :
    (((↑(HyperNova.ReverseStages.reverseStages assumption closed
                      (IvcSecurity.walkAdversary
                        (FinalMemory.adversary head kind
                          (fun index =>
                            FinalKey30.Opening.accepts setup complete.packageWidth step
                              control read head (family index) (shared index))
                          (fun index =>
                            FinalKey30.Opening.proof setup complete.packageWidth step
                              control read head (family index) (shared index) prover)
                          prover budget app claim))
                      admitted (p.sMax * p.n)) :
                  HyperNova.ReverseStages.Stage (IvcWalk.Visit logicalWidth publicFits)
                    (IvcWalk.Answer logicalWidth publicFits)).tape.toOuterMeasure :
            Set
                (↑(HyperNova.ReverseStages.reverseStages assumption closed
                        (IvcSecurity.walkAdversary
                          (FinalMemory.adversary head kind
                            (fun index =>
                              FinalKey30.Opening.accepts setup complete.packageWidth step
                                control read head (family index) (shared index))
                            (fun index =>
                              FinalKey30.Opening.proof setup complete.packageWidth step
                                control read head (family index) (shared index) prover)
                            prover budget app claim))
                        admitted (p.sMax * p.n)) :
                    HyperNova.ReverseStages.Stage (IvcWalk.Visit logicalWidth publicFits)
                      (IvcWalk.Answer logicalWidth publicFits)).Tape →
              ENNReal)
          {tape |
            FinalMemory.FalseMemory setup step head kind
              (fun index =>
                FinalKey30.Opening.accepts setup complete.packageWidth step control read
                  head (family index) (shared index))
              prover app exports
              (FinalMemory.tapeOf setup step head kind
                    (fun index =>
                      FinalKey30.Opening.accepts setup complete.packageWidth step control
                        read head (family index) (shared index))
                    (fun index =>
                      FinalKey30.Opening.proof setup complete.packageWidth step control
                        read head (family index) (shared index) prover)
                    prover budget app exports assumption closed claim admitted (p.sMax * p.n)
                    tape).1.1
              (FinalMemory.sampleOf setup step head kind
                (fun index =>
                  FinalKey30.Opening.accepts setup complete.packageWidth step control read
                    head (family index) (shared index))
                (fun index =>
                  FinalKey30.Opening.proof setup complete.packageWidth step control read
                    head (family index) (shared index) prover)
                prover budget app exports assumption closed claim admitted (p.sMax * p.n)
                tape)}).toReal ≤
      FinalKey30.shapesBound setup complete.packageWidth step control read head family
          shared prover queries budget +
        (IvcSecurity.walkBound setup.ajtai setup.circuitKeys exports assumption closed
                (FinalMemory.adversary head kind
                  (fun index =>
                    FinalKey30.Opening.accepts setup complete.packageWidth step control
                      read head (family index) (shared index))
                  (fun index =>
                    FinalKey30.Opening.proof setup complete.packageWidth step control read
                      head (family index) (shared index) prover)
                  prover budget app claim)
                admitted (p.sMax * p.n) +
              (((NebulaSecurity.ClaimedStage.law app
                        (FinalMemory.claimed setup step head kind
                          (fun index =>
                            FinalKey30.Opening.accepts setup complete.packageWidth step
                              control read head (family index) (shared index))
                          (fun index =>
                            FinalKey30.Opening.proof setup complete.packageWidth step
                              control read head (family index) (shared index) prover)
                          prover budget app exports assumption closed claim admitted
                          (p.sMax * p.n))).toOuterMeasure :
                    Set (NebulaSecurity.Sample app.width logicalWidth publicFits) → ENNReal)
                  {sample |
                    Nebula.EndToEnd.Experiment.StateLinkCollision app
                      (NebulaSecurity.experiment app setup.ajtai setup.circuitKeys exports)
                      sample}).toReal +
            (((NebulaSecurity.ClaimedStage.law app
                      (FinalMemory.claimed setup step head kind
                        (fun index =>
                          FinalKey30.Opening.accepts setup complete.packageWidth step
                            control read head (family index) (shared index))
                        (fun index =>
                          FinalKey30.Opening.proof setup complete.packageWidth step
                            control read head (family index) (shared index) prover)
                        prover budget app exports assumption closed claim admitted
                        (p.sMax * p.n))).toOuterMeasure :
                  Set (NebulaSecurity.Sample app.width logicalWidth publicFits) → ENNReal)
                {sample |
                  Nebula.EndToEnd.Experiment.ChainCollision app
                    (NebulaSecurity.experiment app setup.ajtai setup.circuitKeys exports)
                    sample}).toReal +
          memoryError
            (FinalMemory.claimed setup step head kind
              (fun index =>
                FinalKey30.Opening.accepts setup complete.packageWidth step control read
                  head (family index) (shared index))
              (fun index =>
                FinalKey30.Opening.proof setup complete.packageWidth step control read
                  head (family index) (shared index) prover)
              prover budget app exports assumption closed claim admitted (p.sMax * p.n))) :=
  @NightstreamFPrime.Export.BoundedDepth.FinalKey30.memory_sound_drawn logicalWidth publicFits
    mode setup step control Wire Coord total read head fintypeCoord decidableEqCoord
    nonemptyCoord ι fintypeι kind family shared prover finiteWire relation cubeFits exports
    complete budget Admitted StageAdmitted Efficient error assumption closed p app claim rows
    keysShaped blocks coords drawn queries bounded positive admitted valid programEq memoryError
    round

/-- The numbers of the three opening claims of the final verifier for the key of
`crates/ns-compress/artifacts/key30.aks` and the row `r` of the file. For a setup with
`FinalKey30.Use`, the point of the key polynomial has 30 coordinates, the point of `V` has 26
coordinates, the span has at most 26 variables, and the point of `W` has the count of variables
of the row, 27 or 26. These are the sizes of the tables of the groups of `Key30.root`. -/
theorem key30_points
    {logicalWidth : ℕ}
    {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
          Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth}
    {mode : FinalVerifier.Mode}
    (setup : FinalVerifier.Setup mode logicalWidth publicFits)
    (shape : FinalVerifier.Claims logicalWidth publicFits)
    {r : Akita.Key30.Row}
    (use : FinalKey30.Use setup shape r) :
    (setup.params shape).laneVars + (setup.params shape).keyBlockVars + (setup.params shape).rowVars = 30 ∧
      (setup.params shape).spanVars + (setup.verifier shape).zeros =
          26 ∧
        (setup.params shape).spanVars ≤ 26 ∧ (setup.params shape).witnessVars = r.vars :=
  @NightstreamFPrime.Export.BoundedDepth.FinalKey30.key30_points logicalWidth publicFits mode setup shape r
    use

/-- The instances of Module-SIS of the opening of the two rows of
`crates/ns-compress/artifacts/key30.aks` (Akita Table 3 and Appendix G). Each of the 54 matrix
views of each row is below one of the 18 instances `(d, n, m, p, η)` of the list: the same
degree, rank and norm, and a width and a bound that are not larger. The list has no instance
without a view, and no instance below another instance. A Euclidean instance has the power of
two that the file prices. `tests/AkitaSchedules.lean` compares the list with the file. Lean does
not prove that an instance is hard (`[MSIS]`). -/
theorem key30_instance_list :
    (∀ r ∈ Akita.Key30.rows, Akita.Covered Akita.Key30.instances (Akita.Key30.views r)) ∧
      List.map Akita.Setup.Instance.key Akita.Key30.instances =
          [(32, 1, 128, false, 1), (64, 1, 1024, false, 1), (64, 2, 77, false, 63),
            (64, 3, 616, false, 63), (64, 8, 256, true, 2 ^ 46), (64, 8, 512, true, 2 ^ 45),
            (128, 1, 416, false, 31), (128, 1, 4128, false, 15), (128, 1, 11264, false, 7),
            (128, 4, 512, false, 126852), (128, 5, 512, false, 835380), (128, 6, 2048, false, 835380),
            (256, 1, 8192, false, 15), (256, 1, 22528, false, 7), (512, 2, 1024, false, 8126340),
            (512, 2, 2048, false, 507780), (512, 3, 2560, false, 2080374660),
            (2048, 1, 4096, false, 16642998148)] ∧
        (∀ r ∈ Akita.Key30.rows, (Akita.Key30.views r).length = 54) ∧
          (∀ I ∈ Akita.Key30.instances,
              ∃ r ∈ Akita.Key30.rows,
                ∃ v ∈ Akita.Key30.views r,
                  v.Below I ∧
                    v.cols = I.cols ∧ bif I.euclidean then I.bound < 2 * v.bound else v.bound = I.bound) ∧
            List.Pairwise (fun I J => ¬I.Below J ∧ ¬J.Below I) Akita.Key30.instances :=
  @NightstreamFPrime.Spec.Compression.Akita.Key30.instances_exact

/-- The list `Key30.instances` is complete for the term `breakChance` of
`key30_verifier_sound` (Akita Lemma 10.20, Table 3 and Lemma 9.1). `out` is an output of the
extractor that is a solution of Module-SIS (`solved`): for the key commitment, or a witness of
`R_bind` of the opening. A witness of `R_bind` of the level 1 has also the solution of Akita
Lemma 9.1 for the commitment of the setup prefix. Then a matrix of the opening has a solution
that gives a solution of an instance of the list, at the bound that the file prices. The radius
of the reduction for the key commitment is `η_A = 16642998148` of the key group, and its
decommitment `FinalKey30.Opening.honest` is the output of the Lean commitment algorithm. Lean does
not prove that an instance is hard (`[MSIS]`). -/
theorem key30_instances
    {logicalWidth : ℕ}
    {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
          Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth}
    {mode : FinalVerifier.Mode}
    (setup : FinalVerifier.Setup mode logicalWidth publicFits)
    (packageWidths : Fin 2 → ℕ)
    (step : AppState → AppWitness → AppState)
    (control : AppState → AppWitness → Fin 2)
    {Wire : Type}
    {Coord : Type}
    {total : ℕ}
    (read : Akita.Extract.Reader Wire)
    (head : Wire → FinalAkita.First logicalWidth publicFits)
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    {o : FinalKey30.Opening logicalWidth publicFits Wire Coord total}
    {shared : o.tower.Shared}
    {out : Akita.Extract.Opened (Akita.Key30.root o.row).Weak
            (Akita.Extract.Opened (Akita.Key30.level₁ o.row).Weak
              (Akita.Extract.Opened (Akita.Weak (Akita.Key30.level₂ o.row).opening)
                (Akita.Extract.Opened (Akita.Weak (Akita.Key30.level₃ o.row).opening)
                  (Akita.Extract.Opened (Akita.Weak Akita.Key30.level₄.opening)
                    (Akita.Extract.Opened (Akita.Weak Akita.Key30.level₅.opening)
                      (Akita.Extract.Opened (Akita.Weak Akita.Key30.level₆.opening)
                        (Akita.Extract.Prefix Wire (Option Coord → Akita.Replay.CodeSlot K) total ×
                          Option (Akita.TerminalFork Akita.Key30.terminal)))))))) ⊕
          (Akita.Batch.LevelBreak o.tower.key o.tower.openKey fun g =>
              2 * (2 * Akita.Key30.mass g) *
                ((Akita.Key30.root o.row).fold g).sourceBound ((Akita.Key30.root o.row).shape g)) ⊕
            (Akita.Batch.LevelBreak o.tower.key₁ o.tower.openKey₁ fun g =>
                2 * (2 * Akita.Key30.mass₁ g) *
                  ((Akita.Key30.level₁ o.row).fold g).sourceBound ((Akita.Key30.level₁ o.row).shape g)) ⊕
              Akita.Extract.LevelBreak o.tower.key₂ o.tower.openKey₂
                  (2 * (2 * 51) *
                    (Akita.Key30.level₂ o.row).fold.sourceBound (Akita.Key30.level₂ o.row).shape) ⊕
                Akita.Extract.LevelBreak o.tower.key₃ o.tower.openKey₃
                    (2 * (2 * 51) * (Akita.Key30.level₃ o.row).fold.sourceBound (Akita.Key30.level₃ o.row).shape) ⊕
                  Akita.Extract.Route.Break o.tower.key₄ o.tower.openKey₄ 31
                      (Akita.Key30.level₄.fold.sourceBound Akita.Key30.level₄.shape)
                      Akita.Extract.Route.coefficient ⊕
                    Akita.Extract.Route.Break o.tower.key₅ o.tower.openKey₅ 53
                        (Akita.Key30.level₅.fold.sourceBound Akita.Key30.level₅.shape)
                        (Akita.Extract.Route.euclidean (Akita.Key30.norm₅ o.row).operator (Akita.Key30.norm₅ o.row).limit) ⊕
                      Akita.Extract.Route.Break o.tower.key₆ o.tower.openKey₆ 53
                          (Akita.Key30.level₆.fold.sourceBound Akita.Key30.level₆.shape)
                          (Akita.Extract.Route.euclidean Akita.Key30.norm₆.operator Akita.Key30.norm₆.limit) ⊕
                        Option
                          ((Akita.Extract.Route.euclidean Akita.Key30.normTerminal.operator
                                Akita.Key30.normTerminal.limit).Kernel
                            o.tower.terminal.matrix o.tower.terminal.weight o.tower.terminal.bound)}
    (solved : FinalAkita.Solved
          (FinalKey30.Opening.body setup packageWidths step control read head o shared) o.tower.key
          (FinalKey30.Opening.honest setup o)
          (((Akita.Key30.root o.row).fold 0).innerBound ((Akita.Key30.root o.row).shape 0)) out) :
    Akita.Key30.Reduced Akita.Key30.instances o.tower.key o.tower.openKey o.tower.key₁ o.tower.openKey₁
      o.tower.key₂ o.tower.openKey₂ o.tower.key₃ o.tower.openKey₃ o.tower.key₄ o.tower.openKey₄
      o.tower.key₅ o.tower.openKey₅ o.tower.key₆ o.tower.openKey₆ o.tower.terminal.matrix :=
  @NightstreamFPrime.Export.BoundedDepth.FinalKey30.Opening.reduced logicalWidth publicFits mode setup
    packageWidths step control Wire Coord total read head fintypeCoord decidableEqCoord o shared out
    solved


/-- The join of the list `Key30.views` with the shared setup (Akita Section 4.3 with (35),
Table 3, Lemma 10.20 and Lemma 9.1). `keys`: each matrix of the opening is the view of one flat
setup vector `S` with the degree, the rank and the width of its instance in `views`, as the code
reads it from one stream from the offset 0. `shared` and `solved` are those of
`key30_instances`; at `S` the setup prefix `flat`, `keys` gives `shared`
(`Spec.Compression.Akita.Key30.Tower.shared_of_views`). Then an instance `I` of the 54 views of
the row has a solution of Module-SIS for the view `M_I(S)` of `S` itself, at the bound of the
witness of its level (`Setup.Solved`). This is the event of the algorithm `B` of Akita
Lemma 10.20 for the inventory `views` (`Spec.Compression.Akita.Key30.shared_setup`, with the
`2^23` cells of the setup prefix). Lean does not prove that an instance is hard (`[MSIS]`). -/
theorem key30_instances_shared
    {logicalWidth : ℕ}
    {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
          Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth}
    {mode : FinalVerifier.Mode}
    (setup : FinalVerifier.Setup mode logicalWidth publicFits)
    (packageWidths : Fin 2 → ℕ)
    (step : AppState → AppWitness → AppState)
    (control : AppState → AppWitness → Fin 2)
    {Wire : Type}
    {Coord : Type}
    {total : ℕ}
    (read : Akita.Extract.Reader Wire)
    (head : Wire → FinalAkita.First logicalWidth publicFits)
    [fintypeCoord : Fintype Coord]
    [decidableEqCoord : DecidableEq Coord]
    {o : FinalKey30.Opening logicalWidth publicFits Wire Coord total}
    {shared : o.tower.Shared}
    {N : ℕ}
    {S : Fin N → Akita.Zq}
    (keys : Akita.Key30.Shared S o.tower.key o.tower.openKey o.tower.key₁ o.tower.openKey₁
          o.tower.key₂ o.tower.openKey₂ o.tower.key₃ o.tower.openKey₃ o.tower.key₄ o.tower.openKey₄
          o.tower.key₅ o.tower.openKey₅ o.tower.key₆ o.tower.openKey₆ o.tower.terminal.matrix)
    {out : Akita.Extract.Opened (Akita.Key30.root o.row).Weak
            (Akita.Extract.Opened (Akita.Key30.level₁ o.row).Weak
              (Akita.Extract.Opened (Akita.Weak (Akita.Key30.level₂ o.row).opening)
                (Akita.Extract.Opened (Akita.Weak (Akita.Key30.level₃ o.row).opening)
                  (Akita.Extract.Opened (Akita.Weak Akita.Key30.level₄.opening)
                    (Akita.Extract.Opened (Akita.Weak Akita.Key30.level₅.opening)
                      (Akita.Extract.Opened (Akita.Weak Akita.Key30.level₆.opening)
                        (Akita.Extract.Prefix Wire (Option Coord → Akita.Replay.CodeSlot K) total ×
                          Option (Akita.TerminalFork Akita.Key30.terminal)))))))) ⊕
          (Akita.Batch.LevelBreak o.tower.key o.tower.openKey fun g =>
              2 * (2 * Akita.Key30.mass g) *
                ((Akita.Key30.root o.row).fold g).sourceBound ((Akita.Key30.root o.row).shape g)) ⊕
            (Akita.Batch.LevelBreak o.tower.key₁ o.tower.openKey₁ fun g =>
                2 * (2 * Akita.Key30.mass₁ g) *
                  ((Akita.Key30.level₁ o.row).fold g).sourceBound ((Akita.Key30.level₁ o.row).shape g)) ⊕
              Akita.Extract.LevelBreak o.tower.key₂ o.tower.openKey₂
                  (2 * (2 * 51) *
                    (Akita.Key30.level₂ o.row).fold.sourceBound (Akita.Key30.level₂ o.row).shape) ⊕
                Akita.Extract.LevelBreak o.tower.key₃ o.tower.openKey₃
                    (2 * (2 * 51) * (Akita.Key30.level₃ o.row).fold.sourceBound (Akita.Key30.level₃ o.row).shape) ⊕
                  Akita.Extract.Route.Break o.tower.key₄ o.tower.openKey₄ 31
                      (Akita.Key30.level₄.fold.sourceBound Akita.Key30.level₄.shape)
                      Akita.Extract.Route.coefficient ⊕
                    Akita.Extract.Route.Break o.tower.key₅ o.tower.openKey₅ 53
                        (Akita.Key30.level₅.fold.sourceBound Akita.Key30.level₅.shape)
                        (Akita.Extract.Route.euclidean (Akita.Key30.norm₅ o.row).operator (Akita.Key30.norm₅ o.row).limit) ⊕
                      Akita.Extract.Route.Break o.tower.key₆ o.tower.openKey₆ 53
                          (Akita.Key30.level₆.fold.sourceBound Akita.Key30.level₆.shape)
                          (Akita.Extract.Route.euclidean Akita.Key30.norm₆.operator Akita.Key30.norm₆.limit) ⊕
                        Option
                          ((Akita.Extract.Route.euclidean Akita.Key30.normTerminal.operator
                                Akita.Key30.normTerminal.limit).Kernel
                            o.tower.terminal.matrix o.tower.terminal.weight o.tower.terminal.bound)}
    (solved : FinalAkita.Solved
          (FinalKey30.Opening.body setup packageWidths step control read head o shared) o.tower.key
          (FinalKey30.Opening.honest setup o)
          (((Akita.Key30.root o.row).fold 0).innerBound ((Akita.Key30.root o.row).shape 0)) out) :
    Akita.Setup.Solved (Akita.Key30.views o.row) S :=
  @NightstreamFPrime.Export.BoundedDepth.FinalKey30.Opening.reduced_shared logicalWidth publicFits mode
    setup packageWidths step control Wire Coord total read head fintypeCoord decidableEqCoord o shared N
    S keys out solved

end NightstreamFPrime.Claims.AkitaKey30
