import NightstreamFPrime.Export.BoundedDepth.SharedTranscript
import NightstreamFPrime.Export.BoundedDepth.LightStageLoss
import NightstreamFPrime.Export.BoundedDepth.IvcSecurity
import NightstreamFPrime.Export.BoundedDepth.PublicFoldOracle
import NightstreamFPrime.Export.BoundedDepth.RunCompleteness
import NightstreamFPrime.Export.BoundedDepth.TerminalBridge
import NightstreamFPrime.Export.BoundedDepth.VerifierSecurity
import NightstreamFPrime.Spec.HyperNova.Construction2.BoundedDepth
import NightstreamFPrime.Spec.HyperNova.Construction2.BoundedDepthSecurity

/-! # Claims: bounded-depth IVC

The terminal relation, the reverse extractor and the completeness of a run
(`SPEC.md` Algorithm 6, `SECURITY_MODEL.md` adversaries 2 and 4).

- Paper: HyperNova Construction 2, Definition 11, Lemma 17 (completeness) and Lemma 18
  (knowledge soundness).
- Assumptions: `false_acceptance_bound`, `extraction_bound` and `verifier_sound` take HyperNova
  errata Assumption 1 for the two folds (`[HN-A1]`), with its closure premise and an admitted
  adversary. Their error term is the `error` of that assumption.
- Bound: these three claims conclude `Export.BoundedDepth.IvcSecurity.walkBound`, the sum over
  the first `depth` stages of the reverse extractor of the stage's collision term and its error.
- Collision term: in these three claims it is the success chance of an explicit Poseidon2
  collision finder (`Export.BoundedDepth.IvcSecurity.finderChance`). The finder runs the stage
  on its tape, decodes the visit and outputs two different inputs of one length with one
  `Poseidon2.hash` (`Export.BoundedDepth.IvcWalk.visitCollision`). Each collision at the visit
  gives an output (`Export.BoundedDepth.IvcWalk.visitCollision_isSome`).
- Numeric collision term: under `[P2-PERM]` and `[SPONGE]`, `walk_bound_numeric` bounds the
  finder's success chance at stage `j` by `C(calls j + 2, 2)/q⁴ + spongeError (calls j)`. Lean
  has no count of the permutation calls of a stage, so `calls` is a parameter of the adversary
  class (`SECURITY_MODEL.md` trust item 2). The bound `depth` on the iteration of every
  statement that the adversary can output, accepted or not, is an argument (`depthBound`).
- Capacity: for the emitted packages, `Export.BoundedDepth.EmittedPackages.Facts.exports` builds
  `exports` from the capacity of the application (`Export.BoundedDepth.EmittedPackages.Facts`,
  SPEC.md section 4.4), which the emitter checks.
- Light mode: `light_run_complete` gives the honest proof of a run of at most `cap + 1` steps the
  light circuit last and slot 1 at the default slot, the light mode of `SPEC.md` Algorithm 9.
- Completeness: `run_complete`, `light_run_complete` and `step_extends` conclude
  `Export.BoundedDepth.RunCompleteness.Verifies` and
  `Export.BoundedDepth.RunCompleteness.FreshZeroTail` for the honest proof. `Verifies` requires
  zeros only on the ring blocks of the fresh witness from its package width
  (`Lifecycle.BoundedDepth.BlockSupport.Supported`). Rust's direct verifier requires a zero on
  each cell from that width (`SPEC.md` Algorithm 6, Rejects). `FreshZeroTail` gives these zeros,
  so the claims rule out a rejection of the honest proof by this check. -/

namespace NightstreamFPrime.Claims.Ivc

open Spec Spec.HyperNova Spec.HyperNova.Construction2 Lifecycle Lifecycle.BoundedDepth Export.BoundedDepth

/-- If the terminal relation accepts a recursive proof and the key of each circuit carries the
relation that Lean exports, the circuit that ran last holds its step relation on the step that
the fresh witness decodes to, and that step ends in the terminal's statement, or a Poseidon2
collision occurred. -/
theorem terminal_bridge
    {logicalWidth : ℕ}
    {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
        Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth}
    {relation : ProductionKey.LogicalRelation logicalWidth publicFits}
    {ajtai : PaperAlgebra.AjtaiKey (logicalWidth := logicalWidth) (publicFits := publicFits)}
    {circuitKeys : Fin 2 → CircuitKey logicalWidth publicFits}
    {step : AppState → AppWitness → AppState}
    {cubeFits : Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth ≤ 2 ^ cubeVariables}
    (exports : TerminalBridge.Exports relation ajtai circuitKeys step cubeFits)
    (keysShaped : ∀ (key : Fin 2), List.length (circuitKeys key).digest = 4)
    (control : AppState → AppWitness → Fin 2)
    (statement : Paper.TerminalStatement AppState)
    (payload : Paper.TerminalProof (SlotData logicalWidth publicFits)
        (Terminal.Witness (logicalWidth := logicalWidth) (publicFits := publicFits))
        (StepFresh logicalWidth publicFits)
        (Terminal.Witness (logicalWidth := logicalWidth) (publicFits := publicFits)) 2)
    (accepted : Terminal.HoldsFor ajtai circuitKeys step control statement
        (Paper.OuterTerminalProof.recursive payload)) :
    BoundedDepth.StepHolds Folding.Schedule.productionLightFoldCap ajtai circuitKeys step
            (TerminalBridge.chosen exports.program (TerminalBridge.circuitOf payload.pc))
            (TerminalBridge.circuitOf payload.pc) (exports.last payload).input
            (exports.last payload).output ∧
          TerminalBridge.EndsIn statement payload.running payload.pc
            (TerminalBridge.circuitOf payload.pc) (exports.last payload).input
            (exports.last payload).output ∨
        TerminalBridge.Collision exports statement payload :=
  @Export.BoundedDepth.TerminalBridge.bridge logicalWidth publicFits relation ajtai circuitKeys
    step cubeFits exports keysShaped control statement payload accepted

/-- With one checked fresh witness per active light fold, the accepted terminal statement is reachable
or a visited state gives a Poseidon2 collision. -/
theorem checked_light_history
    {logicalWidth : ℕ}
    {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
        Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth}
    {relation : ProductionKey.LogicalRelation logicalWidth publicFits}
    {ajtai : PaperAlgebra.AjtaiKey (logicalWidth := logicalWidth) (publicFits := publicFits)}
    {circuitKeys : Fin 2 → CircuitKey logicalWidth publicFits}
    {step : AppState → AppWitness → AppState}
    {cubeFits : Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth ≤ 2 ^ cubeVariables}
    (exports : TerminalBridge.Exports relation ajtai circuitKeys step cubeFits)
    (keysShaped : ∀ (key : Fin 2), List.length (circuitKeys key).digest = 4)
    (control : AppState → AppWitness → Fin 2)
    (out : IvcSecurity.Output logicalWidth publicFits)
    (accepted : Terminal.HoldsFor ajtai circuitKeys step control out.1 out.2)
    (tape : List (PublicFoldOracle.FreshWitness logicalWidth publicFits))
    (tapeCovers : out.1.iteration ≤ tape.length + 1)
    (freshChecks : PublicFoldOracle.WitnessChecksFrom ajtai circuitKeys exports (IvcWalk.initial out) tape) :
    IvcWalk.Reaches exports.program out.1 ∨
      ∃ j ≤ tape.length, j < out.1.iteration ∧ IvcWalk.WalkCollision ajtai circuitKeys exports
        (HyperNova.ReverseStages.visitAfter (IvcWalk.back ajtai circuitKeys exports) (IvcWalk.initial out)
          ((PublicFoldOracle.witnessAnswers ajtai circuitKeys exports (IvcWalk.initial out) tape).take j)) :=
  PublicFoldOracle.checked_light_history ajtai circuitKeys exports keysShaped control out accepted tape tapeCovers freshChecks

/-- Every accumulator of an accepted history stays below `B` when honest, and extraction
recovers each below `B + cap · T · (b − 1)`. -/
theorem accepted_bounds.{uKey, uClaim, uFresh, uProof}
    {Key : Type uKey}
    {Claim : Type uClaim}
    {Fresh : Type uFresh}
    {Proof : Type uProof}
    (p : GlobalParams)
    {cap : ℕ}
    (capFits : 1 + cap ≤ p.maxFresh)
    (folds : BoundedDepth.Folds Key Claim Fresh Proof)
    (history : List (BoundedDepth.Fold Key Claim Fresh Proof))
    (depth : ℕ)
    (start : depth ≤ cap)
    (accepted : BoundedDepth.AcceptedFrom cap folds depth history)
    {final : ℕ}
    (finalAtMostB : final ≤ p.bigB) :
    (∀ reached ∈ Folding.Schedule.depths depth (BoundedDepth.steps history),
          p.accumulatorBound reached < p.bigB) ∧
        ∀ bound ∈ Folding.Schedule.recoveredBounds p final (BoundedDepth.steps history),
          bound ≤ p.bigB + cap * (p.expansionT * (p.b - 1)) :=
  @Spec.HyperNova.Construction2.BoundedDepth.accepted_bounds Key Claim Fresh Proof p cap capFits
    folds history depth start accepted final finalAtMostB

/-- HyperNova Lemma 18 for the bounded-depth scheme: the probability of a false acceptance is at
most `IvcSecurity.walkBound`. A false acceptance is an extraction failure, because no list of
witnesses reaches its statement. -/
theorem false_acceptance_bound
    {logicalWidth : ℕ}
    {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
        Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth}
    {relation : ProductionKey.LogicalRelation logicalWidth publicFits}
    (ajtai : PaperAlgebra.AjtaiKey (logicalWidth := logicalWidth) (publicFits := publicFits))
    (circuitKeys : Fin 2 → CircuitKey logicalWidth publicFits)
    {step : AppState → AppWitness → AppState}
    {cubeFits : Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth ≤ 2 ^ cubeVariables}
    (exports : TerminalBridge.Exports relation ajtai circuitKeys step cubeFits)
    {Admitted : ReverseStages.NifsAdversary (IvcWalk.WalkAttempt logicalWidth publicFits) → Prop}
    {StageAdmitted : ReverseStages.Stage (IvcWalk.Visit logicalWidth publicFits)
          (IvcWalk.Answer logicalWidth publicFits) →
        Prop}
    {Efficient : (adversary : ReverseStages.NifsAdversary (IvcWalk.WalkAttempt logicalWidth publicFits)) →
        ReverseStages.NifsExtractor (IvcWalk.Answer logicalWidth publicFits) adversary → Prop}
    {error : ReverseStages.NifsAdversary (IvcWalk.WalkAttempt logicalWidth publicFits) → ℝ}
    (assumption : ReverseStages.Assumption1 (IvcWalk.WalkSucceeds ajtai) (IvcWalk.WalkExtracted ajtai)
        Admitted Efficient error)
    (closed : ReverseStages.Closed (IvcWalk.attemptOf ajtai circuitKeys exports)
        (IvcWalk.back ajtai circuitKeys exports) Admitted StageAdmitted Efficient)
    (adversary : ReverseStages.IvcAdversary (IvcSecurity.Output logicalWidth publicFits))
    (admitted : StageAdmitted (ReverseStages.Stage.start (IvcSecurity.walkAdversary adversary)))
    (keysShaped : ∀ (key : Fin 2), List.length (circuitKeys key).digest = 4)
    (control : AppState → AppWitness → Fin 2)
    (depth : ℕ)
    (depthBound : ∀ tape ∈ adversary.tape.support, (adversary.output tape).1.iteration ≤ depth) :
    ENNReal.toReal
          ((adversary.tape.toOuterMeasure : Set adversary.Tape → ENNReal)
            {tape : adversary.Tape |
              IvcSecurity.FalseAcceptance ajtai circuitKeys exports control
                (adversary.output tape)}) ≤
        IvcSecurity.walkBound ajtai circuitKeys exports assumption closed adversary admitted depth :=
  @Export.BoundedDepth.IvcSecurity.probability_bound logicalWidth publicFits relation ajtai
    circuitKeys step cubeFits exports Admitted StageAdmitted Efficient error assumption closed
    adversary admitted keysShaped control depth depthBound

/-- HyperNova Lemma 18 for the bounded-depth scheme, on the extractor's output: the probability that the terminal
accepts the adversary's output and the witnesses that the reverse extractor returns do not lead
from `z0` to `zi` is at most `IvcSecurity.walkBound`. The law is the one of the last stage: the
adversary's tape and the coins of each stage's extractor. -/
theorem extraction_bound
    {logicalWidth : ℕ}
    {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
        Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth}
    {relation : ProductionKey.LogicalRelation logicalWidth publicFits}
    (ajtai : PaperAlgebra.AjtaiKey (logicalWidth := logicalWidth) (publicFits := publicFits))
    (circuitKeys : Fin 2 → CircuitKey logicalWidth publicFits)
    {step : AppState → AppWitness → AppState}
    {cubeFits : Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth ≤ 2 ^ cubeVariables}
    (exports : TerminalBridge.Exports relation ajtai circuitKeys step cubeFits)
    {Admitted : ReverseStages.NifsAdversary (IvcWalk.WalkAttempt logicalWidth publicFits) → Prop}
    {StageAdmitted : ReverseStages.Stage (IvcWalk.Visit logicalWidth publicFits)
          (IvcWalk.Answer logicalWidth publicFits) →
        Prop}
    {Efficient : (adversary : ReverseStages.NifsAdversary (IvcWalk.WalkAttempt logicalWidth publicFits)) →
        ReverseStages.NifsExtractor (IvcWalk.Answer logicalWidth publicFits) adversary → Prop}
    {error : ReverseStages.NifsAdversary (IvcWalk.WalkAttempt logicalWidth publicFits) → ℝ}
    (assumption : ReverseStages.Assumption1 (IvcWalk.WalkSucceeds ajtai) (IvcWalk.WalkExtracted ajtai)
        Admitted Efficient error)
    (closed : ReverseStages.Closed (IvcWalk.attemptOf ajtai circuitKeys exports)
        (IvcWalk.back ajtai circuitKeys exports) Admitted StageAdmitted Efficient)
    (adversary : ReverseStages.IvcAdversary (IvcSecurity.Output logicalWidth publicFits))
    (admitted : StageAdmitted (ReverseStages.Stage.start (IvcSecurity.walkAdversary adversary)))
    (keysShaped : ∀ (key : Fin 2), List.length (circuitKeys key).digest = 4)
    (control : AppState → AppWitness → Fin 2)
    (depth : ℕ)
    (depthBound : ∀ tape ∈ adversary.tape.support, (adversary.output tape).1.iteration ≤ depth) :
    ENNReal.toReal
          (((↑(ReverseStages.reverseStages (Succeeds := IvcWalk.WalkSucceeds ajtai) (Extracted :=
                        IvcWalk.WalkExtracted ajtai) (Admitted := Admitted) (StageAdmitted :=
                        StageAdmitted) (Efficient := Efficient) assumption closed
                        (IvcSecurity.walkAdversary adversary) admitted depth) :
                    ReverseStages.Stage (IvcWalk.Visit logicalWidth publicFits)
                      (IvcWalk.Answer logicalWidth publicFits)).tape.toOuterMeasure :
              Set
                  (↑(ReverseStages.reverseStages assumption closed
                          (IvcSecurity.walkAdversary adversary) admitted depth) :
                      ReverseStages.Stage (IvcWalk.Visit logicalWidth publicFits)
                        (IvcWalk.Answer logicalWidth publicFits)).Tape →
                ENNReal)
            {tape :
              (↑(ReverseStages.reverseStages (Succeeds := IvcWalk.WalkSucceeds ajtai)
                      (Extracted := IvcWalk.WalkExtracted ajtai) (Admitted := Admitted)
                      (StageAdmitted := StageAdmitted) (Efficient := Efficient) assumption closed
                      (IvcSecurity.walkAdversary adversary) admitted depth) :
                  ReverseStages.Stage (IvcWalk.Visit logicalWidth publicFits)
                    (IvcWalk.Answer logicalWidth publicFits)).Tape |
              IvcSecurity.ExtractionFailure ajtai circuitKeys exports control
                ((↑(ReverseStages.reverseStages (Succeeds := IvcWalk.WalkSucceeds ajtai)
                          (Extracted := IvcWalk.WalkExtracted ajtai) (Admitted := Admitted)
                          (StageAdmitted := StageAdmitted) (Efficient := Efficient) assumption
                          closed (IvcSecurity.walkAdversary adversary) admitted depth) :
                      ReverseStages.Stage (IvcWalk.Visit logicalWidth publicFits)
                        (IvcWalk.Answer logicalWidth publicFits)).input
                  tape)
                ((↑(ReverseStages.reverseStages (Succeeds := IvcWalk.WalkSucceeds ajtai)
                          (Extracted := IvcWalk.WalkExtracted ajtai) (Admitted := Admitted)
                          (StageAdmitted := StageAdmitted) (Efficient := Efficient) assumption
                          closed (IvcSecurity.walkAdversary adversary) admitted depth) :
                      ReverseStages.Stage (IvcWalk.Visit logicalWidth publicFits)
                        (IvcWalk.Answer logicalWidth publicFits)).results
                  tape)}) ≤
        IvcSecurity.walkBound ajtai circuitKeys exports assumption closed adversary admitted depth :=
  @Export.BoundedDepth.IvcSecurity.extraction_bound logicalWidth publicFits relation ajtai
    circuitKeys step cubeFits exports Admitted StageAdmitted Efficient error assumption closed
    adversary admitted keysShaped control depth depthBound

/-- The numeric form of `IvcSecurity.walkBound` under `[P2-PERM]` and `[SPONGE]`: when the finder
of each stage `j` moves under `Spec.Sponge.Transfer` of its collision event with `calls j`
permutation calls, `walkBound` is at most the sum over the first `depth` stages of
`C(calls j + 2, 2)/q⁴ + spongeError (calls j) + error(stage j)`. -/
theorem walk_bound_numeric
    {logicalWidth : ℕ}
    {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
        Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth}
    {relation : ProductionKey.LogicalRelation logicalWidth publicFits}
    (ajtai : PaperAlgebra.AjtaiKey (logicalWidth := logicalWidth) (publicFits := publicFits))
    (circuitKeys : Fin 2 → CircuitKey logicalWidth publicFits)
    {step : AppState → AppWitness → AppState}
    {cubeFits : Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth ≤ 2 ^ cubeVariables}
    (exports : TerminalBridge.Exports relation ajtai circuitKeys step cubeFits)
    {Admitted : ReverseStages.NifsAdversary (IvcWalk.WalkAttempt logicalWidth publicFits) → Prop}
    {StageAdmitted : ReverseStages.Stage (IvcWalk.Visit logicalWidth publicFits)
          (IvcWalk.Answer logicalWidth publicFits) →
        Prop}
    {Efficient : (adversary : ReverseStages.NifsAdversary (IvcWalk.WalkAttempt logicalWidth publicFits)) →
        ReverseStages.NifsExtractor (IvcWalk.Answer logicalWidth publicFits) adversary → Prop}
    {error : ReverseStages.NifsAdversary (IvcWalk.WalkAttempt logicalWidth publicFits) → ℝ}
    (assumption : ReverseStages.Assumption1 (IvcWalk.WalkSucceeds ajtai) (IvcWalk.WalkExtracted ajtai)
        Admitted Efficient error)
    (closed : ReverseStages.Closed (IvcWalk.attemptOf ajtai circuitKeys exports)
        (IvcWalk.back ajtai circuitKeys exports) Admitted StageAdmitted Efficient)
    (adversary : ReverseStages.IvcAdversary (IvcSecurity.Output logicalWidth publicFits))
    (admitted : StageAdmitted (ReverseStages.Stage.start (IvcSecurity.walkAdversary adversary)))
    (depth : ℕ)
    (calls : Fin depth → ℕ)
    (blocks : ℕ)
    (finders : ∀ j : Fin depth, Sponge.Transfer Sponge.CollisionConditions
        (fun _ : Unit => IvcSecurity.finderChance ajtai circuitKeys exports
          (ReverseStages.reverseStages assumption closed (IvcSecurity.walkAdversary adversary)
            admitted j.val).1)
        (fun model : Sponge.CollisionAdversary blocks (calls j) => Sponge.collisionChance model)
        (calls j)) :
    IvcSecurity.walkBound ajtai circuitKeys exports assumption closed adversary admitted depth ≤
      ∑ j : Fin depth,
        (Sponge.birthdayBound (calls j) + Sponge.spongeError (calls j) +
          error ((ReverseStages.reverseStages assumption closed
              (IvcSecurity.walkAdversary adversary) admitted j.val).1.nifs
            (IvcWalk.attemptOf ajtai circuitKeys exports) (IvcWalk.back ajtai circuitKeys exports))) :=
  @Export.BoundedDepth.IvcSecurity.walkBound_le logicalWidth publicFits relation ajtai circuitKeys
    step cubeFits exports Admitted StageAdmitted Efficient error assumption closed adversary
    admitted depth calls blocks finders

/-- The probability that the verifier of SPEC.md Algorithm 6 accepts the adversary's output and no
`iteration` valid steps lead from `z0` to `zi` is at most `IvcSecurity.walkBound`, the bound of
`false_acceptance_bound`. -/
theorem verifier_sound
    {logicalWidth : ℕ}
    {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
        Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth}
    {relation : ProductionKey.LogicalRelation logicalWidth publicFits}
    (ajtai : PaperAlgebra.AjtaiKey (logicalWidth := logicalWidth) (publicFits := publicFits))
    (circuitKeys : Fin 2 → CircuitKey logicalWidth publicFits)
    {step : AppState → AppWitness → AppState}
    {cubeFits : Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth ≤ 2 ^ cubeVariables}
    (exports : TerminalBridge.Exports relation ajtai circuitKeys step cubeFits)
    {Admitted : ReverseStages.NifsAdversary (IvcWalk.WalkAttempt logicalWidth publicFits) → Prop}
    {StageAdmitted : ReverseStages.Stage (IvcWalk.Visit logicalWidth publicFits)
          (IvcWalk.Answer logicalWidth publicFits) →
        Prop}
    {Efficient : (adversary : ReverseStages.NifsAdversary (IvcWalk.WalkAttempt logicalWidth publicFits)) →
        ReverseStages.NifsExtractor (IvcWalk.Answer logicalWidth publicFits) adversary → Prop}
    {error : ReverseStages.NifsAdversary (IvcWalk.WalkAttempt logicalWidth publicFits) → ℝ}
    (assumption : ReverseStages.Assumption1 (IvcWalk.WalkSucceeds ajtai) (IvcWalk.WalkExtracted ajtai)
        Admitted Efficient error)
    (closed : ReverseStages.Closed (IvcWalk.attemptOf ajtai circuitKeys exports)
        (IvcWalk.back ajtai circuitKeys exports) Admitted StageAdmitted Efficient)
    (adversary : ReverseStages.IvcAdversary (IvcSecurity.Output logicalWidth publicFits))
    (admitted : StageAdmitted (ReverseStages.Stage.start (IvcSecurity.walkAdversary adversary)))
    (keysShaped : ∀ (key : Fin 2), List.length (circuitKeys key).digest = 4)
    (packageWidths : Fin 2 → ℕ)
    (control : AppState → AppWitness → Fin 2)
    (depth : ℕ)
    (depthBound : ∀ tape ∈ adversary.tape.support, (adversary.output tape).1.iteration ≤ depth) :
    ENNReal.toReal
          ((adversary.tape.toOuterMeasure : Set adversary.Tape → ENNReal)
            {tape : adversary.Tape |
              VerifierSecurity.FalseVerification ajtai circuitKeys exports packageWidths control
                (adversary.output tape)}) ≤
        IvcSecurity.walkBound ajtai circuitKeys exports assumption closed adversary admitted depth :=
  @Export.BoundedDepth.VerifierSecurity.soundness logicalWidth publicFits relation ajtai
    circuitKeys step cubeFits exports Admitted StageAdmitted Efficient error assumption closed
    adversary admitted keysShaped packageWidths control depth depthBound

/-- Completeness of bounded-depth IVC: for every valid run of the application from `z0` whose
witnesses have the application's witness length, the verifier of SPEC.md Algorithm 6 accepts the
honest prover's proof of the run's last state. The fresh witness of that proof is zero on every
cell from the width of its circuit's package, as Rust's direct verifier requires
(`RunCompleteness.FreshZeroTail`). -/
theorem run_complete
    {logicalWidth : ℕ}
    {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
        Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth}
    {relation : ProductionKey.LogicalRelation logicalWidth publicFits}
    {ajtai : PaperAlgebra.AjtaiKey (logicalWidth := logicalWidth) (publicFits := publicFits)}
    {circuitKeys : Fin 2 → CircuitKey logicalWidth publicFits}
    {step : AppState → AppWitness → AppState}
    {cubeFits : Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth ≤ 2 ^ cubeVariables}
    (exports : TerminalBridge.Exports relation ajtai circuitKeys step cubeFits)
    (complete : StepExtend.Complete exports)
    (keysShaped : ∀ (key : Fin 2), List.length (circuitKeys key).digest = 4)
    (control : AppState → AppWitness → Fin 2)
    (z0 : AppState)
    (z0Length : List.length z0 = Stage1.Application.stateWordCount)
    (witnesses : List AppWitness)
    (validRun : IvcWalk.ValidFrom exports.program z0 witnesses)
    (witnessLengths : ∀ witness ∈ witnesses, List.length witness = exports.program.witnessWordCount)
    (runBelow : witnesses.length < fieldModulus) :
    ∃ (proof : Terminal.ProofEnvelope (logicalWidth := logicalWidth) (publicFits := publicFits)),
      RunCompleteness.Verifies ajtai circuitKeys step complete.packageWidth control
          { iteration := witnesses.length, z0 := z0, zi := List.foldl step z0 witnesses } proof ∧
        RunCompleteness.FreshZeroTail complete.packageWidth proof :=
  @Export.BoundedDepth.RunCompleteness.run_complete logicalWidth publicFits relation ajtai
    circuitKeys step cubeFits exports complete keysShaped control z0 z0Length witnesses validRun
    witnessLengths runBelow

/-- Completeness of the light mode of the compressed proof (SPEC.md Algorithm 9): for every valid
run of `n` steps of the application from `z0` with `1 ≤ n ≤ cap + 1`, whose witnesses have the
application's witness length, the verifier of SPEC.md Algorithm 6 accepts the honest prover's
recursive proof of the run's last state. That proof has the light circuit last, slot 1 at the
default slot of depth 0 and slot 0 at depth `n − 1`. Its fresh witness is zero on every cell from
the width of its circuit's package (`RunCompleteness.FreshZeroTail`). -/
theorem light_run_complete
    {logicalWidth : ℕ}
    {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
        Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth}
    {relation : ProductionKey.LogicalRelation logicalWidth publicFits}
    {ajtai : PaperAlgebra.AjtaiKey (logicalWidth := logicalWidth) (publicFits := publicFits)}
    {circuitKeys : Fin 2 → CircuitKey logicalWidth publicFits}
    {step : AppState → AppWitness → AppState}
    {cubeFits : Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth ≤ 2 ^ cubeVariables}
    (exports : TerminalBridge.Exports relation ajtai circuitKeys step cubeFits)
    (complete : StepExtend.Complete exports)
    (keysShaped : ∀ (key : Fin 2), List.length (circuitKeys key).digest = 4)
    (control : AppState → AppWitness → Fin 2)
    (z0 : AppState)
    (z0Length : List.length z0 = Stage1.Application.stateWordCount)
    (witnesses : List AppWitness)
    (validRun : IvcWalk.ValidFrom exports.program z0 witnesses)
    (witnessLengths : ∀ witness ∈ witnesses, List.length witness = exports.program.witnessWordCount)
    (positive : 0 < witnesses.length)
    (short : witnesses.length ≤ Folding.Schedule.productionLightFoldCap + 1) :
    ∃ (payload :
        Paper.TerminalProof (SlotData logicalWidth publicFits)
          (Terminal.Witness (logicalWidth := logicalWidth) (publicFits := publicFits))
          (StepFresh logicalWidth publicFits)
          (Terminal.Witness (logicalWidth := logicalWidth) (publicFits := publicFits)) 2),
      RunCompleteness.Verifies ajtai circuitKeys step complete.packageWidth control
          { iteration := witnesses.length, z0 := z0, zi := List.foldl step z0 witnesses }
          (Paper.OuterTerminalProof.recursive payload) ∧
        payload.pc = 1 ∧ payload.running 1 = (defaultSlot, 0) ∧
        (payload.running 0).2 = witnesses.length - 1 ∧
        RunCompleteness.FreshZeroTail complete.packageWidth
          (Paper.OuterTerminalProof.recursive payload) :=
  @Export.BoundedDepth.RunCompleteness.light_run_complete logicalWidth publicFits relation ajtai
    circuitKeys step cubeFits exports complete keysShaped control z0 z0Length witnesses validRun
    witnessLengths positive short

/-- HyperNova Definition 11 (i) for the bounded-depth scheme: one valid step extends each proof
that the verifier accepts to a recursive proof that the verifier accepts at the next iteration.
The fresh witness of the new proof is zero on every cell from the width of its circuit's package,
as Rust's direct verifier requires (`RunCompleteness.FreshZeroTail`). -/
theorem step_extends
    {logicalWidth : ℕ}
    {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
        Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth}
    {relation : ProductionKey.LogicalRelation logicalWidth publicFits}
    {ajtai : PaperAlgebra.AjtaiKey (logicalWidth := logicalWidth) (publicFits := publicFits)}
    {circuitKeys : Fin 2 → CircuitKey logicalWidth publicFits}
    {step : AppState → AppWitness → AppState}
    {cubeFits : Folding.PiCCS.PaperJoint.RingCarrierLayout.carrierWidth logicalWidth ≤ 2 ^ cubeVariables}
    (exports : TerminalBridge.Exports relation ajtai circuitKeys step cubeFits)
    (complete : StepExtend.Complete exports)
    (keysShaped : ∀ (key : Fin 2), List.length (circuitKeys key).digest = 4)
    (control : AppState → AppWitness → Fin 2)
    (statement : Paper.TerminalStatement AppState)
    (proof : Terminal.ProofEnvelope (logicalWidth := logicalWidth) (publicFits := publicFits))
    (verifies : RunCompleteness.Verifies ajtai circuitKeys step complete.packageWidth control statement
        proof)
    (witness : AppWitness)
    (valid : exports.program.valid statement.zi witness)
    (iterationNext : statement.iteration + 1 < fieldModulus)
    (witnessLength : List.length witness = exports.program.witnessWordCount) :
    ∃ (next :
        Paper.TerminalProof (SlotData logicalWidth publicFits)
          (Terminal.Witness (logicalWidth := logicalWidth) (publicFits := publicFits))
          (StepFresh logicalWidth publicFits)
          (Terminal.Witness (logicalWidth := logicalWidth) (publicFits := publicFits)) 2),
        RunCompleteness.Verifies ajtai circuitKeys step complete.packageWidth control
            { iteration := statement.iteration + 1, z0 := statement.z0,
              zi := step statement.zi witness }
            (Paper.OuterTerminalProof.recursive next) ∧
          RunCompleteness.FreshZeroTail complete.packageWidth
            (Paper.OuterTerminalProof.recursive next) :=
  @Export.BoundedDepth.RunCompleteness.verifies_step logicalWidth publicFits relation ajtai
    circuitKeys step cubeFits exports complete keysShaped control statement proof verifies
    witness valid iterationNext witnessLength

/-- HyperNova Lemma 18 for one slot of the bounded-depth scheme: the chance that the slot's history is accepted
but the reverse extractor does not return it is at most the stages' Assumption 1 errors. -/
theorem slot_history_failure
    {Prior : Type}
    {Key : Type}
    {Claim : Type}
    {Fresh : Type}
    {Proof : Type}
    {ClaimWitness : Type}
    {FreshWitness : Type}
    {p : GlobalParams}
    {cap : ℕ}
    {folds : BoundedDepth.Folds Key Claim Fresh Proof}
    {PriorLink : Prior → BoundedDepth.Running Claim → BoundedDepth.Fold Key Claim Fresh Proof → Prop}
    {Holds : Key → ℕ → Claim → ClaimWitness → Prop}
    {FreshHolds : Key → Fresh → FreshWitness → Prop}
    {Admitted : BoundedDepthSecurity.NifsAdversary Prior Key Claim Fresh Proof ClaimWitness → Prop}
    {StageAdmitted : BoundedDepthSecurity.Stage Prior Key Claim Fresh Proof ClaimWitness FreshWitness → Prop}
    {Efficient : (adversary : BoundedDepthSecurity.NifsAdversary Prior Key Claim Fresh Proof ClaimWitness) →
        BoundedDepthSecurity.NifsExtractor FreshWitness adversary → Prop}
    {error : BoundedDepthSecurity.NifsAdversary Prior Key Claim Fresh Proof ClaimWitness → ℝ}
    (assumption : BoundedDepthSecurity.Assumption1 p cap folds PriorLink Holds FreshHolds Admitted Efficient
        error)
    (closed : BoundedDepthSecurity.Closed p Admitted StageAdmitted Efficient)
    (adversary : BoundedDepthSecurity.IvcAdversary Prior Key Claim Fresh Proof ClaimWitness)
    (admitted : StageAdmitted (BoundedDepthSecurity.Stage.start adversary))
    (depth : ℕ)
    (depthBound : ∀ tape ∈ adversary.tape.support, (adversary.output tape).back.length ≤ depth) :
    ENNReal.toReal
          (((↑(BoundedDepthSecurity.reverseStages (PriorLink := PriorLink) (Holds := Holds)
                        (FreshHolds := FreshHolds) (Admitted := Admitted) (StageAdmitted :=
                        StageAdmitted) (Efficient := Efficient) assumption closed adversary
                        admitted depth) :
                    BoundedDepthSecurity.Stage Prior Key Claim Fresh Proof ClaimWitness
                      FreshWitness).tape.toOuterMeasure :
              Set
                  (↑(BoundedDepthSecurity.reverseStages assumption closed adversary admitted
                          depth) :
                      BoundedDepthSecurity.Stage Prior Key Claim Fresh Proof ClaimWitness
                        FreshWitness).Tape →
                ENNReal)
            {tape :
              (↑(BoundedDepthSecurity.reverseStages (PriorLink := PriorLink) (Holds := Holds)
                      (FreshHolds := FreshHolds) (Admitted := Admitted) (StageAdmitted :=
                      StageAdmitted) (Efficient := Efficient) assumption closed adversary admitted
                      depth) :
                  BoundedDepthSecurity.Stage Prior Key Claim Fresh Proof ClaimWitness
                    FreshWitness).Tape |
              BoundedDepthSecurity.Accepted p cap folds PriorLink Holds
                  ((↑(BoundedDepthSecurity.reverseStages (PriorLink := PriorLink) (Holds := Holds)
                            (FreshHolds := FreshHolds) (Admitted := Admitted) (StageAdmitted :=
                            StageAdmitted) (Efficient := Efficient) assumption closed adversary
                            admitted depth) :
                        BoundedDepthSecurity.Stage Prior Key Claim Fresh Proof ClaimWitness
                          FreshWitness).input
                    tape) ∧
                ¬BoundedDepthSecurity.HistoryReturned p Holds FreshHolds
                    ((↑(BoundedDepthSecurity.reverseStages (PriorLink := PriorLink) (Holds :=
                              Holds) (FreshHolds := FreshHolds) (Admitted := Admitted)
                              (StageAdmitted := StageAdmitted) (Efficient := Efficient) assumption
                              closed adversary admitted depth) :
                          BoundedDepthSecurity.Stage Prior Key Claim Fresh Proof ClaimWitness
                            FreshWitness).input
                      tape)
                    ((↑(BoundedDepthSecurity.reverseStages (PriorLink := PriorLink) (Holds :=
                              Holds) (FreshHolds := FreshHolds) (Admitted := Admitted)
                              (StageAdmitted := StageAdmitted) (Efficient := Efficient) assumption
                              closed adversary admitted depth) :
                          BoundedDepthSecurity.Stage Prior Key Claim Fresh Proof ClaimWitness
                            FreshWitness).results
                      tape)}) ≤
        ∑ j : Fin depth,
          error
            (BoundedDepthSecurity.Stage.nifs p
              (↑(BoundedDepthSecurity.reverseStages (PriorLink := PriorLink) (Holds := Holds)
                    (FreshHolds := FreshHolds) (Admitted := Admitted) (StageAdmitted :=
                    StageAdmitted) (Efficient := Efficient) assumption closed adversary admitted
                    (↑j : ℕ)) :
                BoundedDepthSecurity.Stage Prior Key Claim Fresh Proof ClaimWitness FreshWitness)) :=
  @Spec.HyperNova.Construction2.BoundedDepthSecurity.history_failure_le Prior Key Claim Fresh
    Proof ClaimWitness FreshWitness p cap folds PriorLink Holds FreshHolds Admitted StageAdmitted
    Efficient error assumption closed adversary admitted depth depthBound

open Spec.Folding.PiCCS.PaperJoint Lifecycle.PaperAlgebra Lifecycle.BoundedDepth.RandomOracle
open scoped BigOperators
open Classical

/-- In the programmed light-oracle experiment, a selected attempt accepted by the public fold with
distinct source openings has probability below the sampler’s stage loss plus 2⁻⁹⁷. The cap counts
the whole nested stage. The memory oracle, refresh oracle, and retry tapes are fixed. -/
theorem same_attempt_stage_loss_floor
    {logicalWidth : Nat} {publicFits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth logicalWidth}
    {relation : ProductionKey.LogicalRelation logicalWidth publicFits}
    {ajtai : AjtaiKey (logicalWidth := logicalWidth) (publicFits := publicFits)}
    {circuitKeys : Fin 2 → CircuitKey logicalWidth publicFits} {step : AppState → AppWitness → AppState}
    {cubeFits : RingCarrierLayout.carrierWidth logicalWidth ≤ 2 ^ cubeVariables}
    (exports : TerminalBridge.Exports relation ajtai circuitKeys step cubeFits)
    {w tries q : Nat} (seed : PublicReverseProgram.Seed w logicalWidth publicFits)
    (tapes : Nat → Fin tries → RomModel.Oracle logicalWidth publicFits) (eta : Nebula.EtaOracle.Oracle)
    (stage : Nat) (refresh : RefreshFork.Oracle logicalWidth publicFits) (seedBound : seed.QueryBound q)
    (stageCap : LightReverseClock.nestedFreshCap stage tries q ≤ 2^128) :
    LightStageLoss.StageBound exports seed tapes eta stage refresh :=
  LightStageLoss.at_classical_cap exports seed tapes eta stage refresh seedBound stageCap

/-- A prover returning a fixed accepted light fold with a nonzero fresh commitment or public
input cannot supply a second accepted opening by rerunning at the final challenge. -/
theorem replay_only_second_fold
    {logicalWidth : Nat} {publicFits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth logicalWidth}
    (ajtai : AjtaiKey (logicalWidth := logicalWidth) (publicFits := publicFits))
    (actual : IvcWalk.WalkAttempt logicalWidth publicFits) (tries : Nat)
    (light : Spec.HyperNova.Construction2.BoundedDepth.circuitStep actual.link.fold.circuit = .light)
    (accepted : IvcWalk.WalkSucceeds ajtai actual) (nonzero : ¬ PublicFoldOracle.ZeroFresh ajtai actual) :
    (𝔼 words : Fin tries → Lifecycle.RandomOracle.Test.Answer, if (Spec.RandomOracle.tryWords
      (SecondFold.trial ajtai actual (.done actual)) tries words).isNone then (1 : ℝ) else 0) = 1 :=
  SecondFold.replay_only ajtai actual tries light accepted nonzero

open IvcWalk PublicFoldOracle FirstBadFold PublicReverseHistory NebulaSecurity StepRelation TerminalBridge
open Spec.RingRelation.PiRLCAlgebra Spec.Nebula Lifecycle.Nebula Lifecycle.Nebula.EndToEnd

/-- An accepted unreachable output has a first reverse fault even when each available predecessor is supplied. -/
theorem false_first_bad_fold
    {lw : Nat} {publicFits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth lw}
    {relation : ProductionKey.LogicalRelation lw publicFits}
    (ajtai : AjtaiKey (logicalWidth := lw) (publicFits := publicFits)) (keys : Fin 2 → CircuitKey lw publicFits)
    {step : AppState → AppWitness → AppState} {cubeFits : RingCarrierLayout.carrierWidth lw ≤ 2^cubeVariables}
    (exports : Exports relation ajtai keys step cubeFits)
    {w : Nat} (input : MemoryStatement w × IvcSecurity.Output lw publicFits)
    (keysShaped : ∀ k, (keys k).digest.length = 4) (light : LightVisit.Light (initial input.2))
    (control : AppState → AppWitness → Fin 2) (wrong : IvcSecurity.FalseAcceptance ajtai keys exports control input.2) :
    let s := semanticWalk ajtai keys exports input
    ∃ j < input.2.1.iteration, Clear ajtai keys exports s j ∧
      ((visitCollision ajtai keys exports (cursor ajtai keys exports (s j))).isSome ∨
        (j < input.2.1.iteration - 1 ∧ ∃ a, target ajtai keys exports (s j) = some a ∧
          WalkSucceeds ajtai a ∧ NoOpening ajtai a)) :=
  FirstBadFold.false_first ajtai keys exports input keysShaped light control wrong

/-- Two accepted responses with the stated source checks give the pair extractor valid predecessors or a short
kernel vector for the same commitment key. -/
theorem second_fold_or_binding
    {lw : Nat} {publicFits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth lw}
    (ajtai : AjtaiKey (logicalWidth := lw) (publicFits := publicFits))
    {a b : WalkAttempt lw publicFits} (o : LightFork.Oracle lw publicFits)
    (changed : rhoAt Fidelity.spongeOracle a ≠ rhoAt o b)
    (light : HyperNova.Construction2.BoundedDepth.circuitStep a.link.fold.circuit = .light)
    (accepted : WalkSucceeds ajtai a) (other : (LightFork.game ajtai b.link.fold.key).Succeeds o b)
    (running : b.link.fold.input = a.link.fold.input) (fresh : b.link.fold.fresh = a.link.fold.fresh)
    (z : Terminal.Witness (logicalWidth := lw) (publicFits := publicFits))
    (opens : (semantics ajtai).commit z = a.link.fold.fresh.commitments ⟨0,by decide⟩)
    (short : (semantics ajtai).normBounded 2 z)
    (rows : (semantics ajtai).ccsSatisfied (freshStatement a.link.fold.key.relation a.link.fold.fresh).constraintSystem z)
    (evals : (semantics ajtai).evaluations (a.link.fold.key.system ajtai)
      (runningFromFreshAt ajtai b (o (rhoAddress b)) z) a.link.fold.input.point = #[a.link.fold.input.evaluations]) :
    let candidate := freshFromPair ajtai a b o changed
    WalkExtracted ajtai a (runningFromFresh ajtai a candidate, candidate) ∨
      ∃ kernel : Binding.ShortKernelVector ajtai ((a.bound + 128) + (b.bound + 128)),
        kernel.vector = fun i => ZMod.valMinAbs (n := fieldModulus)
          (runningFromFresh ajtai a z i - runningFromFreshAt ajtai b (o (rhoAddress b)) z i) :=
  FirstBadFold.second_or_kernel ajtai o changed light accepted other running fresh z opens short rows evals

/-- For the checked memory experiment, a full reverse history can also end at a memory or state-link fault. -/
theorem memory_first_bad_fold
    {lw : Nat} {publicFits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth lw}
    {relation : ProductionKey.LogicalRelation lw publicFits}
    (ajtai : AjtaiKey (logicalWidth := lw) (publicFits := publicFits)) (keys : Fin 2 → CircuitKey lw publicFits)
    {step : AppState → AppWitness → AppState} {cubeFits : RingCarrierLayout.carrierWidth lw ≤ 2^cubeVariables}
    (exports : Exports relation ajtai keys step cubeFits)
    {p : Plan} (app : PortApp p.toGeometry)
    (sample : MemoryStatement app.width × IvcSecurity.Output lw publicFits) (valid : p.Valid)
    (keysShaped : ∀ k, (keys k).digest.length = 4) (program : exports.program = MemoryApp.program p.toGeometry app)
    (control : AppState → AppWitness → Fin 2) (light : LightVisit.Light (initial sample.2)) :
    let s := semanticWalk ajtai keys exports sample
    let x := experiment app ajtai keys exports
    let d := p.sMax * p.n
    x.Bad app (Checked app ajtai keys (step := step) control) (s d) →
      (∃ j < d, FirstCollision ajtai keys exports s j ∨ (Clear ajtai keys exports s j ∧
        j < sample.2.1.iteration - 1 ∧ InvalidAt ajtai keys exports s j)) ∨
      (Clear ajtai keys exports s d ∧
        (x.StateLinkCollision app (s d) ∨ x.ChainCollision app (s d) ∨ x.Unbalanced app (s d))) :=
  FirstBadFold.memory_first ajtai keys exports app sample valid keysShaped program control light

open FirstBadChance
open scoped FirstBadChance

/-- First intrinsically invalid fold on the bounded reverse walk, with independent capped binding searches.
The event of acceptance only by the deployed verifier remains in the bound. -/
theorem first_invalid_silent_chance
    {lw : Nat} {publicFits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth lw}
    {relation : ProductionKey.LogicalRelation lw publicFits} (ajtai : AjtaiKey (logicalWidth := lw) (publicFits := publicFits))
    (circuitKeys : Fin 2 → CircuitKey lw publicFits) {step : AppState → AppWitness → AppState}
    {cubeFits : RingCarrierLayout.carrierWidth lw ≤ 2^cubeVariables} (exports : Exports relation ajtai circuitKeys step cubeFits)
    {w tries q : Nat} (seed : PublicReverseProgram.Seed w lw publicFits) (tapes : Nat → Fin tries → RomModel.Oracle lw publicFits)
    (eta : Lifecycle.Nebula.EtaOracle.Oracle) (dummy : WalkAttempt lw publicFits) (refresh : RefreshFork.Oracle lw publicFits)
    (seedBound : seed.QueryBound q) (depth budget runs : Nat) (positive : 0 < budget) :
    let s := fun o j => publicSample ajtai circuitKeys exports seed tapes eta j (o,refresh)
    let c := fun j => publicStage ajtai circuitKeys exports seed tapes eta dummy j refresh
    let bad := fun o j => FirstInvalid ajtai circuitKeys exports (s o) j
    let game := LightFork.game ajtai (circuitKeys 0)
    let cost := fun j => LightReverseClock.nestedFreshCap j tries q
    (𝔼 o, 𝔼 coins, if ∃ j : Fin depth, bad o j ∧ (miss ajtai (circuitKeys 0) (c j) budget runs coins).isNone
      then (1:ℝ) else 0) ≤
      (𝔼 o, if ∃ j : Fin depth, bad o j ∧ ¬ Lifecycle.RandomOracle.Fork.Succeeds game (c j) o then (1:ℝ) else 0) +
        ∑ j : Fin depth, (hashAndTests ajtai (circuitKeys 0) (c j) (cost j) + (3*(cost j:ℝ)+61)/budget + 1/(runs+1:ℝ)) :=
  FirstBadChance.first_unresolved_le ajtai circuitKeys exports seed tapes eta dummy refresh seedBound depth budget runs positive

/-- The first invalid light fold on the shared Poseidon2 history is bounded by the chance of finding a binding kernel,
the audit event's real-to-ideal gap and the finite oracle reduction at each stage. -/
theorem shared_transcript_first_invalid
    {lw : Nat} {publicFits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth lw}
    {relation : ProductionKey.LogicalRelation lw publicFits} (ajtai : AjtaiKey (logicalWidth := lw) (publicFits := publicFits))
    (keys : Fin 2 → CircuitKey lw publicFits) {step : AppState → AppWitness → AppState}
    {cubeFits : RingCarrierLayout.carrierWidth lw ≤ 2^cubeVariables} (exports : Exports relation ajtai keys step cubeFits)
    {w : Nat} {Coin : Type} [Fintype Coin] (sources : Coin → PublicReverseProgram.Seed w lw publicFits)
    (eta : Lifecycle.Nebula.EtaOracle.Oracle) (dummy : WalkAttempt lw publicFits)
    {q : Nat} (seedBound : ∀ x, (sources x).QueryBound q) (tries depth probes budget runs : Nat)
    (probesPos : 0 < probes) (budgetPos : 0 < budget) :
    let c := fun j x => SharedTranscript.stage ajtai keys exports (sources x) eta dummy tries j
    let bad := fun x j => FirstInvalid ajtai keys exports
      (fun d => SharedTranscript.history ajtai keys exports (sources x) eta tries d Fidelity.spongeOracle) j
    (𝔼 x, if ∃ j : Fin depth, bad x j then (1:ℝ) else 0) ≤
      (𝔼 x, 𝔼 coins, if ∃ j : Fin depth, (miss ajtai (keys 0) (c j x) budget runs coins).isSome then (1:ℝ) else 0) +
      ∑ j : Fin depth, (SharedTranscript.transferGap ajtai (keys 0) (c j) probes budget runs +
        𝔼 x, SharedTranscript.idealPrice ajtai (keys 0) (c j x) (LightReverseClock.nestedFreshCap j tries q) probes budget runs) :=
  SharedTranscript.first_invalid_le ajtai keys exports eta dummy sources seedBound tries depth probes budget runs probesPos budgetPos

/-- Source reads on the shared transcript include the full prefix of each audit probe, every capped
binding search and each complete memory retry. Solver setup and per-step work have separate prices. -/
theorem shared_transcript_replay_work
    {lw : Nat} {publicFits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth lw}
    {relation : ProductionKey.LogicalRelation lw publicFits} (ajtai : AjtaiKey (logicalWidth := lw) (publicFits := publicFits))
    (keys : Fin 2 → CircuitKey lw publicFits) {step : AppState → AppWitness → AppState}
    {cubeFits : RingCarrierLayout.carrierWidth lw ≤ 2^cubeVariables} (exports : Exports relation ajtai keys step cubeFits)
    {w q : Nat} (seed : PublicReverseProgram.Seed w lw publicFits) (eta : Lifecycle.Nebula.EtaOracle.Oracle)
    (dummy : WalkAttempt lw publicFits) (seedBound : seed.QueryBound q) (tries live depth probes budget runs m : Nat)
    (row : Fin probes → LightFork.Oracle lw publicFits) (coins : Fin runs → Fin budget → LightFork.Oracle lw publicFits)
    (select : NebulaSecurity.Sample w lw publicFits → Lifecycle.Nebula.EtaOracle.Point)
    (memory : Fin m → Lifecycle.Nebula.EtaOracle.Oracle) (stepWork setupAndFinish : Nat) :
    let raw := fun j => PublicReverseProgram.program ajtai keys exports seed j (fun _ => (none : LightReverseClock.TableId tries))
    let answers := fun (o : LightFork.Oracle lw publicFits) e =>
      Spec.RandomOracle.Joint.answers (fun p : LightReverseClock.Draw lw publicFits tries => RomModel.answers (o,Fidelity.spongeOracle) p.2) e
    let reads := fun j o => ((raw j).queries (answers o eta)).length
    let c := fun j => SharedTranscript.stage ajtai keys exports seed eta dummy tries j
    let checked := (raw depth).thenQuery fun s => .inr (select s)
    let cap := fun j => LightReverseClock.nestedFreshCap j tries q
    (∑ j : Fin live, SharedTranscript.auditWork ajtai (keys 0) (c j) Fidelity.spongeOracle (reads j) probes budget runs row coins stepWork setupAndFinish) +
      (checked.queries (answers Fidelity.spongeOracle eta)).length +
      (∑ i, ((checked.queries (answers Fidelity.spongeOracle (memory i))).length + 1)) ≤
      (∑ j : Fin live, ((cap j+34+probes*(cap j+1)) + runs*(setupAndFinish+budget*(cap j+stepWork)))) +
      ((1+m)*(cap depth+1)+m) :=
  SharedTranscript.history_reads ajtai keys exports seed eta dummy seedBound tries live depth probes budget runs m row coins select
    memory stepWork setupAndFinish

end NightstreamFPrime.Claims.Ivc
