import ProtogaLattice.Claims.Security.Open.Security
import ProtogaLattice.Proofs.History.Extraction.SubmittedHistory

/-! # Extraction from submitted bytes -/

namespace ProtogaLattice.Claims.HistoryExtraction

open Exec.IVC.AdaptiveFoldGame CompactRecursiveChain InitialHistoryChain InitialHistoryRecord HistoryChainLoss

open Protocols.IVC PhysicalRecursiveStage PhysicalBitProgram HistoryChainExperiment in
/-- Replay the admitted attacker on the original root seed and tape. The seed-input mean
time is charged once, alongside the affine cost of repacking the tape. -/
theorem replay_attacker {a : ℕ → ℕ} (A : Run a) {attack : MachineProfile} (admitted : attack.Admits a A) :
    Nonempty (TapeMachine (HistoryRootReplay.profile attack) (rootEncoding a) raw (attackOutput A)) :=
  HistoryRootReplay.replay A admitted

open Protocols.IVC PhysicalRecursiveStage PhysicalBitProgram PhysicalTapeUpdate HistoryChainExperiment in
/-- A decoder implemented on framed public seed and submission bytes can be reused for every
admitted attacker. Invalid submissions must map to the canonical rejecting record. -/
theorem root_from_decoder (base : Wire) (fallback : Application) (decode : List Bool → List Bool)
    (control slope fixed : ℕ) (decoder : AffineMachine control slope fixed raw raw decode)
    (correct : ∀ z bs, decode (FoldProjectionMachine.frame (seedBits (List.ofFn z)) bs) =
      source (HistoryRootClaim.input z (HistoryRootClaim.select base fallback z bs)))
    {a : ℕ → ℕ} (A : Run a) {attack : MachineProfile} (admitted : attack.Admits a A) :
    Nonempty (TapeMachine (PhysicalTapeUpdate.profile (HistoryRootReplay.framedProfile attack) control slope fixed)
      (rootEncoding a) raw (source ∘ HistoryRootClaim.claim base fallback A)) :=
  SubmittedHistory.root_from_decoder base fallback decode control slope fixed decoder correct A admitted

open Protocols.IVC HistoryChainExperiment in
/-- The selected root is eligible exactly when the submitted bytes decode to a verified
claim within depth; failed decodes use a rejecting one-step claim on the same seed. -/
theorem eligible_submission (base : Wire) (fallback : Application) {a : ℕ → ℕ} (A : Run a)
    (depth : ℕ) (u : Root a) :
    accepted depth (HistoryRootClaim.claim base fallback A u) ↔ ∃ v : HistoryRootClaim.Statement u.1,
      (base.statement (List.ofFn u.1)).decode (attackOutput A u) = some v ∧
      v.2.steps ≤ depth ∧ clearAccepts v.1 (List.ofFn u.1) v.2 :=
  HistoryRootClaim.accepted_iff base fallback A depth u

open Protocols.IVC HistoryChainExperiment HistoryOpeningChain KeyedAccumulatorBreak in
/-- For every admitted attacker, decode its submitted bytes at their actual seed. A finite
root table fixes the resource bound before the attacker is chosen. Opening knowledge is required
at every reachable eligible prefix. The primitive and accumulator bounds refer to the selected
chain. The root table’s control grows exponentially. -/
theorem from_submitted_bytes : ∃ (rc sc : ℕ) (rt st : Polynomial ℕ),
    ∀ (base : Wire) (fallback : Application) (attack : MachineProfile) (depth : ℕ)
      (budget : Schedule) (ε : ℕ → ℚ) {a : ℕ → ℕ} (A : Run a) (_ : attack.Admits a A)
      (_ : OneStage (HistoryRootClaim.claim base fallback A) depth budget ε),
      let final := HistoryRootClaim.submittedProfile base fallback attack depth budget rc sc rt st
      ∃ ch : ExperimentChain (HistoryRootClaim.claim base fallback A) depth,
        let E := PhysicalHistoryExtractor.run ch PhysicalHistoryOutput.output
        (PhysicalHistoryExtractor.profile ch (PhysicalHistoryOutput.profile final)).Admits
            (fun _ => privateWidth ch) E ∧
          ∀ δstate δacc δsis : ℚ,
            BoundedSuccess keyedStateBranchCollision
              (PhysicalHistoryMsis.reporterProfile ch (PhysicalHistoryHash.profile final) (attack.tape.eval 256)) δstate →
            PhysicalHistoryRecovery.accumulatorMass ch ≤ δacc →
            BoundedSuccess (keySolutionWins 17 (2^19) Params.v1.chainMSIS)
              (PhysicalHistoryMsis.reporterProfile ch (PhysicalHistoryMsis.vectorProfile final) (attack.tape.eval 256)) δsis →
            advantage 32 (missingHistory (PhysicalHistoryOutput.wire base) depth) A E ≤
              (∑ j ∈ Finset.range depth, ε j) + δstate + δacc + δsis :=
  SubmittedHistory.from_submitted_bytes

open Protocols.IVC HistoryChainExperiment HistoryOpeningChain KeyedAccumulatorBreak in
/-- Choose a chain for each admitted attacker before specifying the primitive advantages.
At the finite history-table profile this yields the witnesses-only adaptive IVC experiment
with one budget for every attacker. Each accumulator bound refers to the chosen chain. -/
theorem adaptive_ivc_from_submissions : ∃ (rc sc : ℕ) (rt st : Polynomial ℕ),
    ∀ (base : Wire) (fallback : Application) (attack : MachineProfile) (depth : ℕ)
      (budget : Schedule) (ε : ℕ → ℚ)
      (_ : ∀ {a} (A : Run a), attack.Admits a A →
        OneStage (HistoryRootClaim.claim base fallback A) depth budget ε),
      let wire := PhysicalHistoryOutput.wire base
      let final := HistoryRootClaim.submittedProfile base fallback attack depth budget rc sc rt st
      ∃ choose : ∀ {a} (A : Run a), attack.Admits a A →
          ExperimentChain (HistoryRootClaim.claim base fallback A) depth,
        ∀ δstate δacc δsis : ℚ,
          (∀ {a} (A : Run a) (h : attack.Admits a A),
            let ch := choose A h
            BoundedSuccess keyedStateBranchCollision
              (PhysicalHistoryMsis.reporterProfile ch (PhysicalHistoryHash.profile final) (attack.tape.eval 256)) δstate ∧
            PhysicalHistoryRecovery.accumulatorMass ch ≤ δacc ∧
            BoundedSuccess (keySolutionWins 17 (2^19) Params.v1.chainMSIS)
              (PhysicalHistoryMsis.reporterProfile ch (PhysicalHistoryMsis.vectorProfile final) (attack.tape.eval 256)) δsis) →
          OpenSecurity.adaptive_ivc depth wire attack (HistorySelection.profile depth wire attack)
            ((∑ j ∈ Finset.range depth, ε j) + δstate + δacc + δsis) :=
  SubmittedHistory.adaptive_ivc_from_submissions

end ProtogaLattice.Claims.HistoryExtraction
