import ProtogaLattice.Proofs.History.Extraction.FromOpenings
import ProtogaLattice.Proofs.History.Extraction.Root.Claim
import ProtogaLattice.Proofs.History.Extraction.Root.Replay

/-! # Adaptive history extraction from submitted bytes -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SubmittedHistory

open CompactRecursiveChain InitialHistoryChain InitialHistoryRecord HistoryChainLoss

open Protocols.IVC PhysicalRecursiveStage PhysicalBitProgram PhysicalTapeUpdate HistoryChainExperiment in
theorem root_from_decoder (base : Wire) (fallback : Application) (decode : List Bool → List Bool)
    (control slope fixed : ℕ) (decoder : AffineMachine control slope fixed raw raw decode)
    (correct : ∀ z bs, decode (FoldProjectionMachine.frame (seedBits (List.ofFn z)) bs) =
      source (HistoryRootClaim.input z (HistoryRootClaim.select base fallback z bs)))
    {a : ℕ → ℕ} (A : Run a) {attack : MachineProfile} (admitted : attack.Admits a A) :
    Nonempty (TapeMachine (PhysicalTapeUpdate.profile (HistoryRootReplay.framedProfile attack) control slope fixed)
      (rootEncoding a) raw (source ∘ HistoryRootClaim.claim base fallback A)) := by
  obtain ⟨read⟩ := HistoryRootReplay.framed A admitted
  have encoded : (decode ∘ (fun u : Root a => FoldProjectionMachine.frame (seedBits (List.ofFn u.1)) (attackOutput A u))) =
      source ∘ HistoryRootClaim.claim base fallback A := funext fun u => correct u.1 (attackOutput A u)
  exact encoded ▸ PhysicalTapeUpdate.thenRun read decoder

open Protocols.IVC HistoryChainExperiment HistoryOpeningChain KeyedAccumulatorBreak in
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
              (∑ j ∈ Finset.range depth, ε j) + δstate + δacc + δsis := by
  obtain ⟨rc,sc,rt,st,extract⟩ := HistoryFromOpenings.extract
  refine ⟨rc,sc,rt,st,?_⟩
  intro base fallback attack depth budget ε a A admitted one
  obtain ⟨m⟩ := HistoryRootClaim.producer base fallback A admitted
  exact extract A attack admitted base _ (HistoryRootClaim.setup base fallback A)
    (HistoryRootClaim.decoded base fallback A) depth budget ε one _
    (Polynomial.C (HistoryRootClaim.width base fallback attack))
    (fun u => by simpa only [Polynomial.eval_C] using HistoryRootClaim.sized base fallback A admitted u) m

open Protocols.IVC HistoryChainExperiment HistoryOpeningChain KeyedAccumulatorBreak in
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
          ∀ (a : ℕ → ℕ) (A : Run a), attack.Admits a A →
            ∃ (e : ℕ → ℕ) (E : Run e), (HistorySelection.profile depth wire attack).Admits e E ∧
              advantage 32 (missingHistory wire depth) A E ≤
                (∑ j ∈ Finset.range depth, ε j) + δstate + δacc + δsis := by
  obtain ⟨rc,sc,rt,st,extract⟩ := from_submitted_bytes
  refine ⟨rc,sc,rt,st,?_⟩
  intro base fallback attack depth budget ε opening wire final
  let result {a} (A : Run a) (h : attack.Admits a A) :=
    extract base fallback attack depth budget ε A h (opening A h)
  refine ⟨fun A h => (result A h).choose, ?_⟩
  intro δstate δacc δsis security
  apply (HistorySelection.characterization depth wire attack _).mpr
  intro a A h
  obtain ⟨state,acc,sis⟩ := security A h
  exact (HistorySelection.lower_bound depth wire A _).trans
    ((result A h).choose_spec.2 δstate δacc δsis state acc sis)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SubmittedHistory
