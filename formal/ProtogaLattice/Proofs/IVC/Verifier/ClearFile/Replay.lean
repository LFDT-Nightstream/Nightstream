import ProtogaLattice.Proofs.History.Checkpoint.Recovery.Stage
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.History

/-! # Kind-14 history recovery from deployed predecessor replay -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open CompactRecursiveChain InitialHistoryChain InitialHistoryRecord HistoryChainLoss

open Protocols.IVC HistoryChainExperiment HistoryOpeningChain Kind14History Kind14Arguments in
/-- The replay must fit each reached prefix's machine budget. The two per-stage losses
charge unrecovered checked submissions and reported digest collisions on the actual tapes. -/
theorem kind14_replay_extraction : ∃ (rc sc : ℕ) (rt st : Polynomial ℕ),
    ∀ {a : ℕ → ℕ} (A : Run a) (attack : MachineProfile) (_ : attack.Admits a A)
      (fallback : Application)
      (budget : Schedule) (retry digest : ℕ → ℚ)
      (_ : CheckpointPending.ReplayStages (root (caller fallback) A) 64 budget retry digest),
      let w := Polynomial.C (width (caller fallback) attack)
      let root := AdaptiveUpdateStage.boundedProfile (rootProfile (caller fallback) attack) w rc rt
      let width := (Polynomial.X + 1 + rt * Polynomial.C rc).comp w
      let final := profileAfter budget sc st 64 0 root width
      ∃ ch : ExperimentChain (Kind14History.root (caller fallback) A) 64,
        let E := PhysicalHistoryExtractor.run ch PhysicalHistoryOutput.output
        (PhysicalHistoryExtractor.profile ch (PhysicalHistoryOutput.profile final)).Admits (fun _ => privateWidth ch) E ∧
        ∀ δstate δacc δsis : ℚ,
          BoundedSuccess KeyedAccumulatorBreak.keyedStateBranchCollision
            (PhysicalHistoryMsis.reporterProfile ch (PhysicalHistoryHash.profile final) (attack.tape.eval 256)) δstate →
          PhysicalHistoryRecovery.accumulatorMass ch ≤ δacc →
          BoundedSuccess (keySolutionWins 17 (2^19) Params.v1.chainMSIS)
            (PhysicalHistoryMsis.reporterProfile ch (PhysicalHistoryMsis.vectorProfile final) (attack.tape.eval 256)) δsis →
          advantage 32 missingHistoryFile A E ≤
            (∑ j ∈ Finset.range 64, (retry j + digest j)) + δstate + δacc + δsis := by
  obtain ⟨rc,sc,rt,st,extract⟩ := Kind14Arguments.extraction
  refine ⟨rc,sc,rt,st,?_⟩
  intro a A attack admitted fallback budget retry digest stages
  exact extract A attack admitted fallback budget _ (CheckpointPending.one_stage stages)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame
