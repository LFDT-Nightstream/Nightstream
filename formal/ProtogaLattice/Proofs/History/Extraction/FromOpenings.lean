import ProtogaLattice.Proofs.History.Extraction.Opening.Chain
import ProtogaLattice.Proofs.History.Extraction.Physical.Recovery

/-! # Adaptive history extraction from one-stage knowledge on induced prefixes -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryFromOpenings

open Protocols.IVC PhysicalBitProgram PhysicalRecursiveStage AdaptiveChildStage InitialHistoryRecord
open HistoryChainExperiment HistoryChainLoss HistoryOpeningChain
open KeyedAccumulatorBreak (keyedStateBranchCollision)

theorem extract : ∃ (rc sc : ℕ) (rt st : Polynomial ℕ),
    ∀ {a : ℕ → ℕ} (A : Run a) (attack : MachineProfile) (_ : attack.Admits a A)
      (base : Wire) (claim : Root a → Input) (_ : ∀ u, (claim u).1.seed = u.1)
      (_ : ∀ u, decodedStatement (PhysicalHistoryOutput.wire base) (claim u) (attackOutput A u))
      (depth : ℕ) (budget : Schedule) (ε : ℕ → ℚ) (_ : OneStage claim depth budget ε)
      (p : MachineProfile) (w : Polynomial ℕ)
      (_ : ∀ t, (source (claim t)).length ≤ w.eval ((rootEncoding a).encode t).length)
      (_ : TapeMachine p (rootEncoding a) raw (source ∘ claim)),
      let root := AdaptiveUpdateStage.boundedProfile p w rc rt
      let width := (Polynomial.X + 1 + rt * Polynomial.C rc).comp w
      let final := profileAfter budget sc st depth 0 root width
      ∃ ch : ExperimentChain claim depth,
        let E := PhysicalHistoryExtractor.run ch PhysicalHistoryOutput.output
        (PhysicalHistoryExtractor.profile ch (PhysicalHistoryOutput.profile final)).Admits (fun _ => privateWidth ch) E ∧
        ∀ δstate δacc δsis : ℚ,
          BoundedSuccess keyedStateBranchCollision
            (PhysicalHistoryMsis.reporterProfile ch (PhysicalHistoryHash.profile final) (attack.tape.eval 256)) δstate →
          PhysicalHistoryRecovery.accumulatorMass ch ≤ δacc →
          BoundedSuccess (keySolutionWins 17 (2^19) Params.v1.chainMSIS)
            (PhysicalHistoryMsis.reporterProfile ch (PhysicalHistoryMsis.vectorProfile final) (attack.tape.eval 256)) δsis →
          advantage 32 (missingHistory (PhysicalHistoryOutput.wire base) depth) A E ≤
            (∑ j ∈ Finset.range depth, ε j) + δstate + δacc + δsis := by
  obtain ⟨rc,sc,rt,st,make⟩ := HistoryOpeningChain.build
  refine ⟨rc,sc,rt,st,?_⟩
  intro a A attack admitted base claim seed decoded depth budget ε one p w sized producer root width final
  obtain ⟨ch,within,_,⟨records⟩⟩ := make claim seed depth budget ε one p w sized producer
  obtain ⟨read⟩ := PhysicalHistoryOutput.producer records
  refine ⟨ch,PhysicalHistoryExtractor.admitted ch _ read,?_⟩
  intro δstate δacc δsis hstate hacc hsis
  have result := (PhysicalHistoryRecovery.recovery ch A base seed decoded records
    _ (admitted.1 256) _ _ _ hstate hacc hsis).2
  have errors := HistoryOpeningSchedule.sum_le ch _ 0 ε within
  simp only [Nat.zero_add] at errors
  simpa only [add_assoc] using result.trans (add_le_add errors (le_refl (δstate + δacc + δsis)))

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryFromOpenings
