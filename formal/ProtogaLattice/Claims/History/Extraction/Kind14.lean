import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.Replay
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.Work

/-! # Kind-14 extraction and work -/

namespace ProtogaLattice.Claims.HistoryExtraction

open Exec.IVC.AdaptiveFoldGame CompactRecursiveChain InitialHistoryChain InitialHistoryRecord HistoryChainLoss

open Protocols.IVC HistoryChainExperiment HistoryOpeningChain Kind14History Kind14Arguments in
/-- In the pinned package's argument encoding, the application and kind-14 proof can depend on
the seed. The canonical history reader charges missed openings, state and accumulator collisions,
and seeded Module-SIS. The caller and declared attacker profile bound the root table size. -/
theorem kind14_extraction : ∃ (rc sc : ℕ) (rt st : Polynomial ℕ),
    ∀ {a : ℕ → ℕ} (A : Run a) (attack : MachineProfile) (_ : attack.Admits a A)
      (fallback : Application)
      (budget : Schedule) (ε : ℕ → ℚ) (_ : OneStage (root (caller fallback) A) 64 budget ε),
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
            (∑ j ∈ Finset.range 64, ε j) + δstate + δacc + δsis :=
  Kind14Arguments.extraction

open Protocols.IVC HistoryChainExperiment HistoryOpeningChain Kind14History Kind14Arguments in
/-- The replay must fit each reached prefix's machine budget. The two per-stage losses
charge unrecovered checked submissions and reported digest collisions on the actual tapes. -/
theorem kind14_replay_extraction : ∃ (rc sc : ℕ) (rt st : Polynomial ℕ),
    ∀ {a : ℕ → ℕ} (A : Run a) (attack : MachineProfile) (_ : attack.Admits a A)
      (fallback : Application)
      (budget : Schedule) (retry digest : ℕ → ℚ)
      (_ : Exec.IVC.CheckpointPending.ReplayStages (root (caller fallback) A) 64 budget retry digest),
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
            (∑ j ∈ Finset.range 64, (retry j + digest j)) + δstate + δacc + δsis :=
  Exec.IVC.AdaptiveFoldGame.kind14_replay_extraction

open Protocols.IVC Kind14Arguments Kind14Work in
/-- At a specified success probability, inversion of any valid history-loss envelope gives
a lower bound on the least work needed to make the clear verifier accept a false run. -/
theorem kind14_work (fits : ℕ → MachineProfile → Prop) (target : ℚ) (upper : ℕ → ℚ)
    (sound : ∀ w profile, fits w profile → ∀ (a : ℕ → ℕ) (A : Run a), profile.Admits a A →
      ∃ (e : ℕ → ℕ) (E : Run e), advantage 32 missingHistoryFile A E ≤ upper w) :
    (⨅ w : {w : ℕ // target ≤ upper w}, (w.val : ℕ∞)) ≤ workFactor fits target :=
  lower_bound fits target upper sound

end ProtogaLattice.Claims.HistoryExtraction
