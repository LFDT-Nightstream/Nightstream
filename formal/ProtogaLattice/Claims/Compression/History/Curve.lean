import ProtogaLattice.Proofs.Compression.Transfer.RegisteredCurve
import ProtogaLattice.Proofs.Compression.Transfer.Thresholds

/-! # Registered verifier success and the inverse work factor -/

namespace ProtogaLattice.Claims.CompressedHistory

open Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.BatchHistory Protocols.IVC Compression.Game
  Exec.Circuit AdaptiveFoldGame AkitaRegisteredJoin ReplayWork AkitaCheckpoint
open scoped BigOperators Classical
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] v1LaneIVC chance Finset.expect verifyRegisteredBits
set_option maxRecDepth 4096

variable {e k : ℕ} (h8 : 4+4 < 2^e) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Exec.Span)

theorem kind15_registered_curve (st : Fin k → CompressedPrefix.Statement) (key : CompressedTranscript.Key)
    (budget W Q H hf ha : ℕ) (fold akita : SolverCost) (runs : k ≤ 64)
    (hB : ∀ c, V1LaneFits h8 (B c) (spans c))
    (published : List Bool) (foldControl akitaControl : ℕ)
    (rate : AkitaFamily.Target → ℝ)
    (nonneg : ∀ I, 0 ≤ rate I) (aggregate : ∑ I, rate I ≤ 1/2^ha)
    (foldHard : Solver.Hard published foldControl
      (keySolutionWins 17 (2^19) Params.v1.chainMSIS ScheduledFile.pinnedSeed) (1/2^hf))
    (akitaHard : ∀ I, Solver.Hard published akitaControl (AkitaFamily.wins I) (rate I))
    (attackControl : ℕ)
    (couple : ∀ A : Solver, A.Admitted published attackControl → A.mean ≤ W →
      ∃ (p : JointOpening A.Coins (RegisteredLayout.setup h8 B spans).game Q)
        (report : p.Tape → Option AkitaFamily.Report) (machines : AkitaFamily.Target → Paired p.Tape),
        chance (fun t => p.unmatched
          (A.cut H (verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans
            (RegisteredLayout.setup h8 B spans) rfl rfl key false
            (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)) 0 budget))
          (statements h8 ScheduledFile.pinnedSeed B spans) t ∧ report t = none) ≤ 1/2^19 ∧
        chance (fun t => AkitaFamily.digest (report t)) ≤ 1/2^19 ∧
        chance (fun t => AkitaFamily.capacity (report t)) ≤ 1/2^19 ∧
        (∀ I, (machines I).solver.Admitted published akitaControl ∧
          (machines I).solver.mean ≤ akita.charge A.mean) ∧
        (∀ I, AkitaFamily.Emits report I (machines I)) ∧
        ∀ c, ∃ ch : Chain (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).scheme
            (v1LaneRelations h8 ScheduledFile.pinnedSeed (B c) (spans c))
            (fromStrategy h8 ScheduledFile.pinnedSeed B spans
              (RegisteredLayout.setup h8 B spans) Q c p.strategy) 63,
          ch.Efficient (fun A E =>
            ((E.failures (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).scheme
                (v1LaneRelations h8 ScheduledFile.pinnedSeed (B c) (spans c))).card : ℝ) ≤
              (adaptiveRate Q + 1/2^23) * Fintype.card (A.Tape × E.Coins)) ∧
          chance (collision (v1LaneIVC h8 ScheduledFile.pinnedSeed (B c) (spans c)).scheme ch.last) ≤ 1/2^19 ∧
          ∃ em : Paired ch.last.Tape, em.solver.Admitted published foldControl ∧
            em.solver.mean ≤ fold.charge A.mean ∧
            EmitsKernel (v1LaneRelations h8 ScheduledFile.pinnedSeed (B c) (spans c))
              (breakBits h8 (B c) (spans c)) ch.last em)
    (A : Solver) (admitted : A.Admitted published attackControl) :
    let success := chance (fun r => ∃ c, verifiedFalseHistory h8 ScheduledFile.pinnedSeed B spans
      (verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans
        (RegisteredLayout.setup h8 B spans) rfl rfl key false
        (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)) 0 budget)
      c (A.output r))
    (A.mean ≤ W → success ≤ successBound k Q H hf ha fold akita A.mean) ∧
    (∀ target : ℝ, target ≤ success →
      min (W:ℝ) ((target - fixedLoss k Q hf ha fold akita) / slope k H hf ha fold akita) ≤ A.mean) ∧
    (∀ target : ℝ, successBound k Q H hf ha fold akita W < target → target ≤ success → (W:ℝ) < A.mean) :=
  BatchHistory.registered_curve h8 B spans st key budget W Q H hf ha fold akita runs hB
    published foldControl akitaControl rate nonneg aggregate foldHard akitaHard
    attackControl couple A admitted

theorem kind15_small_exponent (ha : ℕ) :
    (∃ H, successBound 32 H H 137 ha (replayFold H (2^32)) (replayAkita H (2^32)) (2^22) < 1/2^10) ↔
      128 ≤ ha :=
  BatchHistory.small_exponent ha

theorem kind15_small_range (H : ℕ) :
    successBound 32 H H 137 128 (replayFold H (2^32)) (replayAkita H (2^32)) (2^22) < 1/2^10 ↔
      9385652786 ≤ H ∧ H ≤ 18842781519 :=
  BatchHistory.small_range H

theorem kind15_small_queries :
    successBound 32 (2^24) (2^34) 137 118
      (replayFold (2^24) (2^32)) (replayAkita (2^24) (2^32)) (2^22) < 1/2^10 :=
  BatchHistory.small_queries

theorem kind15_small_cutoff :
    successBound 32 (2^29) (2^29) 137 118
      (replayFold (2^29) (2^32)) (replayAkita (2^29) (2^32)) (2^22) < 1/2^5 :=
  BatchHistory.small_half

theorem kind15_forty_impossible (H : ℕ) :
    (1:ℝ)/2^10 ≤ successBound 32 H H 137 190 (replayFold H (2^64)) (replayAkita H (2^64)) (2^40) :=
  BatchHistory.forty_impossible H

theorem kind15_forty_cutoff :
    successBound 32 (2^50) (2^50) 137 190
      (replayFold (2^50) (2^64)) (replayAkita (2^50) (2^64)) (2^40) < 1/2^8 :=
  BatchHistory.forty_half

theorem kind15_hundred_impossible (H : ℕ) :
    1 ≤ successBound 32 H H 177 214 (replayFold H (2^100)) (replayAkita H (2^100)) (2^100) :=
  BatchHistory.hundred_impossible H

theorem kind15_hundred_linear :
    successBound 32 (2^106) (2^106) 137 118 ⟨0,2^29⟩ ⟨0,2^15⟩ (2^100) < 28/100 :=
  BatchHistory.hundred_linear

theorem kind15_hundred_maximum (a : ℕ) :
    (∃ H, successBound 32 H H 137 107 ⟨0,2^29⟩ ⟨0,a⟩ (2^100) < 1/2) ↔ a ≤ 44 :=
  BatchHistory.hundred_maximum a

theorem kind15_small_ratio (g : ℕ) (pos : 0 < g) :
    (∃ Q, successBound 32 Q (workCut g Q) 137 118 (replayFold Q (2^32)) (replayAkita Q (2^32))
      (2^22) < 1/2^10) ↔ 910 ≤ g :=
  BatchHistory.small_ratio g pos

theorem kind15_forty_ratio (g : ℕ) (pos : 0 < g) :
    (∃ Q, successBound 32 Q (workCut g Q) 137 190 (replayFold Q (2^64)) (replayAkita Q (2^64))
      (2^40) < 1/2^10) ↔ 7 ≤ g :=
  BatchHistory.forty_ratio g pos

theorem kind15_hundred_ratio (g : ℕ) (pos : 0 < g) :
    (∃ Q, successBound 32 Q (workCut g Q) 177 214 (replayFold Q (2^100)) (replayAkita Q (2^100))
      (2^100) < 1/2) ↔ 2649977380797 ≤ g :=
  BatchHistory.hundred_ratio g pos

end ProtogaLattice.Claims.CompressedHistory
