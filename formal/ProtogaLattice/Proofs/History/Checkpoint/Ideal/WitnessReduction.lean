import ProtogaLattice.Proofs.History.Checkpoint.Ideal.WitnessExample
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.TrialLog

/-! # Witness recovery under two output bounds at the derived reader profiles -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open PhysicalBitProgram PhysicalRecursiveStage AdaptiveChildStage

variable {b : ℕ} (F : Family b) (slack m n N k cap : ℕ)

def ReporterBound {J : ℕ} (obs : Observer b cap J) (p : Charge)
    (win : ∀ {a seed}, Option (Submission a seed) → List Bool → Prop) (loss : ℝ) : Prop :=
  ∀ out, Nonempty (ObservedMachine p (observed obs) out) → scoreBits F cap out win ≤ loss

attribute [local irreducible] scoreBits record seedWitness seedKernel seedDigest seedMiss average readerProfile
variable {J : ℕ} {obs : Observer b cap J} {p : Charge} {ε δ : ℝ}

theorem report_bounds
    (run : ObservedMachine p (observed obs) (packed ∘ record F slack m n N k cap))
    (sis : ReporterBound F cap obs (readerProfile p kernelReader) VectorWin ε)
    (hash : ReporterBound F cap obs (readerProfile p digestReader) DigestWin δ) :
    seedKernel F slack m n N k cap ≤ ε ∧ seedDigest F slack m n N k cap ≤ δ := by
  rw [kernel_score,digest_score]
  exact ⟨sis _ (kernel_machine run),hash _ (digest_machine run)⟩

set_option maxRecDepth 4096

theorem fixed_success {J : ℕ} {obs : Observer b (2^83) J}
    (budget : Guarded F (2^20)) (accept : 1/2 ≤ average F acceptedMass)
    (run : ObservedMachine p (observed obs) (packed ∘ record F 16 (2^32) (2^32) (2^20) 4 (2^83)))
    (sis : ReporterBound F (2^83) obs (readerProfile p kernelReader) VectorWin ε)
    (hash : ReporterBound F (2^83) obs (readerProfile p digestReader) DigestWin δ) :
    997/2000 - ε - δ ≤ seedWitness F 16 (2^32) (2^32) (2^20) 4 (2^83) := by
  obtain ⟨kernel,digest⟩ := report_bounds F 16 (2^32) (2^32) (2^20) 4 (2^83) run sis hash
  exact short_witness F budget accept kernel digest

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
