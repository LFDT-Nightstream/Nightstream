import ProtogaLattice.Proofs.IVC.Verifier.Clear.VerifierDepth
import ProtogaLattice.Proofs.Folding.Lane.Extraction.FoldEvidence

/-!
# Adaptive evidence and history bounds for every declared depth

The v1 clear verifier accepts at most 64 steps (`ClearVerifierDepth.accepted_steps`).
The extractor and evidence reporters can therefore use the profiles for the capped depth.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.CappedEvidence

open Protocols.IVC

theorem zero_iff (d : ℕ) (wire : Wire) (attack extract collide solve : MachineProfile) :
    FoldEvidence.adaptive_evidence_reduction d wire attack extract collide solve 0 ↔
      FoldEvidence.adaptive_evidence_reduction (min d 64) wire attack extract collide solve 0 := by
  unfold FoldEvidence.adaptive_evidence_reduction EvidenceReduction
  simp only [ClearVerifierDepth.missing_eq wire d, mul_zero]

theorem evidence (d : ℕ) (wire : Wire) (attack : MachineProfile) :
    FoldEvidence.adaptive_evidence_reduction d wire attack (TerminalReduction.extractProfile (min d 64) wire attack)
      (TerminalReduction.jointProfile (min d 64) wire attack) (TerminalReduction.jointProfile (min d 64) wire attack) 0 :=
  (zero_iff d wire attack _ _ _).mpr (FoldEvidence.evidence _ wire attack (Nat.min_le_right ..))

theorem history (d : ℕ) (wire : Wire) (attack : MachineProfile) (δhash δmsis : ℚ)
    (hash : BoundedSuccess (collisionWins wire) (TerminalReduction.jointProfile (min d 64) wire attack) δhash)
    (msis : BoundedSuccess (solutionWins wire) (TerminalReduction.jointProfile (min d 64) wire attack) δmsis) :
    ∀ (b : ℕ → ℕ) (A : Run b), attack.Admits b A → ∃ (eb : ℕ → ℕ) (E : Run eb),
      (TerminalReduction.extractProfile (min d 64) wire attack).Admits eb E ∧
        advantage 32 (missingHistory wire d) A E ≤ δhash + δmsis := by
  rw [ClearVerifierDepth.missing_eq wire d]
  exact FoldEvidence.history _ wire attack δhash δmsis (Nat.min_le_right ..) hash msis

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.CappedEvidence
