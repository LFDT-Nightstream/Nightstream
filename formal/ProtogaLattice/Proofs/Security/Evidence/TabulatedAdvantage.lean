import ProtogaLattice.Proofs.Security.Evidence.Lane
import ProtogaLattice.Implementation.Machines.Bytecode.TabulatedControl

/-! # Primitive and extractor budgets with explicit instruction tables -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.TabulatedAdvantage

open Protocols.IVC

def BoundedEvidence (event : List UInt8 → List Bool → Prop) (p : MachineProfile) (δ : ℚ) : Prop :=
  ∀ (bits : ℕ → ℕ) (A : Run bits), TabulatedControl.Admits p bits A → evidenceChance 32 A event ≤ δ

theorem evidence_of_structural {event p δ} (bound : BoundedSuccess event p δ) :
    BoundedEvidence event p δ :=
  fun bits A admitted => bound bits A (TabulatedControl.structural_of_admits admitted)

theorem structural_of_translated_evidence {event p δ}
    (bound : BoundedEvidence event (TabulatedControl.translated p) δ) : BoundedSuccess event p δ :=
  fun bits A admitted => bound bits A (TabulatedControl.admits_translated admitted)

def ExtractionBound (event : List UInt8 → List Bool → List Bool → Prop) (seedBytes : ℕ)
    (attack extract : MachineProfile) (δ : ℚ) : Prop :=
  ∀ (a : ℕ → ℕ) (A : Run a), TabulatedControl.Admits attack a A →
    ∃ (e : ℕ → ℕ) (E : Run e), TabulatedControl.Admits extract e E ∧ advantage seedBytes event A E ≤ δ

theorem extraction_of_structural {event seedBytes attack extract δ}
    (bound : ∀ (a : ℕ → ℕ) (A : Run a), MachineProfile.Admits attack a A →
      ∃ (e : ℕ → ℕ) (E : Run e), MachineProfile.Admits extract e E ∧ advantage seedBytes event A E ≤ δ) :
    ExtractionBound event seedBytes attack (TabulatedControl.translated extract) δ := by
  intro a A admitted
  obtain ⟨e, E, legacy, wins⟩ := bound a A (TabulatedControl.structural_of_admits admitted)
  exact ⟨e, E, TabulatedControl.admits_translated legacy, wins⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.TabulatedAdvantage
