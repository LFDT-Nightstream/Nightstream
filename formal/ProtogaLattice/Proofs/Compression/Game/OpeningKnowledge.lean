import ProtogaLattice.Spec.Compression.Game.Restoration

/-!
# Transfer of event probabilities under opening knowledge
-/


namespace ProtogaLattice.Compression.Game

/-- DR-028, section 7. For a real win event, ideal openings preserve its probability up to the
opening knowledge error. The ideal strategy has the same public-coin query budget. -/
def OpeningKnowledge {α : Type} {Real : Type*} (ideal : Game α) (winsOf : Real → ℝ)
    (event : Option α → Prop) (queries : ℕ) (ε : ℝ) : Prop :=
  ∀ real, ∃ st : Strategy (Option α),
    winsOf real ≤ prob st (restore ideal queries []) event + ε

theorem OpeningKnowledge.transfer {α : Type} {Real : Type*} {ideal : Game α} {winsOf : Real → ℝ}
    {event : Option α → Prop} {queries : ℕ} {ε δ : ℝ}
    (knowledge : OpeningKnowledge ideal winsOf event queries ε)
    (bound : ∀ st, prob st (restore ideal queries []) event ≤ δ) (real : Real) :
    winsOf real ≤ δ + ε := by
  obtain ⟨st, simulated⟩ := knowledge real
  exact simulated.trans (add_le_add_left (bound st) ε)

end ProtogaLattice.Compression.Game
