import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Game

/-!
# Resource-bounded extraction for the original single-function public-coin fold
-/

namespace ProtogaLattice.Exec.IVC.InteractiveGame

open Protocols.IVC AdaptiveFoldGame

/-- The setup-dependent public-coin prover chooses the instances before the verifier samples
its field and ring challenges. A single extractor must recover openings or a Module-SIS break
from the prover tape and original path within its expected machine-time profile. -/
def interactive_fold (wire : Wire)
    (chooseCost playCost extractCost : MachineProfile) (ε : ℚ) : Prop :=
  ∀ (bits : ℕ → ℕ) (A : Prover bits),
    A.admitted wire chooseCost playCost →
    ∃ (eBits : ℕ → ℕ) (E : Run eBits), extractCost.Admits eBits E ∧
      advantage wire A E ≤ ε

end ProtogaLattice.Exec.IVC.InteractiveGame
