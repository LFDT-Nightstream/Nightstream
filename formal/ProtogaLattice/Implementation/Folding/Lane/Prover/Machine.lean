import ProtogaLattice.Proofs.Folding.Lane.Prover.Cost
import ProtogaLattice.Implementation.Folding.Lane.Prover.BodyTable
import ProtogaLattice.Implementation.Folding.Lane.Prover.Setup.ClaimsBody

/-!
# Polynomial-time existence of an honest fold prover on the original compact request
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.FoldProverMachine

theorem polynomial : ∃ (control : ℕ) (time : Polynomial ℕ), fold_prover control time :=
  (FoldProverBodyTable.full FoldProverSnapshot.body_congr).realizes

theorem table_size : 256^878201930055182790 ≤
    Protocols.IVC.controlSize (VerifierPrefixTable.program FoldProverBodyTable.table).tm := by
  have length : FoldProverSnapshot.bound = 878201930055182790 := by decide
  rw [← length]
  exact FoldProverBodyTable.labels

end ProtogaLattice.Exec.IVC.LaneCost.FoldProverMachine
