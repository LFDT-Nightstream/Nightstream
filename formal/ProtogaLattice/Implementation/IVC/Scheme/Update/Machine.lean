import ProtogaLattice.Proofs.IVC.Scheme.Update.Fold.Agreement
import ProtogaLattice.Implementation.IVC.Scheme.Update.Fold.Branches
import ProtogaLattice.Implementation.IVC.Scheme.Update.SnapshotMachine
import ProtogaLattice.Proofs.Cost.Update

/-!
# One affine-time machine for the complete accepted v1 update
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.UpdateMachine

open CompilerModel UpdateInput.Fresh

theorem output_eq (a b : UpdateCount.AcceptedUpdate) (same : UpdateCountSnapshot.bytes a = UpdateCountSnapshot.bytes b) :
    a.val.nextBytes = b.val.nextBytes := by
  have h := UpdateCountSnapshot.readback a b same
  apply UpdateFoldOutput.branches a b h
  · exact UpdateFoldAgreement.clear_eq a b _ _ h (base_state _ _ h.dynamic h.seed h.digest h.layout)
  · intro pa pb prior U
    exact UpdateFoldAgreement.clear_eq a b _ _ h (resume_state _ _ h.dynamic h.seed h.digest h.layout pa pb prior U)

theorem uniform : uniform_update_time := UpdateSnapshotMachine.uniform output_eq

end ProtogaLattice.Exec.IVC.LaneCost.UpdateMachine
