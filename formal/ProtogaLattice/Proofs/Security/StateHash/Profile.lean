import ProtogaLattice.Implementation.Machines.Tapes.ConstantOutput
import ProtogaLattice.Proofs.Security.StateHash.Cardinality

/-!
# An explicit profile admitting all constant A2 evidence strings of the required length
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FramedStateHash

open Protocols.IVC

theorem full_advantage (base : Wire) (header : Encoding Header) (a : Application) (p : MachineProfile) (δ : ℚ)
    (space : evidenceWidth header a + 14 ≤ p.control) (time : ∀ n, n+2 ≤ p.time.eval n)
    (bound : BoundedSuccess (collisionWins (wire base header)) p δ) :
    1 ≤ δ := by
  apply necessary_budget base header a _ δ _ bound
  intro bs h
  exact ConstantOutput.admitted_within bs p (h ▸ space) time

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FramedStateHash
