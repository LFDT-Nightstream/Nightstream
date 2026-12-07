import ProtogaLattice.Proofs.History.Recovery.Reporter.Reduction
import ProtogaLattice.Proofs.Security.StateHash.Profile

/-!
# Necessary control budget for framed A2 after repacking the two private tapes
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.CompactReporter.Repack

open Protocols.IVC

theorem hash_limit (base : Wire) (header : Encoding FramedStateHash.Header) (a : Application)
    (ext : MachineProfile) (k : ℕ) (δ : ℚ) (small : δ<1)
    (hard : BoundedSuccess (collisionWins (FramedStateHash.wire base header)) (profile ext 257 k) δ) :
    ext.control + 2*k + 274 < FramedStateHash.evidenceWidth header a + 14 := by
  by_contra! fits
  apply (not_le_of_gt small)
  apply FramedStateHash.full_advantage base header a _ _ _ _ hard
  · simpa only [profile,Nat.add_assoc] using fits
  · intro n
    simp only [profile,Polynomial.eval_add,Polynomial.eval_X,Polynomial.eval_C]
    omega

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.CompactReporter.Repack
