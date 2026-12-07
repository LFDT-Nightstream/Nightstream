import ProtogaLattice.Proofs.Cost.Update.Snapshot
import ProtogaLattice.Implementation.IVC.Scheme.Update.Input.Fresh.Prior

/-!
# Replay of the prior clear fold at the original update configuration
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.UpdateInput.Fresh

open Circuit CompilerModel Protocols.IVC

attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] laneFsVerify encodeStackProof

def statement (pp : List UInt8) (i : ℕ) (d : ProofData) : LaneStatement Params.v1Modulus 2 64 17 6 19 4 3 1 4 :=
  ⟨pp,i-1,d.acc,d.fresh.1,d.fresh.2⟩

def verifyPrior (c : Configuration) (i : ℕ) (d : ProofData) : Option (VerifierCompact.Acc × ℕ) :=
  let X := c.lane
  laneFsVerify X.xof X.dk.cs X.b X.L X.idx X.bits (statement X.pp i d) (encodeStackProof d.msg)

theorem verifyPrior_fixed (a : UpdateCount.AcceptedUpdate) (d : ProofData) :
    verifyPrior a.val.1 a.val.2.i d =
      laneFsVerify VerifierCompact.hash VerifierCompact.cs 2 64 VerifierCompact.idx VerifierCompact.selectors
        (statement a.val.1.lane.pp a.val.2.i d) (encodeStackProof d.msg) := by
  have typed := VerifierCompact.check_fold (key a) (statement a.val.1.lane.pp a.val.2.i d) (encodeStackProof d.msg)
  unfold KeyInput.lane AdaptiveFoldGame.Application.lane at typed
  rw [key_seed a] at typed
  exact typed

theorem verifyPrior_agrees (a b : UpdateCount.AcceptedUpdate) (h : UpdateCountSnapshot.Agrees a b) (d : ProofData) :
    verifyPrior a.val.1 a.val.2.i d = verifyPrior b.val.1 b.val.2.i d := by
  rw [verifyPrior_fixed a,verifyPrior_fixed b,h.digest,h.dynamic.index]

end ProtogaLattice.Exec.IVC.LaneCost.UpdateInput.Fresh
