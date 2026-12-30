import Commitment

open TraceRefinement IoRows

namespace JointBridge

open private eventCompress from EventCompression
open private createStatement createRoots createDigest createOutput from Fixture
open private createCommitment from Commitment

private def changedDigest : Digest := Function.update createDigest 0 (createDigest 0 + 1)

private theorem changedCommitment :
    ioDigest (createOutput.set 1 (changedDigest 0)) = changedDigest ∧
    changedDigest ≠ transactionCommitment eventCompress createStatement createRoots := by
  constructor
  · funext i
    have words : ∀ j, ioDigest (createOutput.set 1 (changedDigest 0)) j = changedDigest j := by
      decide +kernel
    exact words i
  · rw [← createCommitment]
    have different : changedDigest 0 ≠ createDigest 0 := by decide +kernel
    exact fun eq => different (congrFun eq 0)

private def swappedRoots : VerifierRoots :=
  ⟨createRoots.coordinators, createRoots.tokens, createRoots.utxos⟩

set_option maxHeartbeats 20000000 in
set_option maxRecDepth 8192 in
private theorem swappedCommitment :
    createDigest ≠ transactionCommitment eventCompress createStatement swappedRoots := by
  have different : createDigest 0 ≠
      transactionCommitment eventCompress createStatement swappedRoots 0 := by decide +kernel
  exact fun eq => different (congrFun eq 0)

#print axioms changedCommitment
#print axioms swappedCommitment

end JointBridge
