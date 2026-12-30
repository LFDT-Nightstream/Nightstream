import EventCompression
import Fixture

open TraceRefinement IoRows

namespace JointBridge

open private eventCompress from EventCompression
open private createStatement createRoots createDigest from Fixture

set_option maxHeartbeats 20000000 in
set_option maxRecDepth 8192 in
private theorem createCommitment :
    createDigest = transactionCommitment eventCompress createStatement createRoots := by
  funext i
  have words : ∀ j, createDigest j =
      transactionCommitment eventCompress createStatement createRoots j := by decide +kernel
  exact words i

#print axioms createCommitment

end JointBridge
