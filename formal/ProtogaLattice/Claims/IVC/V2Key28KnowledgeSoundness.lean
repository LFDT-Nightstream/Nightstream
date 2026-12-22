import ProtogaLattice.Proofs.IVC.Scheme.V2Key28

/-! # Public rank-16 lane completeness and reverse extraction claims

`v2Key28Lane_complete` constructs step proofs for valid application runs when nonce search succeeds for the base and each fold of that run.
`v2Key28Lane_knowledgeSound` assumes fold knowledge and closure for reverse extraction.
`v2Key28Lane_knowledgeSound_compressed` uses opening knowledge for false histories and the rank-16 verifier’s layout conditions.
-/

namespace ProtogaLattice.Claims.IVC

export Exec.IVC (v2Key28Lane_complete v2Key28Lane_knowledgeSound
  v2Key28Lane_knowledgeSound_compressed)

end ProtogaLattice.Claims.IVC
