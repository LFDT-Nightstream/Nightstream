import ProtogaLattice.Proofs.IVC.Scheme.V2Key28

/-! # Public rank-16 lane completeness and reverse extraction claims

`v2Key28Lane_complete` uses honest per-request advice and valid fresh inputs.
`v2Key28Lane_knowledgeSound` assumes fold knowledge and closure for reverse extraction.
`v2Key28Lane_knowledgeSound_compressed` additionally uses opening knowledge for the invalid
split-decider event and the verifier's matrix, shape and count conditions.
-/

namespace ProtogaLattice.Claims.IVC

export Exec.IVC (v2Key28Lane_complete v2Key28Lane_knowledgeSound
  v2Key28Lane_knowledgeSound_compressed)

end ProtogaLattice.Claims.IVC
