import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinShape

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita

section Indices

/-- The operation is a work. -/
def isWork : Op → Bool
  | .work .. => true
  | _ => false

/-- The operation is a response nonce. -/
def isFoldNonce : Op → Bool
  | .foldNonce .. => true
  | _ => false

/-- The indices of the works of the skeleton of `layout20`: one for each stage of the model. -/
def workIndices20 : List ℕ := (sk20.filter fun x => isWork x.1).map (·.2)

/-- The indices of the response nonces of the skeleton of `layout20`: one for each fold. -/
def nonceIndices20 : List ℕ := (sk20.filter fun x => isFoldNonce x.1).map (·.2)

/-- The fold stages of the model: the levels 0 to 5 and the terminal. -/
def starts20 : List ℕ := [1, 51, 120, 203, 284, 378, 472]

theorem workIndices20_length : workIndices20.length = 473 := by decide +kernel

theorem nonceIndices20_length : nonceIndices20.length = 7 := by decide +kernel

end Indices

end NightstreamFPrime.Spec.Compression.Akita.Replay
