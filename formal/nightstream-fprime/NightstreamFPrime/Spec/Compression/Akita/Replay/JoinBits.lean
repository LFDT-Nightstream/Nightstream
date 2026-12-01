import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinNote

/-! The work bits of the stages of a level of the Euclidean route in the model (Akita, ePrint
2026/1983, revision of 2026-11-23, (146); `Tier.bits`, `Tier.foldBits`, `Root.rootBits`,
`Terminal.foldBits`; the code: `jolt_transcript::grind_bits_for_loss`, `FoldChallengeWork`). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Terminal)

/-- The work bits of the checks of a level of the Euclidean route with the product stages of
arity 2 and 4 (the levels 4 and 5) and the tensor reduction of the next level. -/
def squaredBits (vars : ℕ) : List ℕ :=
  [7, 5, 3] ++ List.replicate vars 2 ++ [1] ++ List.replicate vars 3 ++ [3, 1] ++
    List.replicate vars 3 ++ [1, 1] ++ List.replicate vars 2 ++ 1 :: List.replicate (vars - 1) 2

end NightstreamFPrime.Spec.Compression.Akita.Replay
