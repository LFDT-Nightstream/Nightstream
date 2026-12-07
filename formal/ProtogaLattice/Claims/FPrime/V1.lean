import ProtogaLattice.Proofs.FPrime.V1

/-! # The augmented step at the v1 parameters -/

namespace ProtogaLattice.Claims.FPrime

open ProtogaLattice.Exec ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.IVC

attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1

variable {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz)

/-- At v1, the layout fit suffices for soundness for any key seed. -/
theorem v1_sound (seed : List UInt8) (B : Block Params.v1Modulus 4) (spans : List Span)
    (hB : V1LaneFits h8 B spans) :
    (laneFprimeIVC (v1LaneBase h8 seed B spans) h8 6 v1_hk).FPrimeSound
      (laneFprimeLayout (v1LaneBase h8 seed B spans) h8 6 v1_hk) :=
  laneFprime_v1_sound h8 seed B spans hB

/-- At v1, a block that fits the layout and its spans gives four public state columns and a sound
and complete encoding of its augmented step. -/
theorem v1_encodes (seed : List UInt8) (B : Block Params.v1Modulus 4) (spans : List Span)
    (hB : V1LaneFits h8 B spans) (hS : B.FitsSpans spans) :
    V1LaneFPrimeEncodes (laneFprimeIVC (v1LaneBase h8 seed B spans) h8 6 v1_hk)
      (laneFprimeLayout (v1LaneBase h8 seed B spans) h8 6 v1_hk) :=
  laneFprime_v1_encodes h8 seed B spans hB hS

end ProtogaLattice.Claims.FPrime
