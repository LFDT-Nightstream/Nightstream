import ProtogaLattice.Proofs.Compression.Argument.LaneReuse
import ProtogaLattice.Proofs.Folding.Lane.FourPoint

/-! # Reuse the four-point lane prover for kind-15 compression -/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedArgument.LaneReuse

open Circuit
attribute [local instance] fact_nonSquare_v1
local notation "q" => Params.v1Modulus

variable {e k : ℕ} (h8 : 4+4 < 2^e) (seed : List UInt8) (B : Fin k → Block q 4)
  (spans : Fin k → List Span)

/-- The four-point lane specialization supplies an online fresh sender for every v1 run. -/
def fourPoint : Strategies h8 seed B spans := fun c =>
  let x := v1LaneIVC h8 seed (B c) (spans c)
  LaneRounds.ofLine x.dk.cs x.b x.lay x.idx x.bits
    (LaneRounds.fourPoint (by decide) x.b x.dk.cs rfl)

end ProtogaLattice.Exec.IVC.Lane.CompressedArgument.LaneReuse
