import ProtogaLattice.Proofs.IVC.Scheme.Complete

/-! # Completeness and nonvacuity at v1 -/

namespace ProtogaLattice.Claims.IVC

open ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.IVC ProtogaLattice.Exec.Circuit

attribute [local instance] fact_nonSquare_v1

variable {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz)

/-- DR-030. A block that fits the layout and its spans admits an honest accepted proof for each
valid run of at most 64 steps. Each valid first-step witness gives an accepted proof that starts
reverse extraction. The final check implies the running relation at v1LaneGamma. -/
theorem v1_lane_complete (seed : List UInt8) (B : Block Params.v1Modulus 4) (spans : List Exec.Span)
    (hB : V1LaneFits h8 B spans) (hS : B.FitsSpans spans) :
    (v1LaneIVC h8 seed B spans).Complete (v1LaneLayout h8 seed B spans) ∧
      (v1LaneIVC h8 seed B spans).NonVacuous (v1LaneLayout h8 seed B spans) v1LaneGamma :=
  v1Lane_complete h8 seed B spans hB hS

end ProtogaLattice.Claims.IVC
