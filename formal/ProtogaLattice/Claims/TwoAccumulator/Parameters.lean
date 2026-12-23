import ProtogaLattice.Spec.Parameters.TwoSlot

/-! # Norm bounds of the two-slot schedule at `T = 128` and cap `64` -/

namespace ProtogaLattice.Claims.TwoAccumulator

open ProtogaLattice.Params.TwoSlot

/-- When the honest bound at the cap fits `K` balanced ternary digits, the honest bound `limit K d`
of every depth up to the cap is inside the extraction bound `gamma K d`. -/
theorem honest_within_extraction {K : ℕ}
    (fits : limit K cap ≤ digitRange K) {d : ℕ}
    (within : d ≤ cap) : limit K d ≤ gamma K d :=
  Params.TwoSlot.limit_le_gamma fits within

/-- A light fold extracted backwards loosens the extraction bound by one expansion `T (b − 1) =
128`. -/
theorem light_loosens_by_expansion (K : ℕ) {d : ℕ} (below : d < cap) :
    gamma K d = gamma K (d + 1) + expansion :=
  Params.TwoSlot.gamma_light K below

/-- The Module-SIS norm of a light node, at any depth, is at most the refresh node's `8 · 128 ·
gamma K 0`, the largest norm of a run. -/
theorem light_node_le_refresh_node (K d : ℕ) :
    lightNode K d ≤ refreshNode K :=
  Params.TwoSlot.lightNode_le_refreshNode K d

/-- At `K = 9`: the digit range is 9,841, the honest bound at the cap is 9,472 and the loosest
extraction bound is 18,033. -/
theorem bounds_nine :
    digitRange 9 = 9841 ∧
      limit 9 cap = 9472 ∧ gamma 9 0 = 18033 :=
  Params.TwoSlot.table_nine

/-- At `K = 10`: the digit range is 29,524, the honest bound at the cap is 9,600 and the loosest
extraction bound is 37,716. -/
theorem bounds_ten :
    digitRange 10 = 29524 ∧
      limit 10 cap = 9600 ∧ gamma 10 0 = 37716 :=
  Params.TwoSlot.table_ten

/-- At `K = 9`: a refresh node's Module-SIS norm is 18,465,792 and the largest light node's is
13,751,040. -/
theorem node_norms_nine :
    refreshNode 9 = 18465792 ∧ lightNode 9 0 = 13751040 :=
  Params.TwoSlot.nodes_nine

/-- At `K = 10`: a refresh node's Module-SIS norm is 38,621,184 and the largest light node's is
28,867,584. -/
theorem node_norms_ten :
    refreshNode 10 = 38621184 ∧ lightNode 10 0 = 28867584 :=
  Params.TwoSlot.nodes_ten

end ProtogaLattice.Claims.TwoAccumulator
