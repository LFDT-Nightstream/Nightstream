import K30FreshLocalCompleteness
import K30FreshNative

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

attribute [local instance] cubeOrder pointSpace
namespace Local

open Lane

open Profile

variable {Root Proof Link : Type} [Finite Root] [Finite Proof] [Finite Link]
    (params : Parameters Root Proof Link) (P : Pcs Root Proof Link) (id : Scope)
    (A : Key) (v : Unmix.Vector)

theorem honest_cost (prior : Curve.State E Bits) (M : Randomness E Bits)
    (short : (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1) :
    let D := params.setup
    let t := prove D P id A v prior
    t.Bounded 543162369 ∧
    (𝔼 h, ((packetLog D t h M).length : ℝ)) ≤ 23068673 ∧
    (𝔼 h, if Curve.accepts (D.oracle M h) prior ∧ ¬ succeeds D P id A v prior h M
      then (1 : ℝ) else 0) ≤ 1 / 2 ^ 28 ∧
    (∃ h, ∀ N, succeeds D P id A v none h N) := by
  refine ⟨bounded .., le_trans (expected params.setup P id A v prior M) ?_,
    success params.setup P id A v prior short M, nonempty params.setup P id A v short⟩
  norm_num [Bits]

end Local

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.honest_cost
