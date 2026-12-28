import tests.Whiteout.Unbatch

/-! # Integer interpretation of the opened squared response length -/

namespace Whiteout.Completion
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument ProtogaLattice.Exec.Circuit
open ProtogaLattice.Compression.Lib
attribute [local instance] fact_nonSquare_v1
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

def squaredLength (t : ℕ → ℤ) : ℕ :=
  ∑ i ∈ Finset.range (2^21), (t i).natAbs ^ 2

structure Integral (w : Columns) (t : ℕ → ℤ) : Prop where
  represents : ∀ i, i < 2^21 → w.z i = (t i : E)
  noWrap : squaredLength t < Q

variable {t : ℕ → ℤ} {w : Columns} {p : Opening.Payload}

theorem Integral.cast (h : Integral w t) : (squaredLength t : E) = dot w.z w.z := by
  rw [squaredLength,Nat.cast_sum,dot,cubeSum_eq_sum_range]
  refine Finset.sum_congr rfl fun i hi => ?_
  rw [h.represents i (Finset.mem_range.mp hi),← sq]
  have eq := congrArg (fun z : ℤ => (z : E)) (Int.natAbs_sq (t i))
  simpa only [Int.cast_pow,Int.cast_natCast,Nat.cast_pow] using eq

theorem exact_norm (valid : Opening.Valid p) (lift : Integral w t)
    (eq : dot w.z w.z = reportedNorm p) :
    squaredLength t = wordValue p.completion.projection.val >>> 5600 ∧
      squaredLength t ≤ 913991147879040 := by
  let n := wordValue p.completion.projection.val >>> 5600
  have parsed : n ≤ 913991147879040 := valid.2.2.1
  have congruence : squaredLength t ≡ n [MOD Q] := by
    apply (ZMod.natCast_eq_natCast_iff ..).mp
    apply (algebraMap (ZMod Q) E).injective
    rw [map_natCast,map_natCast,lift.cast,eq]
    rfl
  have value := congruence.eq_of_lt_of_lt lift.noWrap (parsed.trans_lt (by decide))
  exact ⟨value,value.le.trans parsed⟩

end
end Whiteout.Completion
