import ProtogaLattice.Implementation.Folding.Merged.Computation.Verifier
import ProtogaLattice.Implementation.Folding.Stack.Computation.Reads
import ProtogaLattice.Spec.Folding.Stack.Acc

/-!
# The coefficients of a twisted product

Decision record: `paper/decisions/DR-027-stacked-claims.md`, section 5. The spec is
`Spec.Folding.Stack.Acc`'s `mulCoordCoeff`, at the instance of `Implementation.Folding.Stack.Computation.Reads`.

* `mulCoordCoeffC C b a` is the coefficient of `y_b` in coordinate `a` of `G_C · y`
  (`mulCoordCoeffC_eq`), which the accumulator's linear equation on the lane cube reads.
-/

namespace ProtogaLattice.Exec

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols

variable {q r N M : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] {κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ}

/-- DR-003's basis `bE` of `E = F_q[u]/(u^2 − r)`: `1, u`. -/
local notation "bF" => (Fq2.basis : Module.Basis (Fin 2) (ZMod q) (Fq2 q r))

/-- The ring twist of `X^N + 1` (`Protocols.negaRingTwist`). -/
local notation "rtT" => negaRingTwist q N

/-- The coefficient of `y_b` in coordinate `a` of `G_C · y`, by `u^2 = r`: `G_0` for `a = b`,
`r G_1` for `(b, a) = (1, 0)` and `G_1` for `(b, a) = (0, 1)`. -/
def mulCoordCoeffC (C : Fin N → Fq2 q r) (b a : Fin 2) : RqC q N :=
  if a = b then twRC C 0 else if a.val = 0 then RqC.scale (Fin.ofNat q r) (twRC C 1) else twRC C 1

theorem mulCoordCoeffC_eq (C : Fin N → Fq2 q r) (b a : Fin 2) :
    RqC.toRq (mulCoordCoeffC C b a) = mulCoordCoeff bF rtT C b a := by
  have h := congrFun (mulCoordC_eq C fun c => if c = b then 1 else 0) a
  simp only [mulCoord_eq_sum, apply_ite RqC.toRq, RqC.toRq_one, RqC.toRq_zero, mul_ite, mul_one,
    mul_zero, sum_ite_eq', mem_univ, ite_true] at h
  rw [← h]
  fin_cases a <;> fin_cases b <;>
    simp [mulCoordCoeffC, mulCoordC, RqC.toRq_add, RqC.toRq_scale, RqC.toRq_zero]

end ProtogaLattice.Exec
