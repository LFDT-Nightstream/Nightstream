import K30FreshLocalHonest
import K30FreshProfile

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

variable {Root Proof Link K : Type} {m : ℕ} [Field K] (D : Setup Root Proof Link K m)

variable (P : Pcs Root Proof Link) (id : Scope) (A : Key) (v : Unmix.Vector)
    (prior : Curve.State K m)

def succeeds (h : H Root Proof Link) (M : Randomness K m) : Prop :=
  ∃ p, output D (prove D P id A v prior) h M = some p ∧ p.image = A *ᵥ v ∧ p.prior = prior ∧
    accepts D P id A p (D.oracle M h)

theorem ready (short : (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1)
    (h : H Root Proof Link) (M : Randomness K m)
    (valid : Curve.accepts (D.oracle M h) prior)
    (ok : ¬ Search.Failure (Fresh.trial (scopedTest (PCS.test P) id) A v) h) :
    succeeds D P id A v prior h M := by
  refine ⟨proof D P id A v prior h M, run D P id A v prior h M, ?_, ?_,
    accepts_proof D P id A v prior h M short valid ok⟩ <;> simp only [proof, assemble]

variable [Finite Root] [Finite Proof] [Finite Link]

theorem success (short : (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1) (M : Randomness K m) :
    (𝔼 h, if Curve.accepts (D.oracle M h) prior ∧ ¬ succeeds D P id A v prior h M
      then (1 : ℝ) else 0) ≤ 1 / 2 ^ 28 := by
  let C := scopedTest (PCS.test P) id
  refine le_trans (Finset.expect_le_expect ?_)
    (Search.failure_le _ (trial_injective C A v))
  intro h _
  by_cases bad : Search.Failure (Fresh.trial C A v) h
  · rw [ite_eq_left bad]
    split <;> norm_num
  · rw [ite_eq_right bad]
    exact le_of_eq (ite_eq_right fun err => err.2 (ready D P id A v prior short h M err.1 bad))

theorem nonempty (short : (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1) :
    ∃ h, ∀ M, succeeds D P id A v none h M := by
  let C := scopedTest (PCS.test P) id
  have someHit : ∃ h, ¬ Search.Failure (Fresh.trial C A v) h := by
    by_contra! every
    have bound := Search.failure_le _ (trial_injective C A v)
    simp only [every, ite_true, Fintype.expect_const] at bound
    norm_num at bound
  obtain ⟨h, ok⟩ := someHit
  exact ⟨h, fun M => ready D P id A v none short h M trivial ok⟩

theorem expected (M : Randomness K m) :
    (𝔼 h, ((packetLog D (prove D P id A v prior) h M).length : ℝ)) ≤
      2 ^ 24 + (32 * m + 1 : ℕ) := by
  simp only [used, Nat.cast_add, Finset.expect_add_distrib, Fintype.expect_const]
  have h := (honest_cost (scopedTest (PCS.test P) id) A v).1
  refine add_le_add (le_trans (le_of_eq ?_) h) le_rfl
  exact Finset.expect_congr (congrArg (@Finset.univ _) (Subsingleton.elim _ _)) fun _ _ => rfl

end Local

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.succeeds
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.ready
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.success
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.nonempty
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.expected
