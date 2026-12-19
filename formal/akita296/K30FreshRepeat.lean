import K30FreshLocalProfile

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

variable (P : Pcs Root Proof Link) (id : Scope) (A : Key) (v w : Unmix.Vector)
    (h : H Root Proof Link) (M : Randomness K m)

def twice : Prop :=
  ∃ a b, output D (prove D P id A v none) h M = some a ∧
    output D (prove D P id A w a.next) h M = some b ∧
    a.image = A *ᵥ v ∧ b.image = A *ᵥ w ∧ a.prior = none ∧
    b.prior = a.next ∧ a.next ≠ none ∧ b.next ≠ none ∧
    accepts D P id A a (D.oracle M h) ∧ accepts D P id A b (D.oracle M h)

theorem repeated (sv : (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1)
    (sw : (negaNorm Params.v1Modulus 64).vecNorm w ≤ 1)
    (hv : ¬ Search.Failure (Fresh.trial (scopedTest (PCS.test P) id) A v) h)
    (hw : ¬ Search.Failure (Fresh.trial (scopedTest (PCS.test P) id) A w) h) :
    twice D P id A v w h M := by
  let p := proof D P id A v none h M
  let q := proof D P id A w p.next h M
  have a := accepts_proof D P id A v none h M sv trivial hv
  have b := accepts_proof D P id A w p.next h M sw a.2 hw
  refine ⟨p, q, run .., run .., ?_, ?_, ?_, ?_, ?_, ?_, a, b⟩ <;>
    simp only [p, q, proof, assemble, Compact.output, ne_eq, reduceCtorEq, not_false_eq_true]

variable [Finite Root] [Finite Proof] [Finite Link]

theorem two_steps (sv : (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1)
    (sw : (negaNorm Params.v1Modulus 64).vecNorm w ≤ 1) :
    chance (fun a => ¬ ∀ N, twice D P id A v w a N) ≤ 1 / 2 ^ 27 := by
  let C := scopedTest (PCS.test P) id
  let missV := Search.Failure (Fresh.trial C A v)
  let missW := Search.Failure (Fresh.trial C A w)
  have sub : ∀ a, (¬ ∀ N, twice D P id A v w a N) → missV a ∨ missW a := by
    intro a fail
    by_contra! avoid
    exact fail fun N => repeated D P id A v w a N sv sw avoid.1 avoid.2
  refine (chance_mono sub).trans ((chance_union missV missW).trans ?_)
  have one (x : Unmix.Vector) :
      chance (Search.Failure (Fresh.trial C A x)) ≤ 1 / 2 ^ 28 := by
    have bound := Search.failure_le _ (trial_injective C A x)
    refine le_trans (le_of_eq ?_) bound
    exact Finset.expect_congr (congrArg (@Finset.univ _) (Subsingleton.elim _ _)) fun _ _ => rfl
  exact (add_le_add (one v) (one w)).trans (by norm_num)

end Local

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.twice
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.repeated
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.two_steps
