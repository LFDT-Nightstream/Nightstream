import K30JointSchedule

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000

namespace ProtogaLattice.Akita.K30

open NightstreamFPrime.Spec.Compression.Akita
open Fresh24.W24.Opening (runs_le)
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

variable {E Wire Mid : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  [Finite Wire] {total q : ℕ}

theorem Packet.expected_row {r : K30Schedule.Registered} (x : Packet r E Wire Mid total)
    (s : Supply) (p : Packet.Prover Wire E total) (bounded : p.QueryBound q) (b : ℕ) :
    (𝔼 coins : Packet.Coins Wire E total b, (x.runs s p coins : ℝ)) ≤
      ((4 * r.tree + (q + 1) * (4 * r.tree - 1) : ℕ) : ℝ) := by
  rw [← Finset.univ_product_univ, Finset.expect_product]
  refine le_of_eq_of_le ?_ ((runs_le (x.suffix s) p bounded b).trans ?_)
  · exact Finset.expect_congr rfl fun _ _ =>
      Fintype.expect_equiv (x.tape s b) _ _ fun _ => rfl
  · have pos : 1 ≤ 4 * r.tree := by cases r <;> decide
    rw [Nat.cast_add, Nat.cast_mul (q + 1), Nat.cast_add, Nat.cast_one, Nat.cast_sub pos,
      Nat.cast_one]

theorem Joint.Deployment.folded_expected (d : Joint.Deployment) (folded : ∃ c, 0 < d.prior c)
    (x : Packet d.row E Wire Mid total) (s : Supply) (p : Packet.Prover Wire E total)
    (bounded : p.QueryBound queries) (b : ℕ) :
    (𝔼 coins : Packet.Coins Wire E total b, (x.runs s p coins : ℝ)) ≤
      8884488898403497934847 := by
  have bound := x.expected_row s p bounded b
  rw [(d.folded_cost folded).2.2.1] at bound
  exact_mod_cast bound

end ProtogaLattice.Akita.K30

#audit_axioms ProtogaLattice.Akita.K30.Packet.expected_row
#audit_axioms ProtogaLattice.Akita.K30.Joint.Deployment.folded_expected
