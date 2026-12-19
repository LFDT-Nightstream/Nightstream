import K30Application

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Bundle.Application

open Exec.IVC.Lane.RecursiveFold (Registration)
open scoped BigOperators

attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

variable {e k : ℕ} {r : Registration e k} {Wire Coord Slot : Type} {total b q bits : ℕ}
  [Finite Wire] [Fintype Coord] [DecidableEq Coord] [Fintype Slot] [Nonempty Slot]
  (a : Application r Wire Coord Slot total b) (p : Joint r.Index Wire Coord Slot total)

noncomputable def probability {T : Type} [Fintype T] (event : T → Prop) :=
  𝔼 t, if event t then (1 : ℝ) else 0

def Local (q : ℕ) : Prop :=
  ∀ i v, v.QueryBound q → probability (a.Miss i v) ≤ 1 / 2 ^ 20 + probability (a.msis i v)

noncomputable def msisCost :=
  𝔼 t : Sample r.Index Wire Coord Slot total b,
    ∑ i, if a.msis i (project p i t) (t i) then (1 : ℝ) else 0

noncomputable def primitiveCost (bits : ℕ) :=
  a.msisCost p + probability (a.Collision p) + probability (fun t => a.Round p t bits)

theorem failed_le (bounded : p.QueryBound q) (localBound : a.Local q) :
    probability (a.failed p) ≤ (Fintype.card r.Index : ℝ) / 2 ^ 20 + a.msisCost p := by
  have h := union_le_add p bounded a.Miss
    (fun i v coin => if a.msis i v coin then (1 : ℝ) else 0)
    (bound := fun _ => 1 / 2 ^ 20) localBound
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one_div] at h
  refine le_trans (le_of_eq ?_) h
  unfold probability
  refine Finset.expect_congr rfl fun t _ => ?_
  unfold failed
  split <;> rfl

private theorem cover {T : Type} [Fintype T] (event f g h : T → Prop)
    (split : ∀ t, event t → f t ∨ g t ∨ h t) :
    probability event ≤ probability f + probability g + probability h := by
  unfold probability
  rw [← Finset.expect_add_distrib, ← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun t _ => ?_
  have := split t
  split_ifs <;> norm_num
  tauto

theorem loss (bounded : p.QueryBound q) (localBound : a.Local q)
    (event : Sample r.Index Wire Coord Slot total b → Prop)
    (split : ∀ t, event t → a.failed p t ∨ a.Collision p t ∨ a.Round p t bits) :
    probability event ≤ (Fintype.card r.Index : ℝ) / 2 ^ 20 + a.primitiveCost p bits := by
  refine (cover event _ _ _ split).trans ?_
  rw [primitiveCost, ← add_assoc, ← add_assoc]
  exact add_le_add (add_le_add (a.failed_le p bounded localBound) le_rfl) le_rfl

omit [Nonempty Slot] in
theorem primitive_le (msis : a.msisCost p ≤ 1 / 2 ^ 12)
    (hash : probability (a.Collision p) ≤ 1 / 2 ^ 12)
    (round : probability (fun t => a.Round p t bits) ≤ 1 / 2 ^ 12) :
    a.primitiveCost p bits ≤ 3 / 2 ^ 12 :=
  (add_le_add (add_le_add msis hash) round).trans (by norm_num)

private theorem small (bounded : p.QueryBound q) (localBound : a.Local q)
    (hard : a.primitiveCost p bits ≤ 3 / 2 ^ 12)
    (event : Sample r.Index Wire Coord Slot total b → Prop)
    (split : ∀ t, event t → a.failed p t ∨ a.Collision p t ∨ a.Round p t bits)
    (cap : ∀ t, event t → Fintype.card r.Index ≤ 64) :
    probability event < 1 / 2 ^ 10 := by
  by_cases occurs : ∃ t, event t
  · obtain ⟨t, hit⟩ := occurs
    have limit : (Fintype.card r.Index : ℝ) ≤ 64 := by exact_mod_cast cap t hit
    refine (a.loss p bounded localBound event split).trans_lt ?_
    exact (add_le_add (div_le_div_of_nonneg_right limit (by positivity)) hard).trans_lt (by norm_num)
  · push Not at occurs
    simp [probability, occurs]

theorem execution_ten_bit (bounded : p.QueryBound q) (localBound : a.Local q)
    (limit : k ≤ 32) (gate : r.Gates bits) (hard : a.primitiveCost p bits ≤ 3 / 2 ^ 12) :
    probability (fun t => a.accepted p t ∧ ¬ r.Executed (a.recover p t)) < 1 / 2 ^ 10 :=
  a.small p bounded localBound hard _ (fun t h => (a.execution p t gate h.1).resolve_left h.2)
    (fun _ h => r.index_bound _ limit h.1.1)

section Create

variable {r : Registration e 3} (a : Application r Wire Coord Slot total b)
  (p : Joint r.Index Wire Coord Slot total)

theorem ten_bit (bounded : p.QueryBound q) (localBound : a.Local q)
    (gate : r.Gates bits) (hard : a.primitiveCost p bits ≤ 3 / 2 ^ 12) :
    probability (fun t => a.Accepted p t ∧ ¬ a.Recovered p t) < 1 / 2 ^ 10 :=
  a.small p bounded localBound hard _ (fun t h => (a.create p t gate h.1).resolve_left h.2)
    (fun _ h => (Registration.index_three _ h.1.1.1).trans (by decide))

end Create
end ProtogaLattice.Akita.K30.Bundle.Application

#audit_axioms ProtogaLattice.Akita.K30.Bundle.Application.failed_le
#audit_axioms ProtogaLattice.Akita.K30.Bundle.Application.loss
#audit_axioms ProtogaLattice.Akita.K30.Bundle.Application.primitive_le
#audit_axioms ProtogaLattice.Akita.K30.Bundle.Application.execution_ten_bit
#audit_axioms ProtogaLattice.Akita.K30.Bundle.Application.ten_bit
