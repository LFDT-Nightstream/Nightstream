import K30Joint

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Route

open Exec Exec.IVC.Lane Exec.IVC.Lane.RecursiveFold
open Bundle.Application (probability)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {e k : ℕ} {r : Registration e k} {h : Admitted r}
  {Wire : Type} (f : Route h Wire) (s : Supply) (p : Prover r Wire) (t : Coins r Wire)

def Recovered : Prop :=
  let a := f.app s
  let submitted := a.submission (Bundle.Application.output p t)
  let w := a.recover p t
  r.Public submitted ∧ r.Fresh submitted w ∧ r.Executed w

def Missed : Prop := f.Verify s p t ∧ ¬ f.Recovered s p t

def FalseClaim : Prop := f.Verify s p t ∧ ¬ ∃ w, r.Executed w

variable [Finite Wire] {q bits : ℕ}

theorem history_loss (bounded : p.QueryBound q) (limit : q ≤ queries) (gate : r.Gates bits) :
    probability (f.Missed s p) ≤ (Fintype.card r.Index : ℝ) / 2^20 + f.primitive s p bits := by
  apply f.loss s p bounded limit
  rintro t ⟨accepted, no⟩
  have original := (f.accepted_iff s p t).mpr accepted
  by_cases bad : (f.app s).failed p t
  · exact .inl bad
  rcases (f.app s).execution p t gate original with executed | hit
  · exact (no ⟨original.1, (f.app s).opened p t original bad, executed⟩).elim
  · exact hit

theorem false_le : probability (f.FalseClaim s p) ≤ probability (f.Missed s p) := by
  refine Finset.expect_le_expect fun t _ => ?_
  split
  · rename_i bad
    have failed : f.Missed s p t :=
      ⟨bad.1, fun recov => bad.2 ⟨_, recov.2.2⟩⟩
    rw [ite_eq_left failed]
  · split <;> norm_num

theorem history (bounded : p.QueryBound q) (limit : q ≤ queries) (gate : r.Gates bits)
    (hard : f.primitive s p bits ≤ 3 / 2^12) :
    probability (f.FalseClaim s p) ≤ probability (f.Missed s p) ∧
      probability (f.Missed s p) ≤ 785 / 2^20 ∧ (785 : ℝ) / 2^20 < 1 / 2^10 := by
  have count : (Fintype.card r.Index : ℝ) ≤ 17 := by exact_mod_cast h.packet_limit
  exact ⟨f.false_le s p, (f.history_loss s p bounded limit gate).trans
    ((add_le_add (div_le_div_of_nonneg_right count (by positivity)) hard).trans (by norm_num)),
    by norm_num⟩

end
end ProtogaLattice.Akita.K30.Route

#audit_axioms ProtogaLattice.Akita.K30.Route.history_loss
#audit_axioms ProtogaLattice.Akita.K30.Route.false_le
#audit_axioms ProtogaLattice.Akita.K30.Route.history
