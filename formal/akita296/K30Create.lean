import K30History

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Route

open Exec Exec.IVC.Lane.RecursiveFold
open Bundle.Application (probability)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {e : ℕ} {r : Registration e 3} {h : Admitted r}
  {Wire : Type} (f : Route h Wire) (s : Supply) (p : Prover r Wire)

def VerifyCreate (t : Coins r Wire) : Prop :=
  f.Verify s p t ∧ Fresh24.Transaction.check (f.transaction (Bundle.Application.output p t none 0))
    r.endpoints = true

theorem create_iff (t : Coins r Wire) :
    (f.app s).Accepted p t ↔ f.VerifyCreate s p t :=
  and_congr_left' (f.accepted_iff s p t)

variable [Finite Wire] {q : ℕ}

theorem create_loss (bounded : p.QueryBound q) (limit : q ≤ queries) (profile : r.Profile) :
    probability ((f.app s).Missed p) ≤ 5 / 2 ^ 20 + f.primitive s p 145 := by
  have loss := f.loss s p bounded limit ((f.app s).Missed p)
    (fun t bad => ((f.app s).create p t (r.gates profile) bad.1).resolve_left bad.2)
  have size : Fintype.card r.Index ≤ 5 := by
    let s₀ : r.Submission := ⟨fun _ => Classical.arbitrary _, fun _ _ => Classical.arbitrary _⟩
    let w : r.Witnesses := fun _ _ => 0
    rw [Fintype.card_option, Fintype.card_fin]
    exact (r.profile_limits s₀ w profile).2.1
  exact loss.trans (add_le_add
    (div_le_div_of_nonneg_right (by exact_mod_cast size) (by positivity)) le_rfl)

theorem create (bounded : p.QueryBound q) (limit : q ≤ queries) (profile : r.Profile)
    (hard : f.primitive s p 145 ≤ 3 / 2^12) :
    probability ((f.app s).FalseAcceptance p) ≤ probability ((f.app s).Missed p) ∧
    probability ((f.app s).Missed p) ≤ 773 / 2^20 ∧ (773 : ℝ) / 2^20 < 1 / 2^10 :=
  ⟨(f.app s).false_le_missed p, (f.create_loss s p bounded limit profile).trans
    ((add_le_add le_rfl hard).trans (by norm_num)), by norm_num⟩

end
end ProtogaLattice.Akita.K30.Route

#audit_axioms ProtogaLattice.Akita.K30.Route.create_iff
#audit_axioms ProtogaLattice.Akita.K30.Route.create_loss
#audit_axioms ProtogaLattice.Akita.K30.Route.create
