import K30FreshLocalReports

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

variable [DecidableEq K] {Ω : Type} (C : Seed → Pcs Root Proof Link) (A : Seed → Key)
  (c : Fin 4) (p : Seed → Ω → Algorithm D)

abbrev Report (D : Setup Root Proof Link K m) :=
  Pcs Root Proof Link → Scope → Key → Algorithm D → H Root Proof Link → Randomness K m → Prop

abbrev find (s : Seed) : Extractor Root Proof Link K m := extract D (C s) (s, c) (A s)

def fails (f : Seed → Extractor Root Proof Link K m) : Event Root Proof Link K m Ω :=
  fun w => miss D (C w.1) (w.1, c) (A w.1) (p w.1 w.2) (opener := f w.1)

def event (test : Report D) : Event Root Proof Link K m Ω :=
  fun w => test (C w.1) (w.1, c) (A w.1) (p w.1 w.2)

def curveConflict : Event Root Proof Link K m Ω := fun w => fixed D (p w.1 w.2)
def curveAgreement : Event Root Proof Link K m Ω := fun w => agreement D (p w.1 w.2)

variable [Finite Root] [Finite Proof] [Finite Link] [Fintype K] [Fintype Ω] [Nonempty Ω]

def risk (test : Report D) := probability (event D C A c p test)

omit [DecidableEq K] in
theorem rare_le {q : ℕ} (count : ∀ s ω, (p s ω).Bounded q) (budget : q + 16 ≤ 2 ^ 40) :
    risk D C A c p (rare D) ≤ 1 / 2 ^ 26 := by
  refine Finset.expect_le Finset.univ_nonempty fun w _ => ?_
  have h := Tree.rare_le (scopedTest (PCS.test (C w.1)) (w.1, c)) (A w.1)
    (request D) D.decode feature (p w.1 w.2) (count w.1 w.2) budget
  refine le_trans (le_of_eq ?_) h
  refine Finset.expect_congr (congrArg (@Finset.univ _) (Subsingleton.elim _ _)) fun _ _ => ?_
  exact Finset.expect_congr (congrArg (@Finset.univ _) (Subsingleton.elim _ _)) fun _ _ => rfl

theorem reduction {q : ℕ} (count : ∀ s ω, (p s ω).Bounded q) (budget : q + 16 ≤ 2 ^ 40) :
    probability (fails D C A c p (find D C A c)) ≤
      probability (curveConflict D p) + (probability (curveAgreement D p) +
        (1 / 2 ^ 26 + (risk D C A c p (doubleAnswer D) +
          (risk D C A c p (rebind D) + risk D C A c p (linear D))))) := by
  have fail := union (fails D C A c p (find D C A c)) (curveConflict D p)
    (curveAgreement D p) (event D C A c p (rare D)) (event D C A c p (doubleAnswer D))
    (event D C A c p (rebind D)) (event D C A c p (linear D)) (fun w => classify D
      (C w.1) (w.1, c) (A w.1) (p w.1 w.2))
  exact fail.trans (add_le_add le_rfl (add_le_add le_rfl
    (add_le_add (rare_le D C A c p count budget) le_rfl)))

theorem bound {q : ℕ} (count : ∀ s ω, (p s ω).Bounded q) (budget : q + 16 ≤ 2 ^ 40)
    (curve : probability (curveConflict D p) ≤ 1 / 2 ^ 23)
    (challenge : probability (curveAgreement D p) ≤ 1 / 2 ^ 23)
    (point : risk D C A c p (doubleAnswer D) ≤ 1 / 2 ^ 23)
    (interpolation : risk D C A c p (rebind D) ≤ 1 / 2 ^ 23)
    (image : risk D C A c p (linear D) ≤ 1 / 2 ^ 23) :
    probability (fails D C A c p (find D C A c)) ≤ 41 / 2 ^ 26 ∧
    probability (fails D C A c p (find D C A c)) < 1 / 2 ^ 20 := by
  have h := (reduction D C A c p count budget).trans (add_le_add curve (add_le_add challenge
    (add_le_add le_rfl (add_le_add point (add_le_add interpolation image)))))
  exact ⟨h.trans (by norm_num), h.trans_lt (by norm_num)⟩

end Local

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.Report
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.find
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.fails
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.event
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.curveConflict
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.curveAgreement
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.risk
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.rare_le
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.reduction
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.bound
