import K30FreshEvidence
import K30FreshChange

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace PCS

open Classical
open scoped BigOperators

variable {Root Proof Link : Type} {B : Accumulator (Tag Root Link) (Proof × Proof)}
  (P : Commitment Root Proof Link) (e : Experiment (Tag Root Link) (Proof × Proof) B)

def doubleAnswer := reported e.test (key e.app e.seed) e.producer e.select (duplicates P)
def interpolation := reported e.test (key e.app e.seed) e.producer e.select (altered P)
def mapConflict := reported e.test (key e.app e.seed) e.producer e.select
  (fun g s => mismatch P g s (key e.app e.seed))

theorem reduce (scope : Scope) (uses : e.test = scopedTest (test P) scope)
    (h : Oracle (Tag Root Link) (Proof × Proof)) (fail : e.failure h) :
    e.badUpdate h ∨ rare e.test (key e.app e.seed) e.producer e.select h ∨
      doubleAnswer P e h ∨ interpolation P e h ∨ mapConflict P e h := by
  rcases e.reduction h fail with update | miss
  · exact .inl update
  right
  rcases classify _ _ _ _ _ miss with lucky | bad
  · exact .inl lucky
  right
  have found : ∃ d, report e.test (key e.app e.seed) e.producer e.select h = some d ∧
      (ambiguous e.test (key e.app e.seed) d.1 d.2 ∨
        inconsistent e.test (key e.app e.seed) d.1 d.2) := by
    rcases bad with ⟨d, hd, bad⟩ | ⟨d, hd, bad⟩
    · exact ⟨d, hd, .inl bad⟩
    · exact ⟨d, hd, .inr bad⟩
  obtain ⟨d, hd, bad⟩ := found
  rw [uses] at bad
  rcases evidence P _ _ scope _ bad with twin | rebind | clash
  · exact .inl ⟨d, hd, twin⟩
  · exact .inr (.inl ⟨d, hd, rebind⟩)
  · exact .inr (.inr ⟨d, hd, clash⟩)

variable [Finite Root] [Finite Proof] [Finite Link]

theorem reduction_bound (scope : Scope) (uses : e.test = scopedTest (test P) scope)
    {q : ℕ} (bounded : e.producer.QueryBound q) (budget : q + 16 ≤ 2 ^ 40) :
    chance e.failure ≤ chance e.badUpdate + (1 / 2 ^ 26 + (chance (doubleAnswer P e) +
      (chance (interpolation P e) + chance (mapConflict P e)))) := by
  refine (chance_mono (reduce P e scope uses)).trans ((chance_union _ _).trans ?_)
  refine add_le_add le_rfl ((chance_union _ _).trans ?_)
  refine add_le_add (rare_le _ _ _ _ bounded budget) ((chance_union _ _).trans ?_)
  exact add_le_add le_rfl (chance_union _ _)

variable {Ω : Type} [Fintype Ω] [Nonempty Ω] (runs : Ω → Run (Tag Root Link) (Proof × Proof) B)
  (pcs : Ω → Commitment Root Proof Link) (n k : ℕ)

def advantage (event : Commitment Root Proof Link →
    Experiment (Tag Root Link) (Proof × Proof) B → Oracle (Tag Root Link) (Proof × Proof) → Prop) :
    ℝ := 𝔼 ω, chance (event (pcs ω) (selectFamily runs n k ω))

theorem losses (scope : Ω → Scope) (uses : ∀ ω, (runs ω).test = scopedTest (test (pcs ω)) (scope ω))
    {q : ℕ} (bounded : ∀ ω, (runs ω).producer.QueryBound q) (budget : q + 16 ≤ 2 ^ 40) :
    risk runs n k ≤ joint (selectFamily runs n k) Experiment.badUpdate +
      (1 / 2 ^ 26 + (advantage runs pcs n k doubleAnswer + (advantage runs pcs n k interpolation +
        advantage runs pcs n k mapConflict))) := by
  have each := Finset.expect_le_expect (s := Finset.univ) fun ω _ =>
    reduction_bound (pcs ω) ((runs ω).experiment n k) (scope ω) (uses ω)
      ((runs ω).query_bound n k (bounded ω)) budget
  simp only [Finset.expect_add_distrib, Fintype.expect_const] at each
  exact (risk_le runs n k).trans each

end PCS

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.doubleAnswer
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.interpolation
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.mapConflict
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.reduce
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.reduction_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.advantage
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.losses
