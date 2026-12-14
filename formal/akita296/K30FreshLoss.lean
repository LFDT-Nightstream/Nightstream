import K30FreshTrial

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

attribute [local instance] cubeOrder
attribute [local instance] pointSpace
attribute [local irreducible] Application.lane

namespace Lane

open ChangeLane

variable {Root Proof Link K : Type} {m : ℕ} [Field K] {r : Change.Programs}
    (D : Setup Root Proof Link K m) (b : Model r Root Proof Link (D.acc 0)) (c : Fin 4)

variable (k : Fin 2) {Ω : Type}

abbrev Source (Ω : Type) := ∀ s, Ω → Producer D b c s
abbrev Event (Root Proof Link K : Type) (m : ℕ) (Ω : Type) :=
  Seed × Ω → H Root Proof Link → Randomness K m → Prop

variable (p : Source D b c Ω)
  (w : Seed × Ω) (h : H Root Proof Link) (M : Randomness K m)

def failed : Prop := (trial D b c w.1 (p w.1 w.2) h M).failure 2 k.val h

def rootHit : Prop := ∃ u,
  (experiment D b c w.1 k (p w.1 w.2) h M).updateReport h = some u ∧ D.root M h u

def lucky : Prop :=
  let e := experiment D b c w.1 k (p w.1 w.2) h M
  rare e.test (key e.app e.seed) e.producer e.select h

def doubleAnswer : Prop :=
  PCS.doubleAnswer (b.pcs w.1 c) (experiment D b c w.1 k (p w.1 w.2) h M) h

def rebind : Prop :=
  PCS.interpolation (b.pcs w.1 c) (experiment D b c w.1 k (p w.1 w.2) h M) h

def linear : Prop :=
  PCS.mapConflict (b.pcs w.1 c) (experiment D b c w.1 k (p w.1 w.2) h M) h

theorem classify (bad : failed D b c k p w h M) :
    rootHit D b c k p w h M ∨ lucky D b c k p w h M ∨ doubleAnswer D b c k p w h M ∨
      rebind D b c k p w h M ∨ linear D b c k p w h M := by
  have fail := (trial D b c w.1 (p w.1 w.2) h M).failure_imp 2 k.val h bad
  rcases PCS.reduce (b.pcs w.1 c) (experiment D b c w.1 k (p w.1 w.2) h M) (w.1, c)
    rfl h fail with ⟨u, report, invalid⟩ | other
  · exact .inl ⟨u, report, D.invalid_root M h u invalid⟩
  · exact .inr other

variable [Fintype Ω] [Finite Root] [Finite Proof] [Finite Link] [Fintype K]

def probability (event : Event Root Proof Link K m Ω) : ℝ :=
  𝔼 x, 𝔼 a, 𝔼 N, if event x a N then (1 : ℝ) else 0

omit [Field K] in
theorem union (f a b₁ b₂ b₃ b₄ : Event Root Proof Link K m Ω)
    (sub : ∀ x t N, f x t N → a x t N ∨ b₁ x t N ∨ b₂ x t N ∨ b₃ x t N ∨ b₄ x t N) :
    probability f ≤ probability a +
      (probability b₁ + (probability b₂ + (probability b₃ + probability b₄))) := by
  unfold probability
  simp only [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun x _ => Finset.expect_le_expect fun t _ =>
    Finset.expect_le_expect fun N _ => ?_
  by_cases h : f x t N
  · rw [ite_eq_left h]
    rcases sub x t N h with h | h | h | h | h <;> rw [ite_eq_left h] <;>
      split_ifs <;> norm_num
  · rw [ite_eq_right h]
    positivity

variable [Nonempty Ω]

theorem reduction {q : ℕ} (bounded : ∀ s ω, (p s ω).Bounded q) (budget : q + 16 ≤ 2 ^ 40) :
    probability (failed D b c k p) ≤ probability (rootHit D b c k p) +
      (1 / 2 ^ 26 + (probability (doubleAnswer D b c k p) +
        (probability (rebind D b c k p) + probability (linear D b c k p)))) := by
  have scarce : probability (lucky D b c k p) ≤ 1 / 2 ^ 26 :=
    Finset.expect_le Finset.univ_nonempty fun x _ =>
      rare_le D b c x.1 k (p x.1 x.2) (bounded x.1 x.2) budget
  exact (union _ _ _ _ _ _ (classify D b c k p)).trans
    (add_le_add le_rfl (add_le_add scarce le_rfl))

theorem bound {q : ℕ} (bounded : ∀ s ω, (p s ω).Bounded q) (budget : q + 16 ≤ 2 ^ 40)
    (challenge : probability (rootHit D b c k p) ≤ 1 / 2 ^ 23)
    (point : probability (doubleAnswer D b c k p) ≤ 1 / 2 ^ 23)
    (interpolation : probability (rebind D b c k p) ≤ 1 / 2 ^ 23)
    (image : probability (linear D b c k p) ≤ 1 / 2 ^ 23) :
    probability (failed D b c k p) ≤ 33 / 2 ^ 26 ∧
    probability (failed D b c k p) < 1 / 2 ^ 20 := by
  have h := (reduction D b c k p bounded budget).trans (add_le_add challenge
    (add_le_add le_rfl (add_le_add point (add_le_add interpolation image))))
  exact ⟨h.trans (by norm_num), h.trans_lt (by norm_num)⟩

end Lane

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.Source
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.Event
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.failed
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.rootHit
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.lucky
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.doubleAnswer
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.rebind
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.linear
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.classify
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.probability
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.union
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.reduction
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.bound
