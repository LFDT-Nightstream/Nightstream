import K30ChangeDelivery
import K30ChangeResources
import K30ChangeGame

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 850000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Fold

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open scoped BigOperators
open Exec.IVC.Lane.Change (Ends)
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

noncomputable section

variable (r : Programs) (u : Registration r) {Msg Tape Coin : Type} (parse : Reader Msg)
  (p : Producer r Ends Msg Tape) (P : Extractors r Msg Tape Coin)
  [Finite Msg] [Fintype Tape] [Nonempty Tape] [Fintype Coin] [Nonempty Coin]

def matrixRisk : ℝ := 𝔼 a, ∑ i, advantage (r.deploy a) parse (p a) i

def miss : Trial r Msg Tape := fun b y v o =>
  Miss (r.deploy b) parse (u.guard b) y (p b y v) o

theorem packet_loss (budget : Bounded r p) :
    mean r (miss r u parse p) ≤ 1 / 2^20 + matrixRisk r parse p := by
  have h := Finset.expect_le_expect (s := Finset.univ) fun a _ =>
    knowledge (r.deploy a) parse (u.guard a) (p a) (budget a)
  rw [Finset.expect_add_distrib, Finset.expect_const Finset.univ_nonempty] at h
  exact h

omit [Nonempty Tape] in
theorem forgery_le (x : Plan P) :
    mean r (forgery r u parse p) ≤ 𝔼 d, mean r (failure r u parse p P x d) := by
  refine le_trans (b := 𝔼 _ : Draw Coin, mean r (forgery r u parse p)) ?_ ?_
  · exact le_of_eq (Finset.expect_const Finset.univ_nonempty _).symm
  exact Finset.expect_le_expect fun d _ => mean_mono r (forgery_failure r u parse p P x d)

theorem loss (x : Plan P) (budget : Bounded r p) :
    (𝔼 d, mean r (failure r u parse p P x d)) ≤
      1 / 2^20 + matrixRisk r parse p +
      ((𝔼 d, mean r (endpoint r u parse p P x d)) +
      ((𝔼 d, mean r (collision r parse p P x d)) +
      ((𝔼 d, mean r (binding r parse p P x d)) +
        (𝔼 d, mean r (anyFailure r parse u.guard p P x d))))) := by
  have one (d : Draw Coin) :
      mean r (failure r u parse p P x d) ≤
      mean r (miss r u parse p) + (mean r (endpoint r u parse p P x d) +
      (mean r (collision r parse p P x d) + (mean r (binding r parse p P x d) +
        mean r (anyFailure r parse u.guard p P x d)))) := by
    refine (mean_mono r (reduce r u parse p P x d)).trans ?_
    exact (mean_union r _ _).trans (add_le_add le_rfl
      ((mean_union r _ _).trans (add_le_add le_rfl
        ((mean_union r _ _).trans (add_le_add le_rfl (mean_union r _ _))))))
  have h := Finset.expect_le_expect (s := Finset.univ) fun d _ => one d
  simp only [Finset.expect_add_distrib, Finset.expect_const, Finset.univ_nonempty] at h
  exact h.trans (add_le_add (packet_loss r u parse p budget) le_rfl)

def allowance : ℝ := 1 / 2^20 + 1 / 2^12 + 3 / 2^13 + 8 / 2^19

theorem scale : allowance = 657 / 2^20 ∧ allowance < 1 / 2^10 := by
  norm_num [allowance]

theorem ten (budget : Bounded r p)
    (akita : matrixRisk r parse p ≤ 1 / 2^12)
    (localFold : Knowledge r parse u.guard p P (1 / 2^19))
    (msis : ∀ x : Plan P, (𝔼 d, mean r (binding r parse p P x d)) ≤ 1 / 2^13)
    (state : ∀ x : Plan P, (𝔼 d, mean r (collision r parse p P x d)) ≤ 1 / 2^13)
    (roots : ∀ x : Plan P, (𝔼 d, mean r (endpoint r u parse p P x d)) ≤ 1 / 2^13) :
    ∃ x : Plan P, mean r (forgery r u parse p) ≤ (𝔼 d, mean r (failure r u parse p P x d)) ∧
      (𝔼 d, mean r (failure r u parse p P x d)) ≤ allowance ∧
      allowance < 1 / 2^10 ∧ (∀ a, Work (r.deploy a) parse (p a)) ∧
      ∀ d a s z t, calls r parse p P x d a s z t ≤ 8 := by
  obtain ⟨x, each⟩ := select r parse u.guard p P localFold
  refine ⟨x, forgery_le r u parse p P x, (loss r u parse p P x budget).trans ?_,
    scale.2, fun a => work (r.deploy a) parse (p a) (budget a), calls_le r parse p P x⟩
  refine (add_le_add (add_le_add le_rfl akita)
    (add_le_add (roots x) (add_le_add (state x) (add_le_add (msis x) each)))).trans ?_
  norm_num [allowance]

end
end ProtogaLattice.Akita.K30.Change.Fold

#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.matrixRisk
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.packet_loss
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.forgery_le
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.loss
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.scale
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.ten
