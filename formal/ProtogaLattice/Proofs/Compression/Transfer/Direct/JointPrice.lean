import ProtogaLattice.Proofs.Compression.Transfer.Direct.Readback
import ProtogaLattice.Proofs.IVC.Scheme.Selected

/-! # Joint work of opening the tables and producing a reduction output -/

namespace ProtogaLattice.Protocols.IVC.Chain

open Finset
open scoped BigOperators

variable {T : Types} {P : Type} {S : Scheme T} {R : Relations T}

def original : {st : Stage T P} → {n : ℕ} → (ch : Chain S R st n) → ch.last.Tape → st.Tape
  | _, _, .nil _, t => t
  | _, _, .cons _ _ tail, t => (tail.original t).1

theorem original_mean {st : Stage T P} {n : ℕ} (ch : Chain S R st n) (f : st.Tape → ℝ) :
    (𝔼 t : ch.last.Tape, f (ch.original t)) = 𝔼 t : st.Tape, f t := by
  induction ch with
  | nil => rfl
  | @cons st E k rest ih =>
    rw [show (𝔼 t : (Chain.cons st E rest).last.Tape, f ((Chain.cons st E rest).original t)) =
      𝔼 t : rest.last.Tape, (fun p : st.Tape × E.Coins => f p.1) (rest.original t) from rfl,
      ih (fun p => f p.1)]
    change (𝔼 t : st.Tape × E.Coins, f t.1) = _
    rw [← univ_product_univ,expect_product]
    exact expect_congr rfl fun t _ => Fintype.expect_const (ι := E.Coins) (f t)

end ProtogaLattice.Protocols.IVC.Chain

namespace ProtogaLattice.Exec.IVC.Lane.ReplayWork.Readback

open Finset Protocols.IVC
open scoped BigOperators

variable {A : Solver} (X : Readback A) {Ω : Type} [Fintype Ω] [Nonempty Ω]
  (source : Ω → X.Tape) (em : Paired Ω)

noncomputable def combined := 𝔼 t : Ω × em.solver.Coins,
  ((X.solver.cost (X.exchange (source t.1)).2 : ℝ) + em.solver.cost (em.pair t).2)

theorem combined_eq
    (uniform : ∀ f : X.Tape → ℝ, (𝔼 r : Ω, f (source r)) = 𝔼 r : X.Tape, f r) :
    X.combined source em = X.solver.mean + em.solver.mean := by
  rw [combined,expect_add_distrib]
  congr 1
  · rw [← univ_product_univ,expect_product]
    refine Eq.trans (expect_congr rfl fun r _ => Fintype.expect_const (ι := em.solver.Coins)
      (X.solver.cost (X.exchange (source r)).2 : ℝ)) ?_
    exact (uniform fun t => (X.solver.cost (X.exchange t).2 : ℝ)).trans X.joint_mean
  · refine Eq.trans (Fintype.expect_equiv em.pair _
      (fun t => (em.solver.cost t.2 : ℝ)) (fun _ => rfl)) ?_
    rw [← univ_product_univ,expect_product]
    exact Fintype.expect_const (ι := Ω) em.solver.mean

theorem report_le
    (uniform : ∀ f : X.Tape → ℝ, (𝔼 r : Ω, f (source r)) = 𝔼 r : X.Tape, f r) :
    em.solver.mean ≤ X.combined source em := by
  rw [X.combined_eq source em uniform]
  exact le_add_of_nonneg_left ((by positivity : (0:ℝ) ≤ X.solver.control +
    (X.solver.published.length:ℝ)).trans X.solver.control_le)

end ProtogaLattice.Exec.IVC.Lane.ReplayWork.Readback
