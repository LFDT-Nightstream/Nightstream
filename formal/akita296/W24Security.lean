import W24Games
import W24Statement

/-! DR-034 Small. Joint extraction failure and original false acceptance.
All five computational terms refer to explicit reductions of the same program. -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.Fresh24.Starstream

open ProtogaLattice.Exec
open W24 (Index)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

theorem union_four {a b c d e : Prop}
    [Decidable a] [Decidable b] [Decidable c] [Decidable d] [Decidable e]
    (cases : a → b ∨ c ∨ d ∨ e) :
    (if a then (1 : ℝ) else 0) ≤
      (if b then 1 else 0) + (if c then 1 else 0) + (if d then 1 else 0) + (if e then 1 else 0) := by
  split_ifs <;> norm_num
  rcases cases (by assumption) with _ | _ | _ | _ <;> contradiction

section
variable {Id Seed A : Type} [Registration A] [Execution A]
  (registry : Id → A) (t : Tests registry) (program : Program Id Seed)
  (prices : Budget) (fees : W24.SolverFees) [Fintype Seed]

theorem report_games :
    game registry program prices (HasHit registry) ≤
      game registry program prices t.lane +
      game registry program prices t.state +
      game registry program prices t.chain +
      game registry program prices t.eta := by
  unfold game
  simp only [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun s _ => Finset.expect_le_expect fun coins _ => ?_
  exact union_four (t.reports ((reporter registry program prices s coins).runFor prices.time))

variable [Finite Id] [Nonempty Seed]

theorem security_curve (limited : Limited program prices.queries) :
    falseAcceptance registry program ≤ probability (MissExecution registry program) ∧
    probability (MissExecution registry program) ≤
      1 / 2 ^ 17 + 1 / 2 ^ 14 + 1 / 2 ^ 16 +
      (∑ i : Index, matrixSuccess registry program prices fees i) +
      game registry program prices t.lane +
      game registry program prices t.state +
      game registry program prices t.chain +
      game registry program prices t.eta := by
  refine ⟨false_le_execution registry program, (joint_loss registry program prices fees limited).trans ?_⟩
  refine (add_le_add le_rfl (add_le_add le_rfl (add_le_add le_rfl (add_le_add le_rfl
    (report_games registry t program prices))))).trans ?_
  simp only [add_assoc, le_refl]

theorem bounded_loss (limited : Limited program prices.queries)
    (msis : ∀ i : Index, matrixSuccess registry program prices fees i ≤ 1 / 2 ^ 18)
    (lane : game registry program prices t.lane ≤ 1 / 2 ^ 13)
    (state : game registry program prices t.state ≤ 1 / 2 ^ 13)
    (chain : game registry program prices t.chain ≤ 1 / 2 ^ 13)
    (eta : game registry program prices t.eta ≤ 1 / 2 ^ 13) :
    probability (MissExecution registry program) ≤ 189 / 2 ^ 18 := by
  refine (with_msis registry program prices fees limited msis).trans ?_
  have hashes := add_le_add (add_le_add (add_le_add lane state) chain) eta
  refine (add_le_add le_rfl ((report_games registry t program prices).trans hashes)).trans ?_
  norm_num

end

theorem close_ten (x y : ℝ) (cover : x ≤ y) (bound : y ≤ 189 / 2 ^ 18) :
    x ≤ y ∧ y ≤ 189 / 2 ^ 18 ∧ x < 1 / 2 ^ 10 :=
  ⟨cover, bound, lt_of_le_of_lt (le_trans cover bound) (by norm_num)⟩

variable {Id Seed : Type} (registry : Id → Statement) (program : Program Id Seed)
  (prices : Budget) (fees : W24.SolverFees) [Fintype Seed] [Finite Id] [Nonempty Seed]

/-- The program may select the registered claim adaptively. Its seed, the
fresh setup and the ideal challenge table are independent. All four application
bounds apply to the stopped reporter, with the particular cost schedule in prices. -/
theorem ten_bit (limited : Limited program prices.queries)
    (msis : ∀ i : Index, matrixSuccess registry program prices fees i ≤ 1 / 2 ^ 18)
    (lane : game registry program prices (LaneWin registry) ≤ 1 / 2 ^ 13)
    (state : game registry program prices (StateWin registry) ≤ 1 / 2 ^ 13)
    (chain : game registry program prices (ChainWin registry) ≤ 1 / 2 ^ 13)
    (eta : game registry program prices (Round.RoundWin registry) ≤ 1 / 2 ^ 13) :
    falseAcceptance registry program ≤ probability (MissExecution registry program) ∧
    probability (MissExecution registry program) ≤ 189 / 2 ^ 18 ∧
    falseAcceptance registry program < 1 / 2 ^ 10 :=
  close_ten (falseAcceptance registry program) (probability (MissExecution registry program))
    (false_le_execution registry program)
    (bounded_loss registry (fullTests registry) program prices fees limited msis lane state chain eta)

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.union_four
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.report_games
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.security_curve
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.bounded_loss
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.ten_bit

end
end ProtogaLattice.Akita.Fresh24.Starstream
