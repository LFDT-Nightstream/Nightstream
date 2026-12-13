import W24Security

/-! Recovery here uses the extractor's own output on the same probability
space as the original proof. A satisfying table is never supplied as a premise. -/

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24.Starstream

open ProtogaLattice.Exec
open W24 (SetupVector Index)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {Id Seed : Type} {A : Type} [Registration A] [Execution A] (registry : Id → A) (program : Program Id Seed)

def Accept (s : SetupVector) (sample : Randomness Id Seed) : Prop :=
  Accepted registry s (original registry s (program s sample.1) sample.2.1)

def Success (s : SetupVector) (sample : Randomness Id Seed) : Prop :=
  Accept registry program s sample ∧ ExecutionRecovered registry s (program s sample.1) sample.2

variable [Finite Id] [Fintype Seed]

private theorem partition (a b : Prop) [Decidable a] [Decidable (a ∧ b)] [Decidable (a ∧ ¬b)] :
    (if a then (1 : ℝ) else 0) =
      (if a ∧ b then 1 else 0) + (if a ∧ ¬b then 1 else 0) := by
  split_ifs <;> simp_all

theorem acceptance_partition :
    probability (Accept registry program) =
      probability (Success registry program) + probability (MissExecution registry program) := by
  unfold probability
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_congr rfl fun s _ => ?_
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_congr rfl fun sample _ => ?_
  unfold Success MissExecution Accept
  exact @partition _ _ (Classical.propDecidable _) (Classical.propDecidable _) (Classical.propDecidable _)

theorem recovered_mass {ε : ℝ} (bound : probability (MissExecution registry program) ≤ ε) :
    probability (Accept registry program) - ε ≤ probability (Success registry program) := by
  rw [acceptance_partition]
  exact sub_le_iff_le_add.mpr (add_le_add le_rfl bound)

theorem positive_recovery (accepted recovered ε : ℝ)
    (mass : accepted - ε ≤ recovered) (exceeds : ε < accepted) : 0 < recovered :=
  lt_of_lt_of_le (sub_pos.mpr exceeds) mass

end

noncomputable section
variable {Id Seed : Type} (registry : Id → Statement) (program : Program Id Seed)
  [Finite Id] [Fintype Seed] [Nonempty Seed] (prices : Budget) (fees : W24.SolverFees)

theorem success_branch (limited : Limited program prices.queries)
    (msis : ∀ i : Index, matrixSuccess registry program prices fees i ≤ 1 / 2 ^ 18)
    (lane : game registry program prices (LaneWin registry) ≤ 1 / 2 ^ 13)
    (state : game registry program prices (StateWin registry) ≤ 1 / 2 ^ 13)
    (chain : game registry program prices (ChainWin registry) ≤ 1 / 2 ^ 13)
    (eta : game registry program prices (Round.RoundWin registry) ≤ 1 / 2 ^ 13) :
    probability (Accept registry program) - 189 / 2 ^ 18 ≤ probability (Success registry program) :=
  recovered_mass registry program (ε := 189 / 2 ^ 18)
    (bounded_loss registry (fullTests registry) program prices fees limited msis lane state chain eta)

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.acceptance_partition
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.recovered_mass
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.positive_recovery
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.success_branch

end
end ProtogaLattice.Akita.Fresh24.Starstream
