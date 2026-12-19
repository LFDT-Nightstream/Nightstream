import W24SubmissionChecks

/-! Akita Theorem 10.45 and DR-034. The verifier's original table is sampled
once. A false compact submission on that table is charged to the projected
prover, with no averaging over alternative presentations of the packed body. -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.Fresh24.Factored.Small
open ProtogaLattice.Exec
open Starstream (Oracle matrixSuccess game probability MissExecution)
open W24 (SetupVector Index)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section
variable {Id Seed : Type} [Finite Id] [Fintype Seed]
    (registry : Id → Compact.Statement) (attack : Attack Id Seed)

def chance (event : SetupVector → Submission Id → Oracle Id → Prop) : ℝ :=
  𝔼 s : SetupVector, 𝔼 seed : Seed, 𝔼 table : Oracle Id,
    if event s ((attack s seed).run table) table then (1 : ℝ) else 0

private theorem indicator_le {a b : Prop} [Decidable a] [Decidable b] (h : a → b) :
    (if a then (1 : ℝ) else 0) ≤ if b then 1 else 0 := by
  split_ifs with ha hb
  · exact le_rfl
  · exact (hb (h ha)).elim
  · exact zero_le_one
  · exact le_rfl

theorem chance_mono {a b : SetupVector → Submission Id → Oracle Id → Prop}
    (h : ∀ s sub table, a s sub table → b s sub table) :
    chance attack a ≤ chance attack b := by
  unfold chance
  refine Finset.expect_le_expect fun _ _ => Finset.expect_le_expect fun _ _ =>
    Finset.expect_le_expect fun _ _ => indicator_le (h _ _ _)

theorem false_le :
    chance attack (FalseSubmission registry) ≤
      Starstream.falseAcceptance registry (program attack) := by
  unfold chance Starstream.falseAcceptance
  refine Finset.expect_le_expect fun s _ => Finset.expect_le_expect fun seed _ =>
    Finset.expect_le_expect fun table _ => ?_
  exact indicator_le (same_submission registry s (attack s seed) table)

variable [Nonempty Seed] (prices : Starstream.Budget) (fees : W24.SolverFees)

/-- The typed suffix checks the clear messages. No distributional claim
about the native digest or the deployed challenge function is needed here. -/
theorem ten_bit
    (bound : ∀ s seed, (attack s seed).QueryBound prices.queries)
    (msis : ∀ i : Index, matrixSuccess registry (program attack) prices fees i ≤ 1 / 2 ^ 18)
    (lane : game registry (program attack) prices (Compact.lane registry) ≤ 1 / 2 ^ 13)
    (state : game registry (program attack) prices (Compact.state registry) ≤ 1 / 2 ^ 13)
    (chain : game registry (program attack) prices (Compact.chain registry) ≤ 1 / 2 ^ 13)
    (eta : game registry (program attack) prices (Compact.eta registry) ≤ 1 / 2 ^ 13) :
    chance attack (FalseSubmission registry) ≤ probability (MissExecution registry (program attack)) ∧
    probability (MissExecution registry (program attack)) ≤ 189 / 2 ^ 18 ∧
    chance attack (FalseSubmission registry) < 1 / 2 ^ 10 := by
  have chainBound := Compact.ten_bit registry (program attack) prices fees
    (limited attack bound) msis lane state chain eta
  exact Starstream.close_ten _ _ ((false_le registry attack).trans chainBound.1) chainBound.2.1

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.chance_mono
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.false_le
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.ten_bit

end
end ProtogaLattice.Akita.Fresh24.Factored.Small
