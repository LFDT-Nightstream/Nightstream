import W24SubmissionSecurity

/-! Akita Lemma 10.20. At one fixed setup the solvers receive its actual
matrix views, with the same setup filling the remaining coordinates.
Averaging over setups gives the uniform-challenge games. -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.Fresh24.Starstream.AtSetup

open NightstreamFPrime.Spec.Compression.Akita
open ProtogaLattice.Exec
open W24 (SetupVector Index views)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {Id Seed A : Type} [Registration A]
  (registry : Id → A) (program : Program Id Seed) (prices : Budget) (fees : W24.SolverFees)
  (s : SetupVector) [Fintype Seed]

def matrixSuccess (i : Index) : ℝ :=
  𝔼 coins : W24.Raw.Coins Seed,
    let action := solver registry program prices fees i (Setup.view (views.get i) s) (s, coins)
    if action.cost ≤ limit prices fees i ∧ action.result.isSome then (1 : ℝ) else 0

private def names (i : Index) (s : SetupVector) (coins : W24.Raw.Coins Seed) : Prop :=
  ∃ out, W24.finder (W24.Priced.finder prices.queries prices.work (experiment registry) program)
    s coins = some out ∧ out.1 = i

private theorem named (i : Index) :
    matrixSuccess registry program prices fees s i =
      𝔼 coins : W24.Raw.Coins Seed, if names registry program prices i s coins then (1 : ℝ) else 0 := by
  refine Finset.expect_congr rfl fun coins _ => if_congr ?_ rfl rfl
  rw [and_iff_right (solver_cost registry program prices fees i _ _)]
  unfold solver
  rw [(W24.strictSolver_within _ _ _ _ _ _).1]
  unfold W24.solve
  rw [Setup.embedded_isSome]
  change names registry program prices i
    (Setup.embed (views.get i) (Setup.view (views.get i) s) s) coins ↔ _
  rw [Setup.embed_view]

theorem matrix_total :
    (𝔼 coins : W24.Raw.Coins Seed, if
      (W24.finder (W24.Priced.finder prices.queries prices.work (experiment registry) program)
        s coins).isSome then (1 : ℝ) else 0) =
    ∑ i : Index, matrixSuccess registry program prices fees s i := by
  simp only [named]
  rw [← Finset.expect_sum_comm]
  refine Finset.expect_congr rfl fun coins _ => ?_
  unfold names
  rcases W24.finder (W24.Priced.finder prices.queries prices.work (experiment registry) program)
      s coins with _ | out <;> simp

theorem matrix_average (i : Index) :
    (𝔼 s : SetupVector, matrixSuccess registry program prices fees s i) =
      Starstream.matrixSuccess registry program prices fees i := by
  simp only [named]
  rw [matrix_exact, Setup.expect_embed (W24.fits i) fun s =>
    𝔼 coins : W24.Raw.Coins Seed, if names registry program prices i s coins then (1 : ℝ) else 0]
  refine Finset.expect_congr rfl fun M _ => ?_
  conv_rhs => rw [NightstreamFPrime.Spec.Checkpoint.expect_pair]
  refine Finset.expect_congr rfl fun t _ => Finset.expect_congr rfl fun coins _ => ?_
  refine if_congr ?_ rfl rfl
  unfold W24.solve
  rw [Setup.embedded_isSome]
  rfl

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.AtSetup.matrix_total
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.AtSetup.matrix_average

end
end ProtogaLattice.Akita.Fresh24.Starstream.AtSetup
