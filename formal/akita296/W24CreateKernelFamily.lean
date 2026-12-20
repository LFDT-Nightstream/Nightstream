import W24HistoryKernel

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

variable {Id Seed A : Type} [SystemRows A]
  (registry : Id → A) (program : Program Id Seed) (prices : Budget) (fees : W24.SolverFees)
  (s : SetupVector)

def emitsKernel (coins : W24.Raw.Coins Seed) (i : Index) : Prop :=
  let M := Setup.view (views.get i) s
  let action := solver registry program prices fees i M (s, coins)
  ∃ z, stoppedVector (views.get i) M action (limit prices fees i) = some z ∧
    IsKernel (views.get i) M z

theorem emitsKernel_iff (coins : W24.Raw.Coins Seed) (i : Index) :
    emitsKernel registry program prices fees s coins i ↔
      ∃ out, W24.finder (W24.Priced.finder prices.queries prices.work (experiment registry) program)
        s coins = some out ∧ out.1 = i := by
  unfold emitsKernel
  dsimp only
  rw [← stoppedVector_iff, and_iff_right (solver_cost registry program prices fees i _ _)]
  unfold solver
  rw [(W24.strictSolver_within _ _ _ _ _ _).1]
  unfold W24.solve
  rw [Setup.embedded_isSome]
  dsimp only
  rw [Setup.embed_view]
  rfl

theorem familyHit_iff (coins : W24.Raw.Coins Seed) :
    (∃ i, emitsKernel registry program prices fees s coins i) ↔
      (W24.finder (W24.Priced.finder prices.queries prices.work (experiment registry) program)
        s coins).isSome := by
  simp only [emitsKernel_iff]
  cases W24.finder (W24.Priced.finder prices.queries prices.work (experiment registry) program)
    s coins <;> simp

variable [Fintype Seed]

def familySuccess : ℝ :=
  𝔼 coins : W24.Raw.Coins Seed,
    if ∃ i, emitsKernel registry program prices fees s coins i then (1 : ℝ) else 0

theorem familySuccess_eq :
    familySuccess registry program prices fees s =
      ∑ i : Index, kernelSuccess registry program prices fees s i := by
  simp only [← matrix_eq_kernel]
  rw [← matrix_total]
  refine Finset.expect_congr rfl fun coins _ => if_congr ?_ rfl rfl
  exact familyHit_iff registry program prices fees s coins

end
end ProtogaLattice.Akita.Fresh24.Starstream.AtSetup

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.AtSetup.emitsKernel_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.AtSetup.familyHit_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.AtSetup.familySuccess_eq
