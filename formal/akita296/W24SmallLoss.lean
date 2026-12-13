import W24FixedGame
import W24SmallLossEvent

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1250000

namespace ProtogaLattice.Akita.Fresh24.Starstream.SmallLoss

open ProtogaLattice.Exec
open W24 (SetupVector Index)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

variable (stream : W24.Lazy.StreamFees)

def budget : Budget := ⟨W24.SmallLoss.capIndex, by decide, stream⟩

def time : ℕ :=
  stream.setup + 1 + ((stream.request + 1) * 99942107768312568688771072 + (stream.output + 1))

theorem budget_time : (budget stream).time = time stream := by
  unfold Budget.time W24.Priced.time budget time
  rw [W24.SmallLoss.cap_size.1]

variable {Id Seed A : Type} [Registration A] (registry : Id → A) (program : Program Id Seed)
  (fees : W24.SolverFees) (s : SetupVector)

theorem solver_cost (i : Index) (matrix : W24.Challenge i) (coins : MatrixCoins Seed) :
    (solver registry program (budget stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + time stream) := by
  rw [← budget_time]
  exact Starstream.solver_cost registry program (budget stream) fees i matrix coins

variable [Execution A] [Fintype Seed] [Finite Id] [Nonempty Seed]

theorem joint_loss (limited : ∀ seed, (program s seed).QueryBound 1023) :
    AtSetup.miss registry program s ≤ 1 / 2 ^ 20 + (1 / 2 ^ 20 + (1 / 2 ^ 20 +
      ((∑ i : Index, AtSetup.matrixSuccess registry program (budget stream) fees s i) +
        AtSetup.game registry program (budget stream) s (HasHit registry)))) := by
  have h := W24.SmallLoss.failure_add_event stream (experiment registry) program
    (fun setup _ => Reported registry setup) s (fun _ => disjoint registry s)
    limited (Fintype.card_fin _) rfl (stages registry s).le
  refine (AtSetup.first_loss registry program s).trans (h.trans ?_)
  exact add_le_add_right (add_le_add_right (add_le_add_right
    (add_le_add (AtSetup.matrix_total registry program (budget stream) fees s).le
      (AtSetup.hit_le_game registry program (budget stream) s)) _) _) _

theorem bounded_loss (t : Tests registry)
    (limited : ∀ seed, (program s seed).QueryBound 1023)
    (msis : ∀ i : Index, AtSetup.matrixSuccess registry program (budget stream) fees s i ≤ 1 / 2 ^ 23)
    (lane : AtSetup.game registry program (budget stream) s t.lane ≤ 1 / 2 ^ 19)
    (state : AtSetup.game registry program (budget stream) s t.state ≤ 1 / 2 ^ 19)
    (chain : AtSetup.game registry program (budget stream) s t.chain ≤ 1 / 2 ^ 19)
    (eta : AtSetup.game registry program (budget stream) s t.eta ≤ 1 / 2 ^ 19) :
    AtSetup.miss registry program s ≤ 127 / 2 ^ 23 := by
  have kernels := Finset.sum_le_sum (s := Finset.univ) fun i _ => msis i
  have hashes := (AtSetup.report_games registry program (budget stream) s t).trans
    (add_le_add (add_le_add (add_le_add lane state) chain) eta)
  conv_rhs at kernels => rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, W24.occurrences]
  have h := joint_loss stream registry program fees s limited
  norm_num at kernels
  linarith only [h, kernels, hashes]

theorem margin : (64 : ℝ) * (127 / 2 ^ 23) < 1 / 2 ^ 10 := by norm_num

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.SmallLoss.budget_time
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.SmallLoss.solver_cost
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.SmallLoss.joint_loss
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.SmallLoss.bounded_loss
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.SmallLoss.margin

end
end ProtogaLattice.Akita.Fresh24.Starstream.SmallLoss
