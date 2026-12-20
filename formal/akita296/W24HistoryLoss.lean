import W24FixedGame
import W24HistoryLossEvent

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1250000

namespace ProtogaLattice.Akita.Fresh24.Starstream.HistoryLoss

open ProtogaLattice.Exec
open W24 (SetupVector Index)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

variable (n : ℕ) (stream : W24.Lazy.StreamFees)

def budget : Budget :=
  ⟨W24.HistoryCost.index n, (W24.HistoryCost.index_bound n).trans (by decide), stream⟩

def time : ℕ :=
  stream.setup + 1 +
    ((stream.request + 1) * W24.Priced.cap (W24.HistoryCost.index n) + (stream.output + 1))

theorem budget_time : (budget n stream).time = time n stream := rfl

variable {Id Seed A : Type} [SystemRows A] (registry : Id → A) (program : Program Id Seed)
  (fees : W24.SolverFees) (s : SetupVector)

theorem solver_cost (i : Index) (matrix : W24.Challenge i) (coins : MatrixCoins Seed) :
    (solver registry program (budget n stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + time n stream) := by
  rw [← budget_time]
  exact Starstream.solver_cost registry program (budget n stream) fees i matrix coins

variable [Execution A] [Fintype Seed] [Finite Id] [Nonempty Seed]

theorem joint_loss (limited : ∀ seed, (program s seed).QueryBound (W24.HistoryCost.queries n)) :
    AtSetup.miss registry program s ≤ 1 / 2 ^ 20 + (1 / 2 ^ 20 + (1 / 2 ^ 20 +
      ((∑ i : Index, AtSetup.matrixSuccess registry program (budget n stream) fees s i) +
        AtSetup.game registry program (budget n stream) s (HasHit registry)))) := by
  have h := W24.HistoryLoss.failure_add_event n stream (experiment registry) program
    (fun setup _ => Reported registry setup) s (fun _ => disjoint registry s)
    limited (Fintype.card_fin _) rfl (stages registry s).le
  refine (AtSetup.first_loss registry program s).trans (h.trans ?_)
  exact add_le_add_right (add_le_add_right (add_le_add_right
    (add_le_add (AtSetup.matrix_total registry program (budget n stream) fees s).le
      (AtSetup.hit_le_game registry program (budget n stream) s)) _) _) _

theorem bounded_loss
    (limited : ∀ seed, (program s seed).QueryBound (W24.HistoryCost.queries n))
    (msis : ∀ i : Index, AtSetup.matrixSuccess registry program (budget n stream) fees s i ≤ 1 / 2 ^ 23)
    (lane : AtSetup.game registry program (budget n stream) s (HasHit registry) ≤ 1 / 2 ^ 19) :
    AtSetup.miss registry program s ≤ 79 / 2 ^ 23 := by
  have kernels := Finset.sum_le_sum (s := Finset.univ) fun i _ => msis i
  conv_rhs at kernels => rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, W24.occurrences]
  have h := joint_loss n stream registry program fees s limited
  norm_num at kernels
  linarith only [h, kernels, lane]

def ceiling (n : ℕ) : ℝ :=
  1 / 2 ^ 200 + n * (79 / 2 ^ 23) + 2 / 2 ^ 20 + 3 / 2 ^ 13

theorem ceiling_mono : Monotone ceiling := by
  intro m n le
  unfold ceiling
  gcongr

theorem ceiling_eight : ceiling 8 = 1 / 2 ^ 200 + 465 / 2 ^ 20 := by
  norm_num [ceiling]

theorem margin : (1 : ℝ) / 2 ^ 200 + 64 * (79 / 2 ^ 23) + 2 / 2 ^ 20 + 3 / 2 ^ 13 <
    1 / 2 ^ 10 := by norm_num

theorem ceiling_lt (n : ℕ) (le : n ≤ 64) : ceiling n < 1 / 2 ^ 10 := by
  refine lt_of_le_of_lt (ceiling_mono le) ?_
  simpa only [ceiling, Nat.cast_ofNat] using margin

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.HistoryLoss.budget_time
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.HistoryLoss.solver_cost
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.HistoryLoss.joint_loss
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.HistoryLoss.bounded_loss
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.HistoryLoss.ceiling_mono
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.HistoryLoss.ceiling_eight
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.HistoryLoss.margin
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.HistoryLoss.ceiling_lt

end
end ProtogaLattice.Akita.Fresh24.Starstream.HistoryLoss
