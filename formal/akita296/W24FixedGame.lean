import W24FixedSolver
import W24FixedEvent

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1250000

namespace ProtogaLattice.Akita.Fresh24.Starstream.AtSetup

open ProtogaLattice.Exec
open W24 (SetupVector Index)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section
variable {Id Seed A : Type} [Registration A] [Execution A] (registry : Id → A)
  (program : Program Id Seed) (prices : Budget) (fees : W24.SolverFees)
  (s : SetupVector) [Fintype Seed]

def game (win : Packet registry → Prop) : ℝ :=
  𝔼 coins : W24.Raw.Coins Seed,
    if ∃ z, (reporter registry program prices s coins).runFor prices.time = some (some z) ∧ win z
    then (1 : ℝ) else 0

theorem game_average (win : Packet registry → Prop) :
    (𝔼 setup, game registry program prices setup win) = Starstream.game registry program prices win :=
  rfl

theorem hit_le_game :
    W24.Fixed.rawChance prices.queries prices.work (experiment registry) program
      (fun setup _ => Reported registry setup) s ≤ game registry program prices s (HasHit registry) :=
  W24.Fixed.rawChance_le_action (Output := fun _ => Packet registry) prices.queries prices.work
    (experiment registry) program (fun setup _ => Reported registry setup)
    (fun setup _ => project registry setup) s (fun _ _ => HasHit registry) (fun _ _ => id)

theorem report_games (t : Tests registry) :
    game registry program prices s (HasHit registry) ≤
      game registry program prices s t.lane + game registry program prices s t.state +
      game registry program prices s t.chain + game registry program prices s t.eta := by
  unfold game
  simp only [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun coins _ => ?_
  exact union_four (t.reports ((reporter registry program prices s coins).runFor prices.time))

variable [Finite Id]

def miss : ℝ :=
  𝔼 sample : Randomness Id Seed, if MissExecution registry program s sample then (1 : ℝ) else 0

theorem miss_average :
    (𝔼 setup, miss registry program setup) = probability (MissExecution registry program) := rfl

theorem first_loss :
    miss registry program s ≤ W24.Fixed.failure (experiment registry) program s +
      W24.Fixed.chance (experiment registry) program (fun setup _ => Reported registry setup) s := by
  unfold miss W24.Fixed.failure W24.Fixed.chance
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun sample _ => indicator_union fun bad => ?_
  exact classification registry s (program s sample.1) sample.2 bad.1 bad.2

def falseAcceptance : ℝ :=
  𝔼 seed : Seed, 𝔼 table : Oracle Id,
    if FalseExecution registry program s seed table then (1 : ℝ) else 0

theorem false_le_miss : falseAcceptance registry program s ≤ miss registry program s := by
  have marginal : falseAcceptance registry program s = 𝔼 sample : Randomness Id Seed,
      if FalseExecution registry program s sample.1 sample.2.1 then (1 : ℝ) else 0 :=
    lift_probability (fun seed table => if FalseExecution registry program s seed table then 1 else 0)
  rw [marginal]
  refine Finset.expect_le_expect fun sample _ => ?_
  split
  · rename_i bad
    have h : MissExecution registry program s sample :=
      ⟨bad.1, fun ok => bad.2 (recovered_true registry s ok)⟩
    exact (ite_eq_left h).symm.le
  · split <;> norm_num

variable [Nonempty Seed]

theorem joint_loss (limited : ∀ seed, (program s seed).QueryBound prices.queries) :
    miss registry program s ≤ 1 / 2 ^ 17 + (1 / 2 ^ 14 + (1 / 2 ^ 16 +
      ((∑ i : Index, matrixSuccess registry program prices fees s i) +
        game registry program prices s (HasHit registry)))) := by
  have h := W24.Fixed.failure_add_event prices.queries prices.work (experiment registry) program
    (fun setup _ => Reported registry setup) s (fun _ => disjoint registry s) prices.upper
    limited (Fintype.card_fin _) rfl (stages registry s).le Moments.filtered64 Moments.filtered128
  refine (first_loss registry program s).trans (h.trans ?_)
  refine add_le_add (numerical_checkpoint prices) (add_le_add le_rfl (add_le_add le_rfl ?_))
  exact add_le_add (matrix_total registry program prices fees s).le
    (hit_le_game registry program prices s)

theorem bounded_loss (t : Tests registry)
    (limited : ∀ seed, (program s seed).QueryBound prices.queries)
    (msis : ∀ i : Index, matrixSuccess registry program prices fees s i ≤ 1 / 2 ^ 18)
    (lane : game registry program prices s t.lane ≤ 1 / 2 ^ 13)
    (state : game registry program prices s t.state ≤ 1 / 2 ^ 13)
    (chain : game registry program prices s t.chain ≤ 1 / 2 ^ 13)
    (eta : game registry program prices s t.eta ≤ 1 / 2 ^ 13) :
    miss registry program s ≤ 189 / 2 ^ 18 := by
  have kernels := Finset.sum_le_sum (s := Finset.univ) fun i _ => msis i
  have hashes := (report_games registry program prices s t).trans
    (add_le_add (add_le_add (add_le_add lane state) chain) eta)
  refine (joint_loss registry program prices fees s limited).trans ?_
  refine (add_le_add (le_refl ((1 : ℝ) / 2 ^ 17))
    (add_le_add (le_refl ((1 : ℝ) / 2 ^ 14))
      (add_le_add (le_refl ((1 : ℝ) / 2 ^ 16)) (add_le_add kernels hashes)))).trans ?_
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, W24.occurrences]
  norm_num

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.AtSetup.game_average
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.AtSetup.hit_le_game
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.AtSetup.report_games
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.AtSetup.miss_average
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.AtSetup.first_loss
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.AtSetup.false_le_miss
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.AtSetup.joint_loss
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.AtSetup.bounded_loss

end
end ProtogaLattice.Akita.Fresh24.Starstream.AtSetup
