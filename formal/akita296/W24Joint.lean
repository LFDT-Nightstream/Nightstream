import W24Projection
import W24Budget
import W24ReportEvent

/-! Akita Theorem 10.45 and DR-034. One stopped computation supplies either
a binding break or the hash inputs of the three recovered memory statements. -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1600000

namespace ProtogaLattice.Akita.Fresh24.Starstream
open ProtogaLattice.Exec
open W24 (SetupVector Index)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {Id Seed : Type} {A : Type} [Registration A] [Execution A] (registry : Id → A) (program : Program Id Seed)
  (prices : Budget) (fees : W24.SolverFees)

def MissExecution (s : SetupVector) (sample : Randomness Id Seed) : Prop :=
  Accepted registry s (original registry s (program s sample.1) sample.2.1) ∧
    ¬ ExecutionRecovered registry s (program s sample.1) sample.2

def reporter :=
  W24.Priced.action (Output := fun _ => Packet registry) prices.queries prices.work (experiment registry) program
    (fun s _ => project registry s)

theorem reporter_cost (s : SetupVector) (coins : W24.Raw.Coins Seed) :
    (reporter registry program prices s coins).cost ≤ prices.time :=
  (W24.Priced.action_within (Output := fun _ => Packet registry) prices.queries prices.work (experiment registry)
    program (fun t _ => project registry t) s coins).2

variable [Fintype Seed]

def game (win : Packet registry → Prop) : ℝ :=
  𝔼 s : SetupVector, 𝔼 coins : W24.Raw.Coins Seed,
    if ∃ z, (reporter registry program prices s coins).runFor prices.time = some (some z) ∧ win z
      then (1 : ℝ) else 0

theorem hit_le_game :
    W24.Priced.rawChance prices.queries prices.work (experiment registry) program (fun s _ => Reported registry s) ≤
      game registry program prices (HasHit registry) :=
  W24.Priced.rawChance_le_action (Output := fun _ => Packet registry) prices.queries prices.work
    (experiment registry) program (fun s _ => Reported registry s)
    (fun s _ => project registry s) (fun _ _ => HasHit registry) (fun _ _ _ => id)

theorem indicator_union {a b c : Prop} [Decidable a] [Decidable b] [Decidable c]
    (included : a → b ∨ c) :
    (if a then (1 : ℝ) else 0) ≤ (if b then 1 else 0) + (if c then 1 else 0) := by
  split_ifs <;> norm_num
  exact (included (by assumption)).elim (by assumption) (by assumption)

variable [Finite Id] [Nonempty Seed]

omit [Nonempty Seed] in
theorem first_loss :
    probability (MissExecution registry program) ≤ W24.failure (experiment registry) program (2 ^ 47) +
      W24.Raw.chance (experiment registry) program (fun s _ => Reported registry s) := by
  unfold probability W24.failure W24.Raw.chance
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun s _ => ?_
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun sample _ => indicator_union fun bad => ?_
  exact classification registry s (program s sample.1) sample.2 bad.1 bad.2

theorem joint_loss (limited : Limited program prices.queries) :
    probability (MissExecution registry program) ≤ 1 / 2 ^ 17 + (1 / 2 ^ 14 + (1 / 2 ^ 16 +
      ((∑ i : Index, matrixSuccess registry program prices fees i) +
        game registry program prices (HasHit registry)))) := by
  have h := W24.Priced.failure_add_event prices.queries prices.work (experiment registry) program
    (fun s _ => Reported registry s) (fun s _ => disjoint registry s) prices.upper limited
    (Fintype.card_fin _) rfl (fun s => (stages registry s).le) Moments.filtered64 Moments.filtered128
  refine (first_loss registry program).trans (h.trans ?_)
  refine add_le_add (numerical_checkpoint prices) (add_le_add le_rfl (add_le_add le_rfl ?_))
  refine add_le_add ?_ (hit_le_game registry program prices)
  exact Finset.sum_le_sum fun i _ => (matrix_exact registry program prices fees i).ge

theorem with_msis (limited : Limited program prices.queries)
    (msis : ∀ i : Index, matrixSuccess registry program prices fees i ≤ 1 / 2 ^ 18) :
    probability (MissExecution registry program) ≤ 61 / 2 ^ 18 +
      game registry program prices (HasHit registry) := by
  refine (joint_loss registry program prices fees limited).trans ?_
  have bound := Finset.sum_le_sum (s := Finset.univ) (fun i _ => msis i)
  have n : Fintype.card Index = 39 := (Fintype.card_fin _).trans W24.occurrences
  rw [Finset.sum_const, Finset.card_univ, n] at bound
  norm_num at bound
  linarith only [bound]

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.indicator_union
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.reporter_cost
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.hit_le_game
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.first_loss
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.joint_loss
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.with_msis

end
end ProtogaLattice.Akita.Fresh24.Starstream
