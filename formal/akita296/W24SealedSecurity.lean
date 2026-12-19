import W24SealedRecovery

/-! DR-034 Small with Akita Theorem 10.45. All matrix and reporter
probabilities are evaluated at the same setup as the sealed replay. -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1000000
namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Sealed

open ProtogaLattice.Exec
open Starstream.AtSetup (matrixSuccess game)
open Starstream.Work (budget time)
open W24 (SetupVector Index)
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

variable {Id Seed : Type} [Finite Id] [Fintype Seed] [Nonempty Seed]
  (registry : Id → Compact.Statement) (attack : Attack Id Seed) (s : SetupVector)
  (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees)

theorem ten_bit
    (work : Starstream.Work.Registration (program attack))
    (msis : ∀ i : Index, matrixSuccess registry (program attack) (budget stream) fees s i ≤ 1 / 2 ^ 18)
    (lane : game registry (program attack) (budget stream) s (Compact.lane registry) ≤ 1 / 2 ^ 13)
    (state : game registry (program attack) (budget stream) s (Compact.state registry) ≤ 1 / 2 ^ 13)
    (chain : game registry (program attack) (budget stream) s (Compact.chain registry) ≤ 1 / 2 ^ 13)
    (eta : game registry (program attack) (budget stream) s (Compact.eta registry) ≤ 1 / 2 ^ 13) :
    falseAcceptance registry attack s ≤ missedRecovery registry attack s ∧
    missedRecovery registry attack s ≤ 189 / 2 ^ 18 ∧
    falseAcceptance registry attack s < 1 / 2 ^ 10 :=
  Starstream.close_ten _ _ (false_le_recovery registry attack s)
    ((recovery_le_execution registry attack s).trans
      (Starstream.AtSetup.bounded_loss registry (program attack) (budget stream) fees s
        (Compact.tests registry) (work.limited s) msis lane state chain eta))

def SoundAt (setup : SetupVector) : Prop :=
  ∀ {Id Seed : Type} [Finite Id] [Fintype Seed] [Nonempty Seed]
    (registry : Id → Compact.Statement) (attack : Attack Id Seed)
    (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees),
    Starstream.Work.Registration (program attack) →
    (∀ i : Index, matrixSuccess registry (program attack) (budget stream) fees setup i ≤ 1 / 2 ^ 18) →
    game registry (program attack) (budget stream) setup (Compact.lane registry) ≤ 1 / 2 ^ 13 →
    game registry (program attack) (budget stream) setup (Compact.state registry) ≤ 1 / 2 ^ 13 →
    game registry (program attack) (budget stream) setup (Compact.chain registry) ≤ 1 / 2 ^ 13 →
    game registry (program attack) (budget stream) setup (Compact.eta registry) ≤ 1 / 2 ^ 13 →
    falseAcceptance registry attack setup ≤ missedRecovery registry attack setup ∧
    missedRecovery registry attack setup ≤ 189 / 2 ^ 18 ∧
    falseAcceptance registry attack setup < 1 / 2 ^ 10 ∧
    (∀ coins, (Starstream.reporter registry (program attack) (budget stream) setup coins).cost ≤
      time stream) ∧
    ∀ i matrix coins, (Starstream.solver registry (program attack) (budget stream) fees i
      matrix coins).cost ≤ fees.embed i + 1 + (fees.report i + 1 + time stream)

theorem work_factor (setup : SetupVector) : SoundAt setup := by
  intro Id Seed _ _ _ registry attack stream fees work msis lane state chain eta
  have h := ten_bit registry attack setup stream fees work msis lane state chain eta
  refine ⟨h.1, h.2.1, h.2.2, ?_, ?_⟩
  · exact fun coins => (Starstream.reporter_cost registry (program attack)
      (budget stream) setup coins).trans (Starstream.Work.budget_time stream).le
  · exact Starstream.Work.solver_cost (program := program attack) stream
      (Starstream.experiment registry) fees

theorem pinned_ten (certificate : SeedCommit.checkRegistry = true) :
    ∃ setup, Pinned setup ∧ SoundAt setup := by
  obtain ⟨setup, fixed⟩ := pin_exists certificate
  exact ⟨setup, fixed, work_factor setup⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Sealed.ten_bit
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Sealed.work_factor
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Sealed.pinned_ten

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Sealed
