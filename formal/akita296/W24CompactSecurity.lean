import W24CompactRows
import W24Support
import W24Work
import W24ProfileFixture

/-! Akita Theorem 10.45 for the DR-034 Small schedule with DR-035 compact lanes.
The four games consume only the returned packet. The private retry tape
appears in the recovery experiment and is absent from false acceptance. -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.Fresh24.Compact
open ProtogaLattice.Exec
open ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate (WholeRunClaims)
open Starstream (Packet Tests HasHit Program Budget Limited MissExecution
  probability falseAcceptance matrixSuccess game Accept Success)
open W24 (Index)
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

def Statement.small (c : WholeRunClaims) (shape : Profile.Fixture.RegisteredShape c)
    (input : IVC.CompactLane.Direct.ThreeRun.Input c) : Statement :=
  ⟨⟨c, Profile.Fixture.size shape⟩, input⟩

variable {Id Seed : Type} (registry : Id → Statement)

def lane (p : Packet registry) : Prop := LaneWin (registry p.1).registered p.2
def state (p : Packet registry) : Prop := StateWin (registry p.1).registered p.2
def chain (p : Packet registry) : Prop := ChainWin (registry p.1).registered p.2
def eta (p : Packet registry) : Prop := RoundWin (registry p.1).registered p.2

theorem primitive_cases (p : Packet registry) (hit : HasHit registry p) :
    lane registry p ∨ state registry p ∨ chain registry p ∨ eta registry p := by
  obtain ⟨_, _, _, h⟩ := hit
  exact h

def tests : Tests registry where
  lane := lane registry
  state := state registry
  chain := chain registry
  eta := eta registry
  cover := primitive_cases registry

variable (program : Program Id Seed) [Finite Id] [Fintype Seed] [Nonempty Seed]
  (prices : Budget) (fees : W24.SolverFees)

theorem ten_bit (limited : Limited program prices.queries)
    (msis : ∀ i : Index, matrixSuccess registry program prices fees i ≤ 1 / 2 ^ 18)
    (laneHash : game registry program prices (lane registry) ≤ 1 / 2 ^ 13)
    (stateHash : game registry program prices (state registry) ≤ 1 / 2 ^ 13)
    (chainHash : game registry program prices (chain registry) ≤ 1 / 2 ^ 13)
    (round : game registry program prices (eta registry) ≤ 1 / 2 ^ 13) :
    falseAcceptance registry program ≤ probability (MissExecution registry program) ∧
    probability (MissExecution registry program) ≤ 189 / 2 ^ 18 ∧
    falseAcceptance registry program < 1 / 2 ^ 10 :=
  Starstream.close_ten _ _ (Starstream.false_le_execution registry program)
    (Starstream.bounded_loss registry (tests registry) program prices fees
      limited msis laneHash stateHash chainHash round)

theorem success_branch (limited : Limited program prices.queries)
    (msis : ∀ i : Index, matrixSuccess registry program prices fees i ≤ 1 / 2 ^ 18)
    (laneHash : game registry program prices (lane registry) ≤ 1 / 2 ^ 13)
    (stateHash : game registry program prices (state registry) ≤ 1 / 2 ^ 13)
    (chainHash : game registry program prices (chain registry) ≤ 1 / 2 ^ 13)
    (round : game registry program prices (eta registry) ≤ 1 / 2 ^ 13) :
    probability (Accept registry program) - 189 / 2 ^ 18 ≤ probability (Success registry program) :=
  Starstream.recovered_mass registry program
    (ten_bit registry program prices fees limited msis laneHash stateHash chainHash round).2.1

open Starstream.Work (budget time)

private theorem costs_and_mass {x y z t : ℝ} {report solver : Prop}
    (loss : x ≤ y ∧ y ≤ 189 / 2 ^ 18 ∧ x < 1 / 2 ^ 10)
    (mass : y ≤ 189 / 2 ^ 18 → z - 189 / 2 ^ 18 ≤ t)
    (r : report) (s : solver) :
    x < 1 / 2 ^ 10 ∧ z - 189 / 2 ^ 18 ≤ t ∧ report ∧ solver :=
  ⟨loss.2.2, mass loss.2.1, r, s⟩

theorem work_factor (stream : W24.Lazy.StreamFees)
    (work : Starstream.Work.Registration program)
    (msis : ∀ i : Index, matrixSuccess registry program (budget stream) fees i ≤ 1 / 2 ^ 18)
    (laneHash : game registry program (budget stream) (lane registry) ≤ 1 / 2 ^ 13)
    (stateHash : game registry program (budget stream) (state registry) ≤ 1 / 2 ^ 13)
    (chainHash : game registry program (budget stream) (chain registry) ≤ 1 / 2 ^ 13)
    (round : game registry program (budget stream) (eta registry) ≤ 1 / 2 ^ 13) :
    falseAcceptance registry program < 1 / 2 ^ 10 ∧
    probability (Accept registry program) - 189 / 2 ^ 18 ≤ probability (Success registry program) ∧
    (∀ s coins, (Starstream.reporter registry program (budget stream) s coins).cost ≤ time stream) ∧
    ∀ i matrix coins, (Starstream.solver registry program (budget stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + time stream) := by
  refine costs_and_mass
    (ten_bit registry program (budget stream) fees work.limited msis laneHash stateHash chainHash round)
    (Starstream.recovered_mass registry program) ?_ ?_
  · intro s coins
    exact (Starstream.reporter_cost registry program (budget stream) s coins).trans
      (Starstream.Work.budget_time stream).le
  · intro i matrix coins
    exact Starstream.Work.solver_cost (program := program) stream
      (Starstream.experiment registry) fees i matrix coins

#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.primitive_cases
#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.ten_bit
#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.success_branch
#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.work_factor

end
end ProtogaLattice.Akita.Fresh24.Compact
