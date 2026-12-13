import W24OracleCosts

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal

open Starstream.AtSetup (matrixSuccess game)
open W24 (SetupVector Index)
attribute [local instance low] Classical.propDecidable

noncomputable section

variable (stream : W24.Lazy.StreamFees)

def extended : Starstream.Budget := ⟨1591, by decide, stream⟩

theorem extendedCap :
    W24.Priced.cap (extended stream).queries = 3292802590368551094321152 ∧
    W24.Priced.cap (extended stream).queries < 2 ^ 82 := by
  change W24.Priced.cap 1591 = _ ∧ W24.Priced.cap 1591 < _
  decide

def extendedTime : ℕ :=
  stream.setup + 1 + ((stream.request + 1) * 3292802590368551094321152 + (stream.output + 1))

theorem extended_time : (extended stream).time = extendedTime stream := by
  unfold Starstream.Budget.time W24.Priced.time extendedTime
  rw [(extendedCap stream).1]
  rfl

variable {Id Seed : Type}

theorem extended_sampler (cfg : Protocol Id) (a : Metered Id Seed 568) (s : SetupVector)
    (seed : Seed × Source Id) :
    (W24.Priced.query (extended stream).queries (Starstream.experiment cfg.registry)
      (program (compiled a)) s seed).QueryBound 3292802590368551094321152 := by
  rw [← (extendedCap stream).1]
  exact W24.Lazy.limit_bound _ _

variable [Finite Id] [Fintype Seed] [Nonempty Seed]

theorem extended_ten (cfg : Protocol Id) (a : Metered Id Seed 568) (s : SetupVector)
    (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees) (pin : Sealed.Pinned s)
    (msis : ∀ i : Index, matrixSuccess cfg.registry (program (compiled a)) (extended stream) fees s i ≤
      1 / 2 ^ 18)
    (lane : game cfg.registry (program (compiled a)) (extended stream) s (Compact.lane cfg.registry) ≤
      1 / 2 ^ 13)
    (state : game cfg.registry (program (compiled a)) (extended stream) s (Compact.state cfg.registry) ≤
      1 / 2 ^ 13)
    (chain : game cfg.registry (program (compiled a)) (extended stream) s (Compact.chain cfg.registry) ≤
      1 / 2 ^ 13)
    (eta : game cfg.registry (program (compiled a)) (extended stream) s (Compact.eta cfg.registry) ≤
      1 / 2 ^ 13) :
    falseAcceptance cfg a s ≤ missedRecovery cfg a s ∧
    missedRecovery cfg a s ≤ 189 / 2 ^ 18 ∧
    falseAcceptance cfg a s < 1 / 2 ^ 10 ∧
    (∀ coins, (Starstream.reporter cfg.registry (program (compiled a)) (extended stream) s coins).cost ≤
      extendedTime stream) ∧
    ∀ i matrix coins, (Starstream.solver cfg.registry (program (compiled a)) (extended stream) fees i
      matrix coins).cost ≤ fees.embed i + 1 + (fees.report i + 1 + extendedTime stream) := by
  have loss := Starstream.AtSetup.bounded_loss cfg.registry (program (compiled a))
    (extended stream) fees s (Compact.tests cfg.registry) (a.limited s) msis lane state chain eta
  have missed := (miss_le_sealed cfg a s pin).trans
    ((Sealed.recovery_le_execution cfg.registry (compiled a) s).trans loss)
  have ten := Starstream.close_ten _ _ (false_le_miss cfg a s pin) missed
  refine ⟨ten.1, ten.2.1, ten.2.2, ?_, ?_⟩
  · exact fun coins => (Starstream.reporter_cost cfg.registry (program (compiled a))
      (extended stream) s coins).trans (extended_time stream).le
  · rw [← extended_time]
    exact Starstream.solver_cost cfg.registry (program (compiled a)) (extended stream) fees

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.extendedCap
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.extended_time
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.extended_sampler
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.extended_ten

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal
