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

abbrev submittedQueries : ℕ := 2 ^ 16 - 1

def extended : Starstream.Budget := ⟨submittedQueries + 568, by decide, stream⟩

open NightstreamFPrime.Spec.Compression.Akita.Replay in
theorem work_prices {zMax rice : ℕ} {plan : Array Run} {ops : Array Op}
    (scripted : script (layout24 zMax rice) plan = .ok ops) :
    ((ops.toList.flatMap Op.bits).map (fun g => 2 ^ g)).sum = 6856 := by
  rw [grindingMatchesTierWork scripted]
  decide +kernel

theorem query_room :
    75 + 9 * 6856 + 2 ≤ submittedQueries ∧
    (extended stream).queries = 66103 ∧ (extended stream).queries ≤ 2 ^ 21 := by
  exact ⟨by decide, rfl, (extended stream).upper⟩

theorem extendedCap :
    W24.Priced.cap (extended stream).queries = 4219544172187962375958298624 ∧
    W24.Priced.cap (extended stream).queries < 2 ^ 92 := by
  change W24.Priced.cap 66103 = _ ∧ W24.Priced.cap 66103 < _
  decide

def extendedTime : ℕ :=
  stream.setup + 1 + ((stream.request + 1) * 4219544172187962375958298624 + (stream.output + 1))

theorem extended_time : (extended stream).time = extendedTime stream := by
  unfold Starstream.Budget.time W24.Priced.time extendedTime
  rw [(extendedCap stream).1]
  rfl

variable {Id Seed : Type}

theorem extended_sampler (cfg : Protocol Id) (a : Metered Id Seed 568 submittedQueries) (s : SetupVector)
    (seed : Seed × Source Id) :
    (W24.Priced.query (extended stream).queries (Starstream.experiment cfg.registry)
      (program (compiled a)) s seed).QueryBound 4219544172187962375958298624 := by
  rw [← (extendedCap stream).1]
  exact W24.Lazy.limit_bound _ _

variable [Finite Id] [Fintype Seed] [Nonempty Seed]

theorem extended_ten (cfg : Protocol Id) (a : Metered Id Seed 568 submittedQueries) (s : SetupVector)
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

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.work_prices
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.query_room
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.extendedCap
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.extended_time
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.extended_sampler
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.extended_ten

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal
