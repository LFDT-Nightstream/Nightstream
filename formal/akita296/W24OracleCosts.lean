import W24OracleSecurity

/-! DR-034 Small. The original adversary, stopped reporter, and the 39
Akita Theorem 10.45 reductions use the same declared prices. -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000
namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal

open ProtogaLattice.Exec
open Starstream.AtSetup (matrixSuccess game)
open Starstream.Work (budget time)
open W24 (SetupVector Index)
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {Id Seed : Type}

private theorem query_count {A B : Type} {V : A → Type}
    {p : Adaptive.Run A V B} {n : ℕ} (h : p.Bound n) (fs : Adaptive.Table V) :
    (p.queries fs).length ≤ n := by
  induction h with
  | done => exact Nat.zero_le _
  | query k _ _ _ ih => exact Nat.succ_le_succ (ih (fs k))

theorem Metered.charged {extra limit : ℕ} (a : Metered Id Seed extra limit) (s : SetupVector)
    (seed : Seed) (fs : Source Id) :
    let l := a.ledger s seed
    l.preparation + l.retainedInput + l.advice + ((a.run s seed).queries fs).length +
      l.onlineOther < limit + 1 + extra := by
  have worst := a.worst s seed
  have bound := query_count (a.bound s seed) fs
  unfold Starstream.Work.Ledger.W at worst
  dsimp only
  omega

theorem charged (a : Adversary Id Seed) (s : SetupVector) (seed : Seed) (fs : Source Id) :
    let l := a.ledger s seed
    l.preparation + l.retainedInput + l.advice + ((a.run s seed).queries fs).length +
      l.onlineOther < 2 ^ 10 :=
  a.charged s seed fs

def SoundAt (s : SetupVector) : Prop :=
  ∀ {Id Seed : Type} [Finite Id] [Fintype Seed] [Nonempty Seed]
    (cfg : Protocol Id) (a : Adversary Id Seed)
    (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees),
    let prover := program (compiled a)
    (∀ i : Index, matrixSuccess cfg.registry prover (budget stream) fees s i ≤ 1 / 2 ^ 18) →
    game cfg.registry prover (budget stream) s (Compact.lane cfg.registry) ≤ 1 / 2 ^ 13 →
    game cfg.registry prover (budget stream) s (Compact.state cfg.registry) ≤ 1 / 2 ^ 13 →
    game cfg.registry prover (budget stream) s (Compact.chain cfg.registry) ≤ 1 / 2 ^ 13 →
    game cfg.registry prover (budget stream) s (Compact.eta cfg.registry) ≤ 1 / 2 ^ 13 →
    falseAcceptance cfg a s ≤ missedRecovery cfg a s ∧
    missedRecovery cfg a s ≤ 189 / 2 ^ 18 ∧
    falseAcceptance cfg a s < 1 / 2 ^ 10 ∧
    (∀ coins, (Starstream.reporter cfg.registry prover (budget stream) s coins).cost ≤ time stream) ∧
    ∀ i matrix coins, (Starstream.solver cfg.registry prover (budget stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + time stream)

theorem work_factor {s : SetupVector} (pin : Sealed.Pinned s) : SoundAt s := by
  intro Id Seed _ _ _ cfg a stream fees prover msis lane state chain eta
  have h := ten_bit cfg a s stream fees pin msis lane state chain eta
  refine ⟨h.1, h.2.1, h.2.2, ?_, ?_⟩
  · exact fun coins => (Starstream.reporter_cost cfg.registry prover
      (budget stream) s coins).trans (Starstream.Work.budget_time stream).le
  · exact Starstream.Work.solver_cost (program := prover) stream (Starstream.experiment cfg.registry) fees

theorem pinned_ten (certificate : SeedCommit.checkRegistry = true) :
    ∃ s, Sealed.Pinned s ∧ SoundAt s := by
  obtain ⟨s, pin⟩ := Sealed.pin_exists certificate
  exact ⟨s, pin, work_factor pin⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Metered.charged
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.charged
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.work_factor
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.pinned_ten

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal
