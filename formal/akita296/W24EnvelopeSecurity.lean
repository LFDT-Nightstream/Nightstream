import W24EnvelopeReduction

/-! Conditional ten-bit soundness for the disclosed-terminal W24 experiment.
Akita Theorem 10.45. All probabilities use the original submission. -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1800000
namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw

open ProtogaLattice.Exec
open NightstreamFPrime.Spec.Checkpoint (expect_pair)
open Starstream (Oracle Randomness)
open Starstream.AtSetup (matrixSuccess game)
open W24 (SetupVector Index)
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

noncomputable section
variable {Id Seed : Type} [Finite Id] [Fintype Seed]
  (cfg : Protocol Id) (a : Producer Id Seed) (s : SetupVector)

def falseAcceptance : ℝ :=
  𝔼 seed : Seed, 𝔼 fs : Source Id, if Wrong cfg ((a.run s seed).run fs) fs then (1 : ℝ) else 0

def missedRecovery : ℝ :=
  𝔼 sample : Randomness Id (Seed × Source Id), if Miss cfg a s sample then (1 : ℝ) else 0

theorem marginal :
    falseAcceptance cfg a s =
      𝔼 sample : Randomness Id (Seed × Source Id),
        if Wrong cfg (original a s sample) (feed sample.1.2 sample.2.1) then (1 : ℝ) else 0 := by
  unfold original
  refine Eq.trans ?_ (Starstream.lift_probability (fun (seed : Seed × Source Id) (table : Oracle Id) =>
    if Wrong cfg ((a.run s seed.1).run (feed seed.2 table)) (feed seed.2 table) then 1 else 0))
  unfold falseAcceptance
  rw [expect_pair]
  refine Finset.expect_congr rfl fun seed _ => ?_
  exact (Adaptive.Run.law emit (fun key => Draw.fibres (draw key))
    (fun fs => if Wrong cfg ((a.run s seed).run fs) fs then (1 : ℝ) else 0)).symm

theorem false_le_miss : falseAcceptance cfg a s ≤ missedRecovery cfg a s := by
  rw [marginal]
  refine Finset.expect_le_expect fun sample _ => ?_
  split
  · rename_i bad
    exact (ite_eq_left (false_misses cfg a s sample bad)).symm.le
  · split <;> norm_num

theorem miss_le_ideal (pin : Sealed.Pinned s) :
    missedRecovery cfg a s ≤ Ideal.missedRecovery cfg (attach cfg a) s := by
  refine Finset.expect_le_expect fun sample _ => ?_
  split
  · rename_i bad
    exact (ite_eq_left (miss_ideal cfg a s sample pin bad)).symm.le
  · split <;> norm_num

def reduction := program (compiled (attach cfg a))

variable [Nonempty Seed] (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees)

theorem ten_bit (pin : Sealed.Pinned s)
    (msis : ∀ i : Index, matrixSuccess cfg.registry (reduction cfg a) (extended stream) fees s i ≤ 1 / 2 ^ 18)
    (lane : game cfg.registry (reduction cfg a) (extended stream) s (Compact.lane cfg.registry) ≤ 1 / 2 ^ 13)
    (state : game cfg.registry (reduction cfg a) (extended stream) s (Compact.state cfg.registry) ≤ 1 / 2 ^ 13)
    (chain : game cfg.registry (reduction cfg a) (extended stream) s (Compact.chain cfg.registry) ≤ 1 / 2 ^ 13)
    (eta : game cfg.registry (reduction cfg a) (extended stream) s (Compact.eta cfg.registry) ≤ 1 / 2 ^ 13) :
    falseAcceptance cfg a s ≤ missedRecovery cfg a s ∧
    missedRecovery cfg a s ≤ 189 / 2 ^ 18 ∧
    falseAcceptance cfg a s < 1 / 2 ^ 10 ∧
    (∀ coins, (Starstream.reporter cfg.registry (reduction cfg a) (extended stream) s coins).cost ≤
      extendedTime stream) ∧
    ∀ i matrix coins, (Starstream.solver cfg.registry (reduction cfg a) (extended stream) fees i
      matrix coins).cost ≤ fees.embed i + 1 + (fees.report i + 1 + extendedTime stream) := by
  have h := extended_ten cfg (attach cfg a) s stream fees pin msis lane state chain eta
  have ten := Starstream.close_ten _ _ (false_le_miss cfg a s) ((miss_le_ideal cfg a s pin).trans h.2.1)
  exact ⟨ten.1, ten.2.1, ten.2.2, h.2.2.2⟩

def SoundAt (s : SetupVector) : Prop :=
  ∀ {Id Seed : Type} [Finite Id] [Fintype Seed] [Nonempty Seed]
    (cfg : Protocol Id) (a : Producer Id Seed)
    (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees),
    let prover := reduction cfg a
    (∀ i : Index, matrixSuccess cfg.registry prover (extended stream) fees s i ≤ 1 / 2 ^ 18) →
    game cfg.registry prover (extended stream) s (Compact.lane cfg.registry) ≤ 1 / 2 ^ 13 →
    game cfg.registry prover (extended stream) s (Compact.state cfg.registry) ≤ 1 / 2 ^ 13 →
    game cfg.registry prover (extended stream) s (Compact.chain cfg.registry) ≤ 1 / 2 ^ 13 →
    game cfg.registry prover (extended stream) s (Compact.eta cfg.registry) ≤ 1 / 2 ^ 13 →
    falseAcceptance cfg a s ≤ missedRecovery cfg a s ∧
    missedRecovery cfg a s ≤ 189 / 2 ^ 18 ∧
    falseAcceptance cfg a s < 1 / 2 ^ 10 ∧
    (∀ coins, (Starstream.reporter cfg.registry prover (extended stream) s coins).cost ≤ extendedTime stream) ∧
    ∀ i matrix coins, (Starstream.solver cfg.registry prover (extended stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + extendedTime stream)

theorem work_factor {s : SetupVector} (pin : Sealed.Pinned s) : SoundAt s := by
  intro Id Seed _ _ _ cfg a stream fees prover msis lane state chain eta
  exact ten_bit cfg a s stream fees pin msis lane state chain eta

theorem pinned_ten (certificate : SeedCommit.checkRegistry = true) :
    ∃ s, Sealed.Pinned s ∧ SoundAt s := by
  obtain ⟨s, pin⟩ := Sealed.pin_exists certificate
  exact ⟨s, pin, work_factor pin⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.work_factor
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.pinned_ten
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.marginal
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.false_le_miss
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.miss_le_ideal
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.ten_bit

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw
