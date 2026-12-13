import W24LinkedRecovery
import W24LinkedDistribution
import W24OracleExtension

/-! DR-034. Akita Theorem 10.45 and Lemma 10.47 for two linked
WASM pairs and one interleaving execution in a single kind-17 proof. -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 1800000
namespace ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier

open NightstreamFPrime.Spec.Compression.Akita
open Factored.Small.Ideal
open Factored.Small.Ideal.Short (Hash)
open ProtogaLattice.Exec
open Starstream.AtSetup (matrixSuccess game)
open W24 (SetupVector Index)
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

noncomputable section
variable {Id Seed : Type} [Finite Id] [Fintype Seed]

variable (cfg : Protocol Id) (a : Producer Id Seed) (s : SetupVector)

def falseAcceptance : ℝ :=
  𝔼 seed : Seed, 𝔼 hash : Hash, 𝔼 fs : Oracle Id,
    if Bad cfg ((run cfg a s seed).eval fs hash) then (1 : ℝ) else 0

theorem marginal :
    falseAcceptance cfg a s =
      𝔼 c : Coins Id Seed, 𝔼 fs : Paired.Tape Id,
        if Bad cfg (trial cfg a s c fs) then (1 : ℝ) else 0 := by
  refine recorded_law (run cfg a s) (fun seed hash fs =>
    if Bad cfg ((run cfg a s seed).eval fs hash) then (1 : ℝ) else 0) ?_
  intro seed hash fs other same
  rw [Digest.Run.eval_congr same]

variable [Nonempty Id]

def missedRecovery : ℝ :=
  𝔼 sample : Sample Id Seed, if Miss cfg a s sample then (1 : ℝ) else 0

theorem false_le_miss : falseAcceptance cfg a s ≤ missedRecovery cfg a s := by
  have real := (marginal cfg a s).trans
    (lift (fun c fs => if Bad cfg (trial cfg a s c fs) then (1 : ℝ) else 0))
  rw [real]
  refine Finset.expect_le_expect fun sample _ => ?_
  split
  · rename_i bad
    exact (ite_eq_left (false_misses cfg a s sample bad)).symm.le
  · split <;> norm_num

theorem miss_le_execution (pin : Factored.Small.Sealed.Pinned s) :
    missedRecovery cfg a s ≤ 1 / 2 ^ 200 +
      Starstream.AtSetup.miss cfg.registry (reduction cfg a) s := by
  have digest :
      (𝔼 sample : Sample Id Seed,
        if Unclean cfg a s sample.1.1 (Paired.feed sample.1.2 sample.2.1) then (1 : ℝ) else 0) ≤ 1 / 2 ^ 200 := by
    rw [← lift (fun c fs => if Unclean cfg a s c fs then (1 : ℝ) else 0)]
    refine le_trans ?_ (unclean_bound (run cfg a s)
      (fun seed => check_bound cfg (a.limit s seed)))
    refine le_of_eq (Finset.expect_congr rfl fun c _ => Finset.expect_congr rfl fun fs _ => ?_)
    exact if_congr Iff.rfl rfl rfl
  refine le_trans ?_ (add_le_add_left digest _)
  unfold Starstream.AtSetup.miss
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun sample _ => ?_
  by_cases bad : Unclean cfg a s sample.1.1 (Paired.feed sample.1.2 sample.2.1)
  · rw [ite_eq_left bad]
    split <;> split <;> norm_num
  · rw [ite_eq_right bad, zero_add]
    split
    · rename_i h
      exact (ite_eq_left (miss_execution cfg a s sample pin h bad)).symm.le
    · split <;> norm_num

variable [Nonempty Seed] (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees)

theorem ten_bit (pin : Factored.Small.Sealed.Pinned s)
    (msis : ∀ i : Index, matrixSuccess cfg.registry (reduction cfg a) (extended stream) fees s i ≤ 1 / 2 ^ 18)
    (lane : game cfg.registry (reduction cfg a) (extended stream) s (Pieces.V2.lane cfg.registry) ≤ 1 / 2 ^ 13)
    (state : game cfg.registry (reduction cfg a) (extended stream) s (Pieces.V2.state cfg.registry) ≤ 1 / 2 ^ 13)
    (chain : game cfg.registry (reduction cfg a) (extended stream) s (Pieces.V2.chain cfg.registry) ≤ 1 / 2 ^ 13)
    (eta : game cfg.registry (reduction cfg a) (extended stream) s (Pieces.V2.eta cfg.registry) ≤ 1 / 2 ^ 13) :
    falseAcceptance cfg a s ≤ missedRecovery cfg a s ∧
    missedRecovery cfg a s ≤ 1 / 2 ^ 200 + 189 / 2 ^ 18 ∧
    falseAcceptance cfg a s < 1 / 2 ^ 10 ∧
    (∀ coins, (Starstream.reporter cfg.registry (reduction cfg a) (extended stream) s coins).cost ≤
      extendedTime stream) ∧
    ∀ i matrix coins, (Starstream.solver cfg.registry (reduction cfg a) (extended stream) fees i
      matrix coins).cost ≤ fees.embed i + 1 + (fees.report i + 1 + extendedTime stream) := by
  have loss := Starstream.AtSetup.bounded_loss cfg.registry (reduction cfg a)
    (extended stream) fees s (Pieces.V2.tests cfg.registry) (limited cfg a s) msis lane state chain eta
  have proof := (miss_le_execution cfg a s pin).trans (add_le_add_right loss _)
  have cover := false_le_miss cfg a s
  refine ⟨cover, proof, lt_of_le_of_lt (cover.trans proof) (by norm_num), ?_, ?_⟩
  · exact fun coins => (Starstream.reporter_cost cfg.registry (reduction cfg a)
      (extended stream) s coins).trans (extended_time stream).le
  · rw [← extended_time]
    exact Starstream.solver_cost cfg.registry (reduction cfg a) (extended stream) fees

def SoundAt (s : SetupVector) : Prop :=
  ∀ {Id Seed : Type} [Finite Id] [Nonempty Id] [Fintype Seed] [Nonempty Seed]
    (cfg : Protocol Id) (a : Producer Id Seed)
    (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees),
    let prover := reduction cfg a
    (∀ i : Index, matrixSuccess cfg.registry prover (extended stream) fees s i ≤ 1 / 2 ^ 18) →
    game cfg.registry prover (extended stream) s (Pieces.V2.lane cfg.registry) ≤ 1 / 2 ^ 13 →
    game cfg.registry prover (extended stream) s (Pieces.V2.state cfg.registry) ≤ 1 / 2 ^ 13 →
    game cfg.registry prover (extended stream) s (Pieces.V2.chain cfg.registry) ≤ 1 / 2 ^ 13 →
    game cfg.registry prover (extended stream) s (Pieces.V2.eta cfg.registry) ≤ 1 / 2 ^ 13 →
    falseAcceptance cfg a s ≤ missedRecovery cfg a s ∧
    missedRecovery cfg a s ≤ 1 / 2 ^ 200 + 189 / 2 ^ 18 ∧
    falseAcceptance cfg a s < 1 / 2 ^ 10 ∧
    (∀ coins, (Starstream.reporter cfg.registry prover (extended stream) s coins).cost ≤ extendedTime stream) ∧
    ∀ i matrix coins, (Starstream.solver cfg.registry prover (extended stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + extendedTime stream)

theorem work_factor {s : SetupVector} (pin : Factored.Small.Sealed.Pinned s) : SoundAt s := by
  intro Id Seed _ _ _ _ cfg a stream fees prover msis lane state chain eta
  exact ten_bit cfg a s stream fees pin msis lane state chain eta

theorem pinned_ten (certificate : SeedCommit.checkRegistry = true) :
    ∃ s, Factored.Small.Sealed.Pinned s ∧ SoundAt s := by
  obtain ⟨s, pin⟩ := Factored.Small.Sealed.pin_exists certificate
  exact ⟨s, pin, work_factor pin⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.marginal
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.false_le_miss
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.miss_le_execution
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.ten_bit
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.work_factor
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.pinned_ten
end
end ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier
