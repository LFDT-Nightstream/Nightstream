import W24FixedGame
import W24SealedSubmission

/-! Akita Definitions 10.15–10.16 and Theorem 10.45. Private extraction
uses the prover tape that produced the original kind-17 byte string. -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Sealed

open ProtogaLattice.Exec
open Starstream (Transcript Oracle Coins Randomness)
open W24 (SetupVector)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section
variable {Id Seed : Type} (registry : Id → Compact.Statement) (attack : Attack Id Seed)
  (s : SetupVector)

def FalseReplay (seed : Seed) (table : Oracle Id) : Prop :=
  let sub := (attack s seed).run table
  let p := path registry s sub table
  Accepts registry s sub.raw p ∧ ¬ Compact.TrueStatement (selected registry p).registered

def Extracted (seed : Seed) (coins : Coins Id (2 ^ 47)) : Prop :=
  let sub := (attack s seed).run coins.1
  let p := path registry s sub coins.1
  ∀ (a : Body registry sub.raw p) (draws : DirectBytes.Draws), PrefixChecks registry p a draws →
    ∃ ω, Starstream.recover registry s (program attack s seed) coins = some ω ∧
      Delivered registry s p a.payload ω

def Miss (sample : Randomness Id Seed) : Prop :=
  let sub := (attack s sample.1).run sample.2.1
  let p := path registry s sub sample.2.1
  Accepts registry s sub.raw p ∧ ¬ Extracted registry attack s sample.1 sample.2

theorem false_misses (sample : Randomness Id Seed)
    (bad : FalseReplay registry attack s sample.1 sample.2.1) :
    Miss registry attack s sample := by
  refine ⟨bad.1, fun found => ?_⟩
  obtain ⟨a, draws, checks, _⟩ := to_clear registry bad.1
  obtain ⟨ω, _, _, cleared, runs⟩ := found a draws checks
  exact bad.2 ⟨Starstream.source ω, cleared, runs⟩

theorem miss_original (sample : Randomness Id Seed) (bad : Miss registry attack s sample) :
    Starstream.MissExecution registry (program attack) s sample := by
  refine ⟨?_, fun ok => bad.2 (opening_of_recovery registry s (attack s sample.1) sample.2 ok)⟩
  unfold program
  rw [fixed_run]
  exact to_typed registry bad.1

variable [Finite Id] [Fintype Seed]

def falseAcceptance : ℝ :=
  𝔼 seed : Seed, 𝔼 table : Oracle Id,
    if FalseReplay registry attack s seed table then (1 : ℝ) else 0

def missedRecovery : ℝ :=
  𝔼 sample : Randomness Id Seed, if Miss registry attack s sample then (1 : ℝ) else 0

theorem false_le_recovery : falseAcceptance registry attack s ≤ missedRecovery registry attack s := by
  have marginal : falseAcceptance registry attack s = 𝔼 sample : Randomness Id Seed,
      if FalseReplay registry attack s sample.1 sample.2.1 then (1 : ℝ) else 0 :=
    Starstream.lift_probability
      (fun seed table => if FalseReplay registry attack s seed table then 1 else 0)
  rw [marginal]
  refine Finset.expect_le_expect fun sample _ => ?_
  split
  · rename_i bad
    exact (ite_eq_left (false_misses registry attack s sample bad)).symm.le
  · split <;> norm_num

theorem recovery_le_execution : missedRecovery registry attack s ≤
    Starstream.AtSetup.miss registry (program attack) s := by
  refine Finset.expect_le_expect fun sample _ => ?_
  split
  · rename_i bad
    exact (ite_eq_left (miss_original registry attack s sample bad)).symm.le
  · split <;> norm_num

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Sealed.false_misses
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Sealed.miss_original
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Sealed.false_le_recovery
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Sealed.recovery_le_execution

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Sealed
