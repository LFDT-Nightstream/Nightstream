import W24HistoryRecovery
import W24HistoryGlobal

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1300000

namespace ProtogaLattice.Akita.Fresh24.History

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open W24Link
open W24Link.Work.Law (Stage stage)
open ProtogaLattice.Exec
open Starstream (Registration)
open Factored.Small (Submission widths tails)
open Factored.Small.Ideal
open Factored.Small.Ideal.Short (Job Point masked Input DigestValue Hash positions resolve back resolves
  select select_fibres Clean)
open Pieces.V2.Linked.Verifier (Oracle Experiment)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Factored.Small.read masked resolve Bytes.array

noncomputable section

open Replayer W24Terminal
open W24Link.PrefixLaw (K)
open NightstreamFPrime.Spec.Compression.Akita.Extract (Decommits)
open W24 (SetupVector)
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

variable {Id Seed : Type} {n : ℕ} (cfg : Policy Id n) (a : Producer Id Seed n) (s : SetupVector)

attribute [local irreducible] Starstream.original Starstream.recover reduction result trial check
variable (sample : Sample Id Seed n)

theorem original_id (i : Fin n) {v : Result cfg.config}
    (found : (result cfg a s sample).readings i = some v) :
    ((Starstream.original cfg.config.registry s (reduction cfg a i s sample.1) sample.2.1).wire 0).data.1.1 =
      ((result cfg a s sample).bundle.entry, i) := by
  rw [submitted cfg a s sample i found, wire _ _ (by decide : 0 ≤ 568)]
  exact (recorded cfg a s sample i found).1

theorem open_slot (pin : Factored.Small.Sealed.Pinned s)
    (clean : ¬ Unclean cfg a s sample) (ok : (result cfg a s sample).Accepted)
    (i : Fin n) (safe : ¬ Starstream.MissExecution cfg.config.registry (reduction cfg a i) s sample) :
    ∃ ω, Opened cfg a s sample (result cfg a s sample) i ω ∧
      Starstream.Execution.runs (cfg.registry (result cfg a s sample).bundle.entry, i) (Starstream.source ω) := by
  obtain ⟨v, found, accepted⟩ := ok i
  have passed := slot_accepted cfg a s sample i pin clean found accepted
  have recovered : Starstream.ExecutionRecovered cfg.config.registry s
      (reduction cfg a i s sample.1) sample.2 := by
    by_contra failure
    exact safe ⟨passed, failure⟩
  obtain ⟨ω, extracted, opened, runs⟩ := recovered
  have rows := opened.equations
  have binding := opened.binding
  unfold Starstream.statement at rows runs
  rw [original_id cfg a s sample i found] at rows runs
  rw [submitted cfg a s sample i found, wire _ _ (by decide : 0 ≤ 568)] at binding
  obtain ⟨name, bytes⟩ := recorded cfg a s sample i found
  exact ⟨ω, ⟨extracted, rows, v, found, accepted, name, bytes, binding⟩, runs⟩

theorem classification [NeZero n] (pin : Factored.Small.Sealed.Pinned s)
    (miss : Miss cfg a s sample) :
    Unclean cfg a s sample ∨
      (∃ i, Starstream.MissExecution cfg.config.registry (reduction cfg a i) s sample) ∨
      Global.Hit cfg.registry (reduction cfg a) s sample := by
  by_cases dirty : Unclean cfg a s sample
  · exact .inl dirty
  right
  by_cases lost : ∃ i, Starstream.MissExecution cfg.config.registry (reduction cfg a i) s sample
  · exact .inl lost
  right
  obtain ⟨ω, steps⟩ := Classical.axiomOfChoice fun i =>
    open_slot cfg a s sample pin dirty miss.1 i (fun fail => lost ⟨i, fail⟩)
  let r := cfg.registry (result cfg a s sample).bundle.entry
  rcases r.execution_or_hit (fun i => Starstream.source (ω i)) (fun i => (steps i).2) with good | hit
  · exact (miss.2 ⟨ω, fun i => (steps i).1, good⟩).elim
  · obtain ⟨v, found, _⟩ := miss.1 0
    have same : Global.slices cfg.registry = cfg.config.registry := rfl
    refine Global.hit_of_report cfg.registry (reduction cfg a) s sample
      (result cfg a s sample).bundle.entry ω ?_ ?_ hit
    · rw [same]
      have identity := original_id cfg a s sample 0 (v := v) found
      exact identity
    · rw [same]
      exact fun i => (steps i).1.1

#audit_axioms ProtogaLattice.Akita.Fresh24.History.original_id
#audit_axioms ProtogaLattice.Akita.Fresh24.History.open_slot
#audit_axioms ProtogaLattice.Akita.Fresh24.History.classification
end
end ProtogaLattice.Akita.Fresh24.History
