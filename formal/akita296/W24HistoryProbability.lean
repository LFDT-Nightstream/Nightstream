import W24HistoryRecovery
import W24HistoryRecording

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

open Pieces.V2.Linked.Verifier (recorded_law lift)
open W24 (SetupVector)
open scoped BigOperators
set_option synthInstance.maxSize 512
set_option maxHeartbeats 1800000

variable {Id Seed : Type} {n : ℕ} [Finite Id] [Fintype Seed] (cfg : Policy Id n) (a : Producer Id Seed n)
  (s : SetupVector)

def falseAcceptance : ℝ :=
  𝔼 seed : Seed, 𝔼 hash : Hash, 𝔼 fs : Oracle (SlotId Id n),
    if Bad cfg ((run cfg a s seed).eval fs hash) then (1 : ℝ) else 0

def missedRecovery : ℝ :=
  𝔼 sample : Sample Id Seed n, if Miss cfg a s sample then (1 : ℝ) else 0

theorem marginal :
    falseAcceptance cfg a s =
      𝔼 c : Coins Id Seed n, 𝔼 fs : Paired.Tape (SlotId Id n),
        if Bad cfg (trial cfg a s c fs) then (1 : ℝ) else 0 := by
  refine recorded_law (run cfg a s) (fun seed hash fs =>
    if Bad cfg ((run cfg a s seed).eval fs hash) then (1 : ℝ) else 0) ?_
  intro seed hash fs other same
  rw [Digest.Run.eval_congr same]

theorem false_le_miss : falseAcceptance cfg a s ≤ missedRecovery cfg a s := by
  have real := (marginal cfg a s).trans
    (lift (fun c fs => if Bad cfg (trial cfg a s c fs) then (1 : ℝ) else 0))
  rw [real]
  refine Finset.expect_le_expect fun sample _ => ?_
  split
  · rename_i bad
    exact (ite_eq_left (false_misses cfg a s sample bad)).symm.le
  · split <;> norm_num

theorem recording_loss :
    (𝔼 sample : Sample Id Seed n, if Unclean cfg a s sample then (1 : ℝ) else 0) ≤ 1 / 2 ^ 200 := by
  let cost := fun (c : Coins Id Seed n) (fs : Paired.Tape (SlotId Id n)) =>
    if ¬ Clean (run cfg a s c.1) (channel cfg a s c fs) c.2.1 then (1 : ℝ) else 0
  refine le_trans ?_ ((lift cost).symm.le.trans
    (unclean_bound (run cfg a s) (fun seed => check_bound cfg _ (a.limit s seed))))
  exact le_of_eq (Finset.expect_congr rfl fun _ _ => if_congr Iff.rfl rfl rfl)

#audit_axioms ProtogaLattice.Akita.Fresh24.History.marginal
#audit_axioms ProtogaLattice.Akita.Fresh24.History.false_le_miss
#audit_axioms ProtogaLattice.Akita.Fresh24.History.recording_loss
end
end ProtogaLattice.Akita.Fresh24.History
