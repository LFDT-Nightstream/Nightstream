import ProtogaLattice.Proofs.History.Checkpoint.Recovery.Pending
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Cost.ReadWork

/-! # One-fold extraction and its cost -/

namespace ProtogaLattice.Claims.HistoryFinalFork

open Exec.IVC.AdaptiveFoldGame

open Exec.IVC.CheckpointOpeningLoss Exec.IVC.CheckpointInitialFork Exec.IVC.CheckpointSupport
  Exec.IVC.HistoryByteSubmission HistoryAdaptiveFork.ChosenFile in
/-- Over independent ideal tables at all seven stages preceding the final fold reply, bound the
probability of returning a pair that supplies neither a valid original predecessor opening nor a
running-accumulator digest collision. The submitter may adapt its file and witnesses to its reads.
The final retry tape is fixed, the base oracle is arbitrary, and all retry counts are parameters. -/
theorem adaptive_predecessor_pair (a : Application) (seed : List UInt8) (A : Submitter a seed)
    (n : ℕ) (xs : Retry.Tape Exec.IVC.CheckpointFinalEntry.Words n)
    (m : Point → ℕ) (rounds stack sigma alpha : ℕ) (base : Oracle) :
    allTables a seed (stat a seed A n xs (Miss a seed)) base ≤
      loss a seed A n xs m rounds stack sigma alpha base :=
  failed_pair a seed A n xs m rounds stack sigma alpha base

open Exec.IVC.CheckpointOneFold Exec.IVC.CheckpointOpeningLoss Exec.IVC.HistoryByteSubmission
  Exec.IVC.CheckpointInitialFork HistoryAdaptiveFork.ChosenFile Finset Fintype in
open scoped BigOperators in
/-- The probability that the submitter returns a checked file and final witness is at most the
probability of recovering a predecessor opening or running-accumulator digest collision for
that file plus the displayed losses. The extractor uses zero extra raw-path trials. The experiment
samples independent ideal entries at eight stages and an independent final retry tape. -/
theorem one_fold_extraction (a : Application) (seed : List UInt8) (A : Submitter a seed)
    (b : Exec.IVC.HistoryRawPath.Blocks) (base : Exec.IVC.CheckpointSupport.Oracle)
    (n : ℕ) (m : Point → ℕ) (rounds stack sigma alpha : ℕ) :
    allTables a seed (finalMean a seed (accepted a seed A)) base ≤
      runMean a seed (recovered a seed A b n) base +
      finalMean a seed (fun H => 𝔼 xs : Retry.Tape Exec.IVC.CheckpointFinalEntry.Words n,
        Exec.IVC.CheckpointOpeningLoss.loss a seed A n xs m rounds stack sigma alpha H) base +
      allTables a seed (finalReadLoss a seed A n) base :=
  extraction a seed A b base n m rounds stack sigma alpha

open Exec.IVC.CheckpointOneFold Exec.IVC.CheckpointOpeningLoss Exec.IVC.HistoryByteSubmission
  Exec.IVC.CheckpointSupport in
/-- Under the same table and retry distribution as one_fold_extraction, expected resumed
attempts are at most the mean final-address read bound of the checked original program. -/
theorem one_fold_attempts (a : Application) (seed : List UInt8) (A : Submitter a seed)
    (b : Exec.IVC.HistoryRawPath.Blocks) (base : Oracle) (n : ℕ) :
    runMean a seed (attempts a seed A b n) base ≤
      allTables a seed (Exec.IVC.CheckpointFinalFork.readBound a seed id A) base :=
  attempts_bound a seed A b base n

open Exec.IVC.CheckpointPending Exec.IVC.CheckpointOneFold Exec.IVC.CheckpointPredecessor
  Exec.IVC.HistoryAddressResume Exec.IVC.HistoryByteSubmission AdaptiveChildStage
  HistoryAdaptiveFork.ChosenFile OracleComp in
/-- When the packet producer reproduces the current record on the deployed transcript oracle,
a missed opening has one of two explanations on that same tape. The checked file earned zero
recovery credit, or the extractor returned two distinct running accumulators with the same
digest and the first came from the pending file. -/
theorem reached_fold_miss (r : Record) (producer : Program (List Bool)) (b : Exec.IVC.HistoryRawPath.Blocks)
    (n : ℕ) (xs : Retry.Tape Exec.IVC.CheckpointFinalEntry.Words n)
    (produced : evalWithAnswerFn (answer r.1.lane.xof.toFS.oracle) producer = AdaptiveFoldProjection.packet r) :
    let a := r.1.app
    let seed := List.ofFn r.1.seed
    let H := r.1.lane.xof.toFS.oracle
    let A := fromPacket r.1 producer
    let out := (evalWithAnswerFn (answer H) (extract a seed A b n xs 0 0 PUnit.unit)).1
    HistoryOpeningChain.missedFold r (openingOf a seed out) →
      (accepted a seed A H = 1 ∧ recovered a seed A b n xs H = 0) ∨
      ∃ f, (StageProjection.split r.2).2 = some f ∧ digestReport a seed f out :=
  reached_miss r producer b n xs produced

open Exec.IVC.CheckpointReadWork Exec.IVC.HistoryAddressResume Exec.IVC.HistoryByteSubmission
  Exec.IVC.CheckpointSupport HistoryAdaptiveFork.ChosenFile OracleComp Finset Fintype in
open scoped BigOperators in
/-- At any byte oracle, charge each base read by a function of its request and returned bytes.
The mean over the private retry tape includes the original run once, suffix reads at
addresses other than the programmed final address, and a 40-byte request for a returned pair. -/
theorem one_fold_read_cost (a : Application) (seed : List UInt8) (A : Submitter a seed)
    (b : Exec.IVC.HistoryRawPath.Blocks) (H : Oracle)
    (price : Exec.IVC.HistoryAddressResume.Spec.Domain → List UInt8 → ℕ) (n : ℕ) :
    let first := Exec.IVC.CheckpointReportFork.validate a seed id A
    let pair := fun xs => (evalWithAnswerFn (answer H) (Exec.IVC.CheckpointFinalFork.fork a seed id A n xs)).1
    (𝔼 xs : Retry.Tape Exec.IVC.CheckpointFinalEntry.Words n,
      (cost price H (Exec.IVC.CheckpointPredecessor.extract a seed A b n xs 0 0 PUnit.unit) : ℝ)) =
      (cost price H first : ℝ) + ((evalWithAnswerFn (answer H) first).map
        (retryCharge price H a seed id A (Exec.IVC.CheckpointFinalFork.stage a seed) n)).getD 0 +
        𝔼 xs, (lastRead price H a seed (pair xs) : ℝ) :=
  extractor_mean price H a seed A b n

end ProtogaLattice.Claims.HistoryFinalFork
