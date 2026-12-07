import ProtogaLattice.Proofs.History.Checkpoint.Tree.Rows

/-! # Predecessor recovery and evidence -/

namespace ProtogaLattice.Claims.HistoryFinalFork

open Exec.IVC.AdaptiveFoldGame

open Exec.IVC.CheckpointPredecessor HistoryAdaptiveFork.ChosenFile in
/-- The concrete predecessor check decides both v1 witness relations, including both norm bounds
and the fresh circuit check on the supplied public state. -/
theorem predecessor_check (a : Application) (seed : List UInt8) (f : File a seed)
    (W w : Fin (2^19) → Exec.RqC Params.v1Modulus 64) :
    checkOpening a seed f W w = true ↔ f.Extracted (a.relation seed) (.inl (W,w)) :=
  Exec.IVC.CheckpointPredecessor.checkOpening_iff a seed f W w

open Exec.IVC.CheckpointPredecessor Exec.IVC.CheckpointSupport Exec.IVC.HistoryAddressResume Exec.IVC.HistoryByteSubmission
  OracleComp Finset Fintype in
open scoped BigOperators in
/-- Original checked acceptance on independent final entries pays the pair-fork loss plus the
mean fresh-path failure bound for retained pairs needing replay. Success requires valid evidence
for the file from the original run. -/
theorem predecessor_recovery (a : Application) (seed : List UInt8) (A : Submitter a seed) (b : Exec.IVC.HistoryRawPath.Blocks) (base : Oracle) (n slack m : ℕ) :
    let H := Exec.IVC.CheckpointTableRetry.oracle _ base (Exec.IVC.CheckpointFinalEntry.entry a seed)
    let original := fun t => evalWithAnswerFn (answer (H t)) (Exec.IVC.CheckpointReportFork.validate a seed id A)
    let pair := fun t xs => (evalWithAnswerFn (answer (H t)) (Exec.IVC.CheckpointFinalFork.fork a seed id A n xs)).1
    let out := fun t xs bits => evalWithAnswerFn (answer (H t)) (extract a seed A b n xs slack m bits)
    (𝔼 t, if (original t).isSome then (1:ℝ) else 0) -
      Exec.IVC.CheckpointFinalFork.readBound a seed id A base * Exec.IVC.CheckpointFinalFork.loss n -
      (𝔼 t, 𝔼 xs, pathCharge a seed A b (H t) slack m (pair t xs)) ≤
      𝔼 t, 𝔼 xs, 𝔼 bits, credit a seed (original t) (out t xs bits).1 :=
  Exec.IVC.CheckpointPredecessor.overall a seed A b base n slack m

open Exec.IVC.CheckpointPredecessor Exec.IVC.CheckpointSupport Exec.IVC.HistoryAddressResume Exec.IVC.HistoryByteSubmission
  OracleComp Finset Fintype in
open scoped BigOperators in
/-- The expected total of resumed final attempts and fresh path trials is bounded by the final
read bound plus the mean truncated retry cost on pairs requiring replay. -/
theorem predecessor_attempts (a : Application) (seed : List UInt8) (A : Submitter a seed) (b : Exec.IVC.HistoryRawPath.Blocks) (base : Oracle) (n slack m : ℕ) :
    let H := Exec.IVC.CheckpointTableRetry.oracle _ base (Exec.IVC.CheckpointFinalEntry.entry a seed)
    let pair := fun t xs => evalWithAnswerFn (answer (H t)) (Exec.IVC.CheckpointFinalFork.fork a seed id A n xs)
    let out := fun t xs bits => evalWithAnswerFn (answer (H t)) (extract a seed A b n xs slack m bits)
    (𝔼 t, 𝔼 xs, 𝔼 bits, (((out t xs bits).2.1 : ℝ) + (out t xs bits).2.2)) ≤
      Exec.IVC.CheckpointFinalFork.readBound a seed id A base +
        𝔼 t, 𝔼 xs, pathWork a seed A b (H t) slack m (pair t xs).1 :=
  Exec.IVC.CheckpointPredecessor.work a seed A b base n slack m

open Exec.IVC.CheckpointPredecessor Exec.IVC.HistoryByteSubmission HistoryAdaptiveFork.ChosenFile in
/-- Checking the replayed witness against the original file accepts every successful checkpoint
reselection. Its rejection probability, retry exhaustion and expected trials are each bounded by
the corresponding quantity for exact reselection. -/
theorem predecessor_replay_bound (a : Application) (seed : List UInt8) (A : Submitter a seed)
    (b : Exec.IVC.HistoryRawPath.Blocks) (f : File a seed) (cap : f.folds < 64) (slack m : ℕ) :
    let ρ := Retry.rejects (pathAccepts a seed A b f slack)
    let σ := Retry.rejects (Exec.IVC.HistoryRawRetry.replayMatches a seed f b A ∘ Retry.draw slack)
    ρ ≤ σ ∧ ρ^m ≤ σ^m ∧ Retry.calls ρ m ≤ Retry.calls σ m :=
  Exec.IVC.CheckpointPredecessor.replay_bound a seed A b f cap slack m

open Exec.IVC.CheckpointKernelCheck in
/-- The replay evidence checker accepts precisely the short nonzero vectors in the actual seeded
matrix kernel at the chain Module-SIS bound. -/
theorem seeded_kernel_check (a : Application) (seed : List UInt8) (w : Fin (2^19) → Exec.RqC Params.v1Modulus 64) :
    kernel a seed w = true ↔ (a.relation seed).breaks w :=
  Exec.IVC.CheckpointKernelCheck.kernel_iff a seed w

open Exec.IVC.CheckpointPredecessor Exec.IVC.CheckpointSupport Exec.IVC.HistoryAddressResume Exec.IVC.HistoryByteSubmission
  Exec.IVC.HistoryJointOracle HistoryAdaptiveFork.ChosenFile OracleComp Finset Fintype in
open scoped BigOperators in
/-- For every byte oracle and choice of extractor coins, a returned result is valid evidence for
the very file output by the original submitter and accepted by the original verifier. -/
theorem predecessor_evidence (a : Application) (seed : List UInt8) (A : Submitter a seed)
    (b : Exec.IVC.HistoryRawPath.Blocks) (H : Oracle) (n : ℕ) (xs : Retry.Tape Exec.IVC.CheckpointFinalEntry.Words n) (slack m : ℕ)
    (bits : Retry.Tape (Retry.Bits slack) m) (f : File a seed) (value : Result a seed)
    (got : (evalWithAnswerFn (answer H) (extract a seed A b n xs slack m bits)).1 = some (f,some value)) :
    (∃ r : Submission a seed, evalWithAnswerFn (answer H) A = some r ∧ r.1 = f ∧
      evalWithAnswerFn (answer H) (check a seed r) = true) ∧ ValidFor a seed f (some value) :=
  Exec.IVC.CheckpointPredecessor.evidence a seed A b H n xs slack m bits f value got

open Exec.IVC.CheckpointPredecessor Exec.IVC.CheckpointSupport Exec.IVC.HistoryAddressResume Exec.IVC.HistoryByteSubmission
  Exec.IVC.HistoryJointOracle HistoryAdaptiveFork.ChosenFile OracleComp Finset Fintype in
open scoped BigOperators in
open Classical in
/-- For a retained pair that needs fresh trials, the probability of missing valid evidence is
exactly the one-trial kernel-check rejection probability raised to the retry cap. The second
equality gives the expected number of fresh trials. Both quantities vanish on immediate success. -/
theorem predecessor_exhaustion (a : Application) (seed : List UInt8) (A : Submitter a seed)
    (b : Exec.IVC.HistoryRawPath.Blocks) (H : Oracle) (n : ℕ) (xs : Retry.Tape Exec.IVC.CheckpointFinalEntry.Words n)
    (r s : Submission a seed) (x : Exec.IVC.CheckpointFinalEntry.Words) (slack m : ℕ)
    (got : (evalWithAnswerFn (answer H) (Exec.IVC.CheckpointFinalFork.fork a seed id A n xs)).1 = some (r,x,s)) :
    let ρ := rejection a seed A b H r s x slack
    let out := fun bits => evalWithAnswerFn (answer H) (extract a seed A b n xs slack m bits)
    (𝔼 bits, if (out bits).1.any (fun v => decide (v.1 = r.1 ∧ ValidFor a seed r.1 v.2)) then (0:ℝ) else 1) =
      (if needsReplay a seed H r s x then ρ^m else 0) ∧
    (𝔼 bits, ((out bits).2.2 : ℝ)) = if needsReplay a seed H r s x then Retry.calls ρ m else 0 :=
  Exec.IVC.CheckpointPredecessor.retained a seed A b H n xs r s x slack m got

open Exec.IVC.CheckpointPredecessor Exec.IVC.CheckpointSupport Exec.IVC.HistoryAddressResume Exec.IVC.HistoryByteSubmission
  Exec.IVC.HistoryJointOracle HistoryAdaptiveFork.ChosenFile OracleComp Finset Fintype in
open scoped BigOperators in
/-- On a pair that needs replay, the kernel-check rejection probability is at most the rejection
probability of replayed witnesses for the original file plus the displayed fold and sampling losses. -/
theorem predecessor_kernel_rate (a : Application) (seed : List UInt8) (A : Submitter a seed)
    (b : Exec.IVC.HistoryRawPath.Blocks) (H : Oracle) (n : ℕ) (xs : Retry.Tape Exec.IVC.CheckpointFinalEntry.Words n)
    (r s : Submission a seed) (x : Exec.IVC.CheckpointFinalEntry.Words) (slack : ℕ)
    (got : (evalWithAnswerFn (answer H) (Exec.IVC.CheckpointFinalFork.fork a seed id A n xs)).1 = some (r,x,s))
    (need : needsReplay a seed H r s x) :
    rejection a seed A b H r s x slack ≤ Retry.rejects (pathAccepts a seed A b r.1 slack) +
      (3/5^64 + 236/(Params.v1Modulus:ℝ)^2 + 1/2^slack) :=
  Exec.IVC.CheckpointPredecessor.residual_rate a seed A b H n xs r s x slack got need

open Exec.IVC.CheckpointTreeRows Exec.IVC.CheckpointFoldTree Exec.IVC.CheckpointRoundTree Exec.IVC.CheckpointDistinct
  Exec.IVC.CheckpointReportFork Exec.IVC.CheckpointSupport Exec.IVC.HistoryByteSubmission Exec.IVC.HistoryAddressResume
  Exec.IVC.HistoryJointOracle Exec.IVC.CheckpointFinalEntry HistoryAdaptiveFork.ChosenFile OracleComp Finset Fintype in
open scoped BigOperators in
/-- Every returned evidence value is valid for the original prover output. If a tree yields no
evidence, all rows share the original running accumulator and lie on the line through the first two
distinct-challenge rows. Its interpolated witnesses fail the predecessor check. -/
theorem tree_predecessor_evidence (a : Application) (seed : List UInt8) (H : Oracle) (A : Submitter a seed) (n : ℕ) (xs ys : Retry.Tape Exec.IVC.CheckpointFinalEntry.Words n)
    (ss : Schedule) (cs : Coins ss) :
    let out := evalWithAnswerFn (answer H) (Exec.IVC.CheckpointTreeRows.extract a seed A n xs ys ss cs)
    (∀ f value, out = some (f,value) → (∃ r : Submission a seed, evalWithAnswerFn (answer H) A = some r ∧ r.1 = f) ∧
      ValidFor a seed f (some value)) ∧
    seen (evalWithAnswerFn (answer H) (Exec.IVC.CheckpointFoldTree.build a seed id A n xs ys ss cs)) =
      seen out + obstructed a seed H A n xs ys ss cs :=
  Exec.IVC.CheckpointTreeRows.per_run a seed H A n xs ys ss cs

open Exec.IVC.CheckpointTreeRows Exec.IVC.CheckpointFoldTree Exec.IVC.CheckpointRoundTree Exec.IVC.CheckpointDistinct
  Exec.IVC.CheckpointReportFork Exec.IVC.CheckpointSupport Exec.IVC.HistoryByteSubmission Exec.IVC.HistoryAddressResume
  Exec.IVC.HistoryJointOracle Exec.IVC.CheckpointFinalEntry HistoryAdaptiveFork.ChosenFile OracleComp Finset Fintype in
open scoped BigOperators in
/-- The loss from original acceptance to predecessor evidence includes the probability of a returned tree lying on an invalid line, averaged over the same oracle tables and retry tapes. -/
theorem tree_predecessor_success (a : Application) (seed : List UInt8) (A : Submitter a seed) (base : Oracle) (n : ℕ) (ss : Schedule) :
    let H := fun t u => fields a seed (finals a seed base u) t
    (𝔼 t, 𝔼 u, seen (evalWithAnswerFn (answer (H t u)) (Exec.IVC.CheckpointReportFork.validate a seed id A))) -
      readLoss a seed id A base n - roundLoss a seed id A base n ss -
      (𝔼 t, 𝔼 u, 𝔼 xs, 𝔼 ys, 𝔼 cs, obstructed a seed (H t u) A n xs ys ss cs) ≤
      𝔼 t, 𝔼 u, 𝔼 xs, 𝔼 ys, 𝔼 cs, seen (evalWithAnswerFn (answer (H t u)) (Exec.IVC.CheckpointTreeRows.extract a seed A n xs ys ss cs)) :=
  Exec.IVC.CheckpointTreeRows.success a seed A base n ss

end ProtogaLattice.Claims.HistoryFinalFork
