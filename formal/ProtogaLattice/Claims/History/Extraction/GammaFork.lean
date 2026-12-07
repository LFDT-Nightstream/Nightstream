import ProtogaLattice.Proofs.History.Checkpoint.Replay.Gamma.Comparison

/-! # Gamma branches and their replay -/

namespace ProtogaLattice.Claims.HistoryExtraction

open Exec.IVC.AdaptiveFoldGame

open Exec.IVC.CheckpointGamma Exec.IVC.CheckpointSupport Exec.IVC.CheckpointTableRetry
  Exec.IVC.HistoryByteSubmission Exec.IVC.HistoryJointOracle Exec.IVC.HistoryAddressResume
  HistoryAdaptiveFork.ChosenFile OracleComp Finset Fintype in
open scoped BigOperators in
/-- Every checked v1 submission selects a covered gamma address. Independent uniform field-pair
entries at these addresses give the displayed failure and rerun bounds. With the fixed duplex
entries and deployed base, the same oracle representation reproduces every deployed read length. -/
theorem adaptive_gamma_retry (a : Application) (seed : List UInt8) (A : Submitter a seed)
    (base : Exec.IVC.CheckpointSupport.Oracle) (n : ℕ) :
    let K := keys a seed
    let e := entry a seed
    let H := (a.lane seed).xof.toFS.oracle
    let readBound := (𝔼 t, ((atDepth (stageDepth a seed 2) (reads (oracle K base e t) A)).length : ℝ))+1
    (∀ G row, evalWithAnswerFn (answer G) (checked a seed A) = some row →
      ∃ k : ↥K, (Exec.IVC.HistoryRawRoute.addresses a seed row.1)[2]? = some k.val) ∧
    (∀ t f (mem : Exec.IVC.HistoryReplayGammaLimit.address a seed f ∈ K),
      (Exec.laneChallenges (Exec.LaneReplyFork.withOracle (a.lane seed).xof (oracle K base e t))
        (HistoryFoldCollision.fileStatement a seed f) f.proof).γ = t ⟨_,mem⟩) ∧
    oracle K H e (deployedTable a seed) = H ∧
    (𝔼 t, ∑ k, failure K base e a seed A 2 (fun _ z => z) n t k (t k)) ≤
      readBound*(1/((n:ℝ)+1)+1/(Params.v1Modulus:ℝ)^2) ∧
    (𝔼 t, ∑ k, runs K base e a seed A 2 n t k (t k)) ≤ readBound :=
  guarantee a seed A base n

open Exec.IVC.CheckpointGammaFork Exec.IVC.CheckpointGamma Exec.IVC.CheckpointSupport Exec.IVC.CheckpointTableRetry
  Exec.IVC.HistoryByteSubmission HistoryAdaptiveFork.ChosenFile Finset Fintype in
open scoped BigOperators in
/-- A returned pair contains the original checked submission and a second checked submission at the
same gamma address. The two verifier challenges differ under oracles that agree off that address. -/
theorem gamma_branch_readback (a : Application) (seed : List UInt8) (base : Exec.IVC.CheckpointSupport.Oracle)
    (A : Submitter a seed) (t : Table a seed) (n : ℕ) (ys : Retry.Tape E n) (first second : Submission a seed) (y : E)
    (found : (branch a seed base A t n ys).1 = some (first,y,second)) :
    let H := oracle _ base (entry a seed) t
    let addr := Exec.IVC.HistoryReplayGammaLimit.address a seed first.1
    ∃ k : Key a seed, k.val = addr ∧
      let G := Exec.IVC.CheckpointEntryRetry.replaceEntry addr H (entry a seed k) y
      checkAt a seed A H = some first ∧ checkAt a seed A G = some second ∧
      Exec.IVC.HistoryReplayGammaLimit.address a seed second.1 = addr ∧
      challenge a seed G second = y ∧ challenge a seed H first ≠ y :=
  Exec.IVC.CheckpointGammaFork.sound a seed base A t n ys first second y found

open Exec.IVC.CheckpointGammaFork Exec.IVC.CheckpointGamma Exec.IVC.CheckpointSupport Exec.IVC.CheckpointTableRetry
  Exec.IVC.HistoryByteSubmission HistoryAdaptiveFork.ChosenFile Finset Fintype in
open scoped BigOperators in
/-- Both returned submissions have the same fold index and fresh input. Different running inputs
give a pair of distinct accumulators with equal v1 digests. -/
theorem gamma_branch_inputs (a : Application) (seed : List UInt8) (base : Exec.IVC.CheckpointSupport.Oracle)
    (A : Submitter a seed) (t : Table a seed) (n : ℕ) (ys : Retry.Tape E n) (first second : Submission a seed) (y : E)
    (found : (branch a seed base A t n ys).1 = some (first,y,second)) :
    first.1.folds = second.1.folds ∧ first.1.fresh = second.1.fresh ∧
      (first.1.running = second.1.running ∨
        (first.1.running ≠ second.1.running ∧ (a.lane seed).xof.digest first.1.running =
          (a.lane seed).xof.digest second.1.running)) :=
  Exec.IVC.CheckpointGammaFork.compatible a seed base A t n ys first second y found

open Exec.IVC.CheckpointGammaFork Exec.IVC.CheckpointGamma Exec.IVC.CheckpointSupport Exec.IVC.CheckpointTableRetry
  Exec.IVC.HistoryByteSubmission HistoryAdaptiveFork.ChosenFile Finset Fintype in
open scoped BigOperators in
/-- For independent uniform gamma entries, count a failure when the original submission checks
and the search returns no pair. Cost counts additional checked executions and includes failures. -/
theorem gamma_branch_loss (a : Application) (seed : List UInt8) (base : Exec.IVC.CheckpointSupport.Oracle)
    (A : Submitter a seed) (n : ℕ) :
    let R := (𝔼 t, ((atDepth (stageDepth a seed 2) (reads (oracle _ base (entry a seed) t) A)).length : ℝ))+1
    (𝔼 t, 𝔼 ys : Retry.Tape E n, if (original a seed base A t).isSome && (branch a seed base A t n ys).1.isNone
      then (1:ℝ) else 0) ≤ R*(1/((n:ℝ)+1)+1/(Params.v1Modulus:ℝ)^2) ∧
    (𝔼 t, 𝔼 ys : Retry.Tape E n, ((branch a seed base A t n ys).2 : ℝ)) ≤ R :=
  Exec.IVC.CheckpointGammaFork.bound a seed base A n

open Exec.IVC.CheckpointGammaFork Exec.IVC.CheckpointGamma Exec.IVC.CheckpointSupport Exec.IVC.CheckpointTableRetry
  Exec.IVC.HistoryByteSubmission HistoryAdaptiveFork.ChosenFile Finset Fintype in
open scoped BigOperators in
/-- The probability of returning a pair is at least the original acceptance probability minus
the retry loss, over the independent gamma table and retry tapes. -/
theorem gamma_branch_success (a : Application) (seed : List UInt8) (base : Exec.IVC.CheckpointSupport.Oracle)
    (A : Submitter a seed) (n : ℕ) :
    let R := (𝔼 t, ((atDepth (stageDepth a seed 2) (reads (oracle _ base (entry a seed) t) A)).length : ℝ))+1
    (𝔼 t, if (original a seed base A t).isSome then (1:ℝ) else 0) -
      R*(1/((n:ℝ)+1)+1/(Params.v1Modulus:ℝ)^2) ≤
      𝔼 t, 𝔼 ys : Retry.Tape E n, if (branch a seed base A t n ys).1.isSome then (1:ℝ) else 0 :=
  Exec.IVC.CheckpointGammaFork.success a seed base A n

open Exec.IVC.CheckpointGamma Exec.IVC.CheckpointGammaFork Exec.IVC.HistoryByteSubmission
  Exec.IVC.HistoryAddressResume OracleComp in
/-- The byte-oracle driver runs the original checked submission once and obtains gamma from its
log. Replaying from the first affected read returns the same pair and retry count as the table experiment. -/
theorem gamma_replay_program (a : Application) (seed : List UInt8) (base : Exec.IVC.CheckpointSupport.Oracle) (A : Submitter a seed) (t : Table a seed)
    (n : ℕ) (ys : HistoryAdaptiveFork.ChosenFile.Retry.Tape E n) :
    let H := Exec.IVC.CheckpointTableRetry.oracle _ base (entry a seed) t
    evalWithAnswerFn (answer H) (Exec.IVC.CheckpointGammaRun.run a seed A n ys) = branch a seed base A t n ys :=
  Exec.IVC.CheckpointGammaRun.run_eq a seed base A t n ys

open Exec.IVC.CheckpointGamma Exec.IVC.CheckpointGammaFork Exec.IVC.HistoryByteSubmission
  Exec.IVC.HistoryAddressResume OracleComp in
/-- For fixed deployed duplex entries the same driver returns the fixed-table result for every retry tape. -/
theorem gamma_deployed_program (a : Application) (seed : List UInt8) (A : Submitter a seed)
    (n : ℕ) (ys : HistoryAdaptiveFork.ChosenFile.Retry.Tape E n) :
    let H := (a.lane seed).xof.toFS.oracle
    evalWithAnswerFn (answer H) (Exec.IVC.CheckpointGammaRun.run a seed A n ys) =
      branch a seed H A (deployedTable a seed) n ys :=
  Exec.IVC.CheckpointGammaRun.deployed_run a seed A n ys

open Exec.IVC.CheckpointGamma Exec.IVC.CheckpointGammaComparison Exec.IVC.CheckpointTableRetry
  Exec.IVC.HistoryAddressResume OracleComp Finset Fintype in
open scoped BigOperators in
/-- At any listed gamma address, one oracle read can be compared with the publicly computed
duplex value. Agreement is certain on deployment and has probability exactly 1/q² for ideal entries.
The oracle-query count excludes the local computation of the duplex value. -/
theorem gamma_public_comparison (a : Application) (seed : List UInt8) (k : ↥(keys a seed)) :
    let H := (a.lane seed).xof.toFS.oracle
    (runLog (answer H) (agrees a seed k)).length = 1 ∧
    evalWithAnswerFn (answer H) (agrees a seed k) = true ∧
    (𝔼 t, if evalWithAnswerFn (answer (oracle _ H (entry a seed) t)) (agrees a seed k)
      then (1:ℝ) else 0) = 1/(Params.v1Modulus:ℝ)^2 :=
  gap a seed k

end ProtogaLattice.Claims.HistoryExtraction
