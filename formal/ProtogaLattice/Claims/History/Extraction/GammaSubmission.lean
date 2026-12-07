import ProtogaLattice.Proofs.History.Checkpoint.Replay.JointOracle
import ProtogaLattice.Proofs.History.Checkpoint.Replay.GammaLimit

/-! # Fixed and sampled gamma submissions -/

namespace ProtogaLattice.Claims.HistoryExtraction

open Exec.IVC.AdaptiveFoldGame

open Exec.IVC.HistoryReplayGammaLimit Exec.IVC.HistoryByteSubmission HistoryAdaptiveFork.ChosenFile OracleComp in
/-- Requiring the original pre-message gamma preserves the complete-block oracle program
because its first experiment fixes that reply. This equality concerns oracle behavior. -/
theorem fixed_gamma_submission {α : Type} (a : Application) (seed : List UInt8) (f : File a seed)
    (A : Program (Option α)) :
    simulateQ (blockReader a seed) (conditioned a seed f A) = simulateQ (blockReader a seed) A :=
  original a seed f A

open Exec.IVC.HistoryReplayGammaLimit Exec.IVC.HistoryByteSubmission Exec.IVC.HistoryAddressResume
  Exec.IVC.HistoryPathFeed HistoryAdaptiveFork.ChosenFile OracleComp in
open scoped BigOperators in
/-- If the finite path sampler also supplies the first path, a program requiring the deployed
gamma returns any submission on at most 1/q² plus the sampler bias of the draws. -/
theorem sampled_gamma_submission {α : Type} (a : Application) (seed : List UInt8) (f : File a seed)
    (A : Exec.IVC.HistoryByteSubmission.Program (Option α)) (slack : ℕ) :
    (𝔼 bits, let y := Retry.draw slack bits
      if (evalWithAnswerFn (answer (pathHash a seed f y.val).toFS.oracle) (conditioned a seed f A)).isSome then (1 : ℝ) else 0) ≤
      1/(Params.v1Modulus : ℝ)^2 + 1/2^slack :=
  sampled_submission a seed f A slack

open Exec.IVC.HistoryReplayGammaLimit Exec.IVC.HistoryByteSubmission Exec.IVC.HistoryCheckpointBytes HistoryAdaptiveFork.ChosenFile in
/-- When only the alternate paths resample gamma, the unchanged original submission can have
matching replay failure of at least 1 − 1/q² minus the finite sampler bias. -/
theorem fixed_gamma_replay_limit (a : Application) (seed : List UInt8) (f : File a seed)
    (A : Submitter a seed) (slack : ℕ) :
    1 - 1/(Params.v1Modulus : ℝ)^2 - 1/2^slack ≤ missedReplays a seed f (conditioned a seed f A) slack :=
  missed a seed f A slack

open Exec Exec.IVC.HistoryJointOracle Exec.IVC.HistoryByteSubmission Exec.IVC.HistoryAddressResume
  Exec.IVC.HistoryCheckpointBytes HistoryAdaptiveFork.ChosenFile OracleComp in
/-- The submitter and verifier use the same byte oracle. A returned file and successor
witness survive exactly when that file passes the reference verifier and the witness opens its output. -/
theorem joint_submission (a : Application) (seed : List UInt8) (H : Exec.Transcript → ℕ → List UInt8)
    (A : Submitter a seed) (row : Submission a seed) :
    evalWithAnswerFn (answer H) (checked a seed A) = some row ↔
      evalWithAnswerFn (answer H) A = some row ∧ checkedUnder a seed (LaneReplyFork.withOracle (a.lane seed).xof H) row.1 row.2 :=
  Exec.IVC.HistoryJointOracle.returned a seed H A row

open Exec.IVC.HistoryJointOracle Exec.IVC.HistoryByteSubmission Exec.IVC.HistoryCausalFile HistoryAdaptiveFork.ChosenFile in
/-- Fix the file before drawing the first path. Its mass p counts checked submissions
at its checkpoint with the same running accumulator. With the same finite path sampler
for retries, p times third-path loss is bounded and p times expected retry calls is at most one. -/
theorem aligned_checkpoint_loss (a : Application) (seed : List UInt8) (f : File a seed)
    (A : Submitter a seed) (cap : f.folds < 64) (slack n : ℕ) :
    let p := originalMass a seed f A slack
    let r := Retry.rejects (byteAccepts a seed f (witnessProgram a seed A) ∘ Retry.draw slack)
    let plan := replayPlan a seed (fun _ => witnessProgram a seed A)
    p * pathLoss a seed plan slack n f ≤ 1/((n:ℝ)+1) + (3/5^64 + 236/(Params.v1Modulus : ℝ)^2 + 1/2^slack) ∧
      p * Retry.calls r n ≤ 1 :=
  aligned_cost a seed f A cap slack n

end ProtogaLattice.Claims.HistoryExtraction
