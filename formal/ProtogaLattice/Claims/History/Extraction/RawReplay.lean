import ProtogaLattice.Proofs.History.Checkpoint.Replay.Raw.Conclusion
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Raw.Session

/-! # Raw replay tapes and retry costs -/

namespace ProtogaLattice.Claims.HistoryExtraction

open Exec.IVC.AdaptiveFoldGame

open Exec Exec.IVC.HistoryRawPath Exec.IVC.HistoryAddressResume HistoryAdaptiveFork.ChosenFile HistoryFoldCollision OracleComp in
set_option maxRecDepth 5000 in
/-- For a fixed fold file and arbitrary five-word replies at its four ring reads, the challenge pass
logs the supplied bytes at the scheduled reads and returns the path decoded from them. -/
theorem raw_path_replay (a : Application) (seed : List UInt8) (f : File a seed) (front : Front) (t : RingTape) :
    let X := LaneReplyFork.withOracle (a.lane seed).xof (Exec.IVC.HistoryRawPath.oracle a seed f front t)
    stackTuple (laneChallenges X (fileStatement a seed f) f.proof) = path front t ∧
      (runLog (answer (Exec.IVC.HistoryRawPath.oracle a seed f front t))
        (Exec.IVC.HistoryChallengeSchedule.run (a.lane seed).xof (fileStatement a seed f) f.proof)).map (fun e => e.2) = rows front t :=
  realized a seed f front t

open Exec.IVC.HistoryRawPath Exec.IVC.InteractiveGame HistoryAdaptiveFork.ChosenFile HistoryFoldFork OracleSpec in
attribute [local irreducible] paths in
set_option maxRecDepth 5000 in
/-- At the scheduled addresses of one fixed file, a uniform field prefix and four independent
uniform five-word replies compared with a uniform interactive path with four independent complete blocks give a probability gap below 2⁻¹⁶⁹ for
every event on an adaptive byte program’s result and full query log. -/
theorem raw_view_loss {α : Type} (a : Application) (seed : List UInt8) (f : File a seed)
    (A : Exec.IVC.HistoryByteSubmission.Program α) (event : α × QueryLog Exec.IVC.HistoryAddressResume.Spec → Prop) :
    |frequency (fun z : FrontSample × RingTape => event (view a seed f z.1.val z.2 A)) -
      frequency (fun z : Blocks × ↥paths => event (view a seed f (frontOf z.2).val (liftWords z.1 z.2.val) A))| < 1/2^169 :=
  full_view_gap a seed f A event

open Exec.IVC.HistoryRawPath HistoryAdaptiveFork.ChosenFile HistoryFoldFork OracleSpec in
attribute [local irreducible] Exec.IVC.InteractiveGame.paths in
set_option maxRecDepth 5000 in
/-- A finite bit tape samples the path and all four blocks jointly. Modular sampling
adds at most 2⁻ˢ to the raw-view discrepancy at the fixed file’s addresses. -/
theorem raw_bit_view_loss {α : Type} (a : Application) (seed : List UInt8) (f : File a seed)
    (A : Exec.IVC.HistoryByteSubmission.Program α) (slack : ℕ) (event : α × QueryLog Exec.IVC.HistoryAddressResume.Spec → Prop) :
    |(frequency (fun z : FrontSample × RingTape => event (view a seed f z.1.val z.2 A)) : ℝ) -
      (frequency (fun bits : Exec.IVC.HistoryRawPath.Bits slack => let z := bitTape slack bits; event (view a seed f z.1.val z.2 A)) : ℝ)| <
      1/2^169 + 1/2^slack :=
  bit_view_gap a seed f A slack event

open scoped BigOperators in
open Finset Exec.IVC.HistoryRawRetry Exec.IVC.HistoryByteSubmission HistoryAdaptiveFork.ChosenFile HistoryFoldFork in
attribute [local irreducible] Exec.IVC.InteractiveGame.paths in
set_option maxRecDepth 5000 in
/-- For a file chosen before the raw replies, bound the joint probability of a checked submission
at its checkpoint with the same running accumulator and no passing witness in n independent path
retries against the original file. Each retry uses the original block numbers, with zero for any incomplete block. -/
theorem raw_retry_exhaustion (a : Application) (seed : List UInt8) (f : File a seed)
    (A : Submitter a seed) (cap : f.folds < 64) (slack n : ℕ) :
    (𝔼 rs : Retry.Tape (Retry.Bits slack) n, (frequency (fun z => exhausted a seed f A slack n z rs = true) : ℝ)) ≤
      1/((n:ℝ)+1) + 1/2^slack + 1/2^169 :=
  uniform_exhaustion a seed f A cap slack n

open scoped BigOperators in
open Finset Exec.IVC.HistoryRawWork Exec.IVC.HistoryByteSubmission HistoryAdaptiveFork.ChosenFile in
attribute [local irreducible] Exec.IVC.InteractiveGame.paths in
set_option maxRecDepth 5000 in
/-- Count one evaluation per retry attempted after a matching submission and zero on other first
runs. The average covers the original raw replies and the independent retry tape at a fixed file. -/
theorem raw_retry_calls (a : Application) (seed : List UInt8) (f : File a seed) (A : Submitter a seed)
    (slack n : ℕ) (cap : f.folds < 64) :
    (𝔼 rs, 𝔼 z, (Exec.IVC.HistoryRawWork.calls a seed f A slack n z rs : ℝ)) ≤ 1+n*(1/2^slack)+n*(1/2^169) :=
  uniform_cost a seed f A slack n cap

open scoped BigOperators in
open Finset OracleComp Exec.IVC.HistoryRawSaved Exec.IVC.HistoryRawRetry Exec.IVC.HistoryByteSubmission
  Exec.IVC.HistoryAddressResume Exec.IVC.InteractiveGame HistoryAdaptiveFork.ChosenFile HistoryFoldFork in
attribute [local irreducible] paths in
set_option maxRecDepth 5000 in
/-- For a file chosen before the original raw replies, save the witness program before its first
scheduled read. Retry with that continuation and the fixed file verifier. A checked original match
with no passing retry has the stated joint probability. If the saved suffix makes at most m byte
queries per path, the second bound charges its uncached base queries across all attempted retries. -/
theorem fixed_checkpoint_retries (a : Application) (seed : List UInt8) (f : File a seed) (A : Submitter a seed)
    (slack n : ℕ) (cap : f.folds < 64) (m : ℕ)
    (budget : ∀ b (y : ↥paths), (runLog (answer (replyOracle a seed f b y.val)) (saved a seed f A).2).length ≤ m) :
    let H := (a.lane seed).xof.toFS.oracle
    let run := retries a seed f A slack n (saved a seed f A).2
    (𝔼 rs, (frequency (fun z => rawMatch a seed f A z = true ∧
      (evalWithAnswerFn (answer H) (run z rs)).isNone = true) : ℝ)) ≤ 1/((n:ℝ)+1) + 1/2^slack + 1/2^169 ∧
    (𝔼 rs, 𝔼 z, ((runLog (answer H) (run z rs)).length : ℝ)) ≤ m * (1+n*(1/2^slack)+n*(1/2^169)) :=
  fixed_checkpoint a seed f A slack n cap m budget

open scoped BigOperators in
open Finset OracleComp Exec.IVC.HistoryRawSession Exec.IVC.HistoryRawPath Exec.IVC.HistoryRawSaved
  Exec.IVC.HistoryRawRetry Exec.IVC.HistoryByteSubmission Exec.IVC.HistoryAddressResume
  Exec.IVC.InteractiveGame HistoryAdaptiveFork.ChosenFile HistoryFoldFork in
attribute [local irreducible] paths in
set_option maxRecDepth 5000 in
/-- The submitter runs once to its first scheduled address. Both original verification and retries
use that continuation. The result (true, none) records an original checked match and exhausted
retries. The read bound includes prefix capture, original verification and all attempted retries. -/
theorem fixed_checkpoint_session (a : Application) (seed : List UInt8) (f : File a seed) (A : Submitter a seed)
    (slack n : ℕ) (cap : f.folds < 64) (m : ℕ)
    (budget : ∀ b (y : ↥paths), (runLog (answer (replyOracle a seed f b y.val)) (saved a seed f A).2).length ≤ m) :
    let H := (a.lane seed).xof.toFS.oracle
    let P := session a seed f A slack n
    let originalReads := fun z : FrontSample × RingTape => (runLog (answer (Exec.IVC.HistoryRawPath.oracle a seed f z.1.val z.2))
      (Exec.IVC.HistoryJointOracle.checked a seed A)).length
    (𝔼 rs, (frequency (fun z => evalWithAnswerFn (answer H) (P z rs) = (true,none)) : ℝ)) ≤
      1/((n:ℝ)+1) + 1/2^slack + 1/2^169 ∧
    (𝔼 rs, 𝔼 z, ((runLog (answer H) (P z rs)).length : ℝ)) ≤
      (𝔼 z, (originalReads z : ℝ)) + m*(1+n*(1/2^slack)+n*(1/2^169)) :=
  session_bound a seed f A slack n cap m budget

open scoped BigOperators in
open Finset Exec.IVC.HistoryRawConclusion Exec.IVC.HistoryByteSubmission HistoryAdaptiveFork.ChosenFile HistoryFoldFork in
attribute [local irreducible] Exec.IVC.InteractiveGame.paths in
set_option maxRecDepth 5000 in
/-- For a file fixed before sampling, count original checked matches whose retained pair is ready,
whose first leaf reads back to this file, and whose final answer for this file is invalid.
The pair may depend on the original raw replies and is chosen before the independent retries. -/
theorem raw_pair_extraction_loss (a : Application) (seed : List UInt8) (f : File a seed) (A : Submitter a seed)
    (k : ℕ) (pick : Pick a seed k) (cap : f.folds < 64) (slack n : ℕ) :
    (𝔼 rs, (frequency (fun z => failed a seed f A k pick slack n z rs = true) : ℝ)) ≤
      1/((n:ℝ)+1) + (3/5^64 + 236/(Params.v1Modulus:ℝ)^2 + 1/2^slack) + 1/2^slack + 1/2^169 :=
  uniform_loss a seed f A k pick cap slack n

end ProtogaLattice.Claims.HistoryExtraction
