import ProtogaLattice.Proofs.History.Checkpoint.Bytes

/-! # Transcript replay and checked submissions -/

namespace ProtogaLattice.Claims.HistoryExtraction

open Exec.IVC.AdaptiveFoldGame

open HistoryAdaptiveFork.ChosenFile HistoryFileSchedule in
/-- The challenge pass for a fixed v1 fold file reads 33 distinct transcript addresses and requests 1,120 bytes. -/
theorem fold_oracle_reads (a : Application) (seed : List UInt8) (f : File a seed) :
    ((reads a seed f).map Prod.fst).Nodup ∧
      (reads a seed f).length = 33 ∧ ((reads a seed f).map Prod.snd).sum = 1120 :=
  HistoryFileSchedule.schedule a seed f

open Exec HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryFileSchedule
  Exec.IVC.HistoryChallengeSchedule Exec.IVC.HistoryAddressResume OracleComp in
/-- For a fixed proof and one correctly sized reply per scheduled read, the programmed
challenge pass logs those replies in order and returns the verifier's challenge tuple under that oracle. -/
theorem fold_oracle_replies (a : Application) (seed : List UInt8) (f : File a seed)
    (rows : (i : Fin (reads a seed f).length) → Fin ((reads a seed f).get i).2 → UInt8) :
    let X := (a.lane seed).xof
    let st := fileStatement a seed f
    let bytes := fun i => List.ofFn (rows i)
    let H := patch X.toFS.oracle (reads a seed f) bytes
    evalWithAnswerFn (answer H) (Exec.IVC.HistoryChallengeSchedule.run X st f.proof) =
        laneChallenges (LaneReplyFork.withOracle X H) st f.proof ∧
      (runLog (answer H) (Exec.IVC.HistoryChallengeSchedule.run X st f.proof)).map (fun e => e.2) = List.ofFn bytes :=
  HistoryFileSchedule.replay a seed f rows

open Exec Exec.IVC.HistoryPathFeed Exec.IVC.InteractiveGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision in
attribute [local irreducible] paths in
set_option maxRecDepth 5000 in
/-- For each allowed interactive path, a path-specific byte oracle realizes that path at the addresses of the fixed proof. -/
theorem programmed_path (a : Application) (seed : List UInt8) (f : File a seed) (y : Path) (inside : y ∈ paths) :
    stackTuple (laneChallenges (pathHash a seed f y) (fileStatement a seed f) f.proof) = y :=
  Exec.IVC.HistoryPathFeed.realizes a seed f y inside

open Exec.IVC.HistoryPathFeed Exec.IVC.InteractiveGame HistoryAdaptiveFork.ChosenFile in
attribute [local irreducible] paths in
set_option maxRecDepth 5000 in
/-- Under the programmed oracle, verification of the fixed bytes with a supplied successor
witness is equivalent to the interactive check of the per-path strategy’s messages. -/
theorem programmed_path_verification (a : Application) (seed : List UInt8) (f : File a seed)
    (y : Path) (inside : y ∈ paths) (w : HistoryCheckpointGame.W a seed) :
    verifierAt a seed f y w ↔ accepts seed ⟨a,f.folds,f.running,f.fresh⟩ (strategyAt a seed f y w) y :=
  Exec.IVC.HistoryPathFeed.verification a seed f y inside w

open Exec.IVC.HistoryCausalFile Exec.IVC.HistoryPathFeed Exec.IVC.InteractiveGame HistoryAdaptiveFork.ChosenFile in
attribute [local irreducible] paths in
set_option maxRecDepth 5000 in
/-- One strategy implements the programmed verifier for every allowed path of the fixed file.
The successor witness may depend on the full path. Each sumcheck reply uses only its prefix. -/
theorem causal_file_verification (a : Application) (seed : List UInt8) (f : File a seed)
    (witness : Path → HistoryCheckpointGame.W a seed) (y : Path) (inside : y ∈ paths) :
    verifierAt a seed f y (witness y) ↔ accepts seed ⟨a,f.folds,f.running,f.fresh⟩ (strategy a seed f witness) y :=
  accepts_iff a seed f witness y inside

open Exec.IVC.HistoryCausalFile HistoryAdaptiveFork ChosenFile OracleComp in
attribute [local instance] ChosenFile.measure in
open scoped ENNReal in
/-- On each original verified submission, a byte-oracle program supplies the successor
witness for replays of those proof bytes. The finite path sampler’s verifier rejection
rate determines the third-path term. Original runs without a checked submission contribute zero. -/
theorem programmed_stage_loss (a : Application) (seed : List UInt8) (A : File a seed → WitnessProgram a seed)
    (k : ℕ) (submit : OracleComp HistoryCheckpointGame.Source (Option (Submission a seed)))
    (slack n m : ℕ) (τ : ℝ≥0∞) :
    let plan := replayPlan a seed A
    Pr{let b ← (afterSubmit a seed k submit).withQueryLog >>= checkAnswer a seed k submit plan slack n m}[b = true] ≤
      (meanMisses a seed k submit / ((k+1 : ℕ) : ℝ≥0∞) +
        (((k+1 : ℕ) : ℝ≥0∞) * (τ + ((5^64 : ℕ) : ℝ≥0∞)⁻¹) + (1-τ)^m)) +
        meanByteLoss a seed A k submit slack n :=
  Exec.IVC.HistoryCausalFile.stage a seed A k submit slack n m τ

open Exec.IVC.HistoryByteSubmission Exec.IVC.HistoryAddressResume OracleComp in
/-- At deployed Poseidon2 replies, routing every final fold query through the five-word
interface preserves the byte program's result, for every requested byte length. -/
theorem deployed_submitter {α : Type} (a : Application) (seed : List UInt8) (A : Program α) :
    evalWithAnswerFn (deployedSource a seed) (simulateQ (blockReader a seed) A) =
      evalWithAnswerFn (answer (a.lane seed).xof.toFS.oracle) A :=
  deployed_run a seed A

open Exec.IVC.HistoryByteSubmission Exec.IVC.HistoryCausalFile HistoryAdaptiveFork ChosenFile OracleComp in
attribute [local instance] ChosenFile.measure in
open scoped ENNReal in
/-- The same byte program generates the original submission in the complete-block game
and supplies the successor witness on path replays. Each replay checks the original
proof bytes. An absent replay submission supplies the zero witness for that check. -/
theorem byte_submitter_stage_loss (a : Application) (seed : List UInt8) (A : Submitter a seed)
    (k slack n m : ℕ) (τ : ℝ≥0∞) :
    let submit := simulateQ (blockReader a seed) A
    let witnesses := fun _ : File a seed => witnessProgram a seed A
    let plan := replayPlan a seed witnesses
    Pr{let b ← (afterSubmit a seed k submit).withQueryLog >>= checkAnswer a seed k submit plan slack n m}[b = true] ≤
      (meanMisses a seed k submit / ((k+1 : ℕ) : ℝ≥0∞) +
        (((k+1 : ℕ) : ℝ≥0∞) * (τ + ((5^64 : ℕ) : ℝ≥0∞)⁻¹) + (1-τ)^m)) +
        meanByteLoss a seed witnesses k submit slack n :=
  Exec.IVC.HistoryByteSubmission.stage a seed A k slack n m τ

open Exec Exec.IVC.HistoryCheckpointBytes HistoryAdaptiveFork ChosenFile in
/-- The verifier key’s state width determines the statement prefix. The remaining absorb
frames at the final fold request reconstruct the full canonical proof encoding. -/
theorem checkpoint_proof_bytes (a : Application) (seed : List UInt8) (f : File a seed) :
    proofBytes (a.lane seed).dk.cs.w (HistoryAdaptiveFork.checkpoint a seed f) = encodeStackProof f.proof :=
  readback a seed f

open Exec.IVC.HistoryCheckpointBytes Exec.IVC.HistoryByteSubmission Exec.IVC.HistoryCausalFile
  Exec.IVC.HistoryPathFeed Exec.IVC.HistoryAddressResume Exec.IVC.InteractiveGame HistoryAdaptiveFork ChosenFile OracleComp in
attribute [local irreducible] paths in
set_option maxRecDepth 5000 in
/-- A replay may return another file. If it verifies with its successor witness at the
original final request, that witness passes for the original file or the two running
accumulators exhibit a digest collision. Both verifications use the original path oracle. -/
theorem checked_replay_transfer (a : Application) (seed : List UInt8) (f : File a seed)
    {g : File a seed} {w : HistoryCheckpointGame.W a seed} (A : Submitter a seed)
    (left : f.folds < 64) (y : ↥paths)
    (returned : evalWithAnswerFn (answer (pathHash a seed f y.val).toFS.oracle) A = some (g,w))
    (atRequest : HistoryAdaptiveFork.checkpoint a seed f = HistoryAdaptiveFork.checkpoint a seed g)
    (accept : checkedUnder a seed (pathHash a seed f y.val) g w) :
    byteAccepts a seed f (witnessProgram a seed A) y = true ∨
      (f.running ≠ g.running ∧ (a.lane seed).xof.digest f.running = (a.lane seed).xof.digest g.running) :=
  submitter_replay a seed f A left y returned atRequest accept

open Exec.IVC.HistoryCheckpointBytes Exec.IVC.HistoryByteSubmission Exec.IVC.HistoryCausalFile
  HistoryAdaptiveFork ChosenFile OracleComp in
attribute [local instance] ChosenFile.measure in
open scoped ENNReal in
/-- Third-path rejection is charged to replays that fail to return a checked opening
at the original final request with the same running accumulator. This sufficient condition
allows different recorded successors. The loss is averaged on the original run. -/
theorem matching_submitter_loss (a : Application) (seed : List UInt8) (A : Submitter a seed)
    (k slack n m : ℕ) (τ : ℝ≥0∞) :
    let submit := simulateQ (blockReader a seed) A
    let plan := replayPlan a seed (fun _ => witnessProgram a seed A)
    Pr{let b ← (afterSubmit a seed k submit).withQueryLog >>= checkAnswer a seed k submit plan slack n m}[b = true] ≤
      (meanMisses a seed k submit / ((k+1 : ℕ) : ℝ≥0∞) +
        (((k+1 : ℕ) : ℝ≥0∞) * (τ + ((5^64 : ℕ) : ℝ≥0∞)⁻¹) + (1-τ)^m)) +
        meanMissedLoss a seed A k slack n :=
  Exec.IVC.HistoryCheckpointBytes.stage a seed A k slack n m τ

end ProtogaLattice.Claims.HistoryExtraction
