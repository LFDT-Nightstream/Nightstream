import ProtogaLattice.Proofs.History.Checkpoint.Block.Chronology
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Cost.ReplyWidth

/-! # Final replies on the deployed permutation -/

namespace ProtogaLattice.Claims.HistoryFinalFork

open Exec.IVC.AdaptiveFoldGame

open Exec.IVC.CheckpointReplyWidth Exec.IVC.CheckpointOneFold Exec.IVC.CheckpointOpeningLoss
  HistoryAdaptiveFork.ChosenFile in
/-- Every scheduled v1 verifier read asks for the width specified by its transcript operation.
On the deployed oracle and across the eight ideal tables over that base, capping reads at the
operation's width preserves every observable reply, including requests from an adaptive submitter. -/
theorem fold_reply_widths (a : Application) (seed : List UInt8) (stat : Stat) :
    let H := (a.lane seed).xof.toFS.oracle
    (∀ (f : File a seed), ∀ q ∈ HistoryFileSchedule.reads a seed f, ScheduledWidth q) ∧
      capped H = H ∧ allTables a seed (finalMean a seed (fun G => stat (capped G))) H =
        allTables a seed (finalMean a seed stat) H :=
  deployed_and_ideal a seed stat

open Exec.IVC.HistoryAddressResume Exec.IVC.HistoryByteSubmission HistoryAdaptiveFork.ChosenFile
  OracleComp in
/-- A submitter can compare its final reply to the public deployed value before releasing the
file. A returned row incurs one additional 40-byte request. The original checked result is
preserved. This extractor returns no pair on every retry tape. The comparison is evaluated functionally, without a TM2 cost bound. -/
theorem deployed_final_reply_check (a : Application) (seed : List UInt8) (A : Submitter a seed)
    (b : Exec.IVC.HistoryRawPath.Blocks) (n : ℕ) (xs : Retry.Tape Exec.IVC.CheckpointFinalEntry.Words n) :
    let H := (a.lane seed).xof.toFS.oracle
    let pinned := Exec.IVC.CheckpointFinalPin.guarded a seed H A
    runLog (answer H) pinned = runLog (answer H) A ++ ((evalWithAnswerFn (answer H) A).toList.map fun r =>
      let k := HistoryAdaptiveFork.checkpoint a seed r.1
      (⟨(k,40),H k 40⟩ : (q : Exec.IVC.HistoryAddressResume.Spec.Domain) × Exec.IVC.HistoryAddressResume.Spec.Range q)) ∧
    evalWithAnswerFn (answer H) (Exec.IVC.CheckpointReportFork.validate a seed id pinned) =
      evalWithAnswerFn (answer H) (Exec.IVC.CheckpointReportFork.validate a seed id A) ∧
      (evalWithAnswerFn (answer H) (Exec.IVC.CheckpointFinalFork.fork a seed id pinned n xs)).1 = none ∧
      Exec.IVC.CheckpointOneFold.recovered a seed pinned b n xs H = 0 :=
  Exec.IVC.CheckpointFinalPin.deployed a seed A b n xs

open Exec.IVC.CheckpointPermutation OracleComp in
/-- A prover may request transcript bytes and call the forward block function directly.
Evaluating both through one block function reproduces the mixed program's output and
expands its entire query log into the ordered block inputs and answers. -/
theorem fold_permutation_trace (a : Application) (seed : List UInt8) (P : Exec.IVC.CheckpointPermutation.Block → Exec.IVC.CheckpointPermutation.Block)
    {α : Type} (A : OracleComp Mixed α) :
    let H := Exec.Duplex.oracle ⟨P⟩ (tag a seed)
    let low := simulateQ (lower a seed) A
    evalWithAnswerFn (answers P) low = evalWithAnswerFn (mixedAnswers H P) A ∧
      (runLog (answers P) low).map (fun e => (e.1,e.2)) =
        (runLog (mixedAnswers H P) A).flatMap fun e => rawTrace a seed P e.1 :=
  mixed a seed P A

open Exec.IVC.CheckpointPermutation OracleComp in
/-- Bound forward block calls along the actual execution, charging each explicit block call
and the transcript operations replayed for each byte request. -/
theorem fold_permutation_calls (a : Application) (seed : List UInt8) (P : Exec.IVC.CheckpointPermutation.Block → Exec.IVC.CheckpointPermutation.Block)
    {α : Type} (A : OracleComp Mixed α) :
    (runLog (answers P) (simulateQ (lower a seed) A)).length ≤
      ((runLog (mixedAnswers (Exec.Duplex.oracle ⟨P⟩ (tag a seed)) P) A).map (fun e => callBound e.1)).sum :=
  calls a seed P A

open Exec.IVC.CheckpointPermutation HistoryAdaptiveFork.ChosenFile OracleComp in
/-- When both sides of the final-reply check derive their bytes through the same forward
block function, the check preserves the producer's result for every choice of that function. -/
theorem consistent_final_reply_check (a : Application) (seed : List UInt8) (P : Exec.IVC.CheckpointPermutation.Block → Exec.IVC.CheckpointPermutation.Block)
    (A : OracleComp Mixed (Option (Submission a seed))) :
    evalWithAnswerFn (answers P) (simulateQ (lower a seed) (guard a seed A)) =
      evalWithAnswerFn (answers P) (simulateQ (lower a seed) A) :=
  guard_value a seed P A

open Exec.IVC.CheckpointFinalBlock Exec.IVC.CheckpointPermutation HistoryAdaptiveFork.ChosenFile in
/-- The two final requests for the submitted file serialize words 0–4 and 5–9 of the same
block answer, including when the caller requests a shorter byte prefix. -/
theorem final_challenges_share_block (P : Block → Block) (a : Application) (seed : List UInt8)
    (f : File a seed) :
    let pp := tag a seed
    let out := P (input P pp (beforeF a seed f) (Exec.RqC.encodeVec f.proof.F))
    (∀ n, Exec.Duplex.oracle ⟨P⟩ pp (alphaAddress a seed f) n =
      (Exec.Duplex.bytesOfElems (List.ofFn (alphaWords out))).take n) ∧
    (∀ n, Exec.Duplex.oracle ⟨P⟩ pp (HistoryAdaptiveFork.checkpoint a seed f) n =
      (Exec.Duplex.bytesOfElems (List.ofFn (finalWords out))).take n) :=
  file_replies P a seed f

open Exec.IVC.CheckpointFinalBlock Exec.IVC.CheckpointPermutation HistoryAdaptiveFork.ChosenFile in
/-- If the final block input is fresh and the replacement output is absent from the exposed log,
transposing the outputs preserves the recorded computation and alpha bytes and replaces the final words. -/
theorem final_block_replay (a : Application) (seed : List UInt8) (f : File a seed)
    {α : Type} (p : Equiv.Perm Block) (A : RoK.OracleComp Block Block α) (y : Words)
    (fresh : finalInput a seed f p ∉ (prefixLog a seed f p A).map Prod.fst)
    (free : withFinal (p (finalInput a seed f p)) y ∉ (prefixLog a seed f p A).map Prod.snd) :
    let pp := tag a seed
    let q := retryPerm p (finalInput a seed f p) y
    A.run q = A.run p ∧ A.trace q = A.trace p ∧
    (∀ n, Exec.Duplex.oracle ⟨q⟩ pp (alphaAddress a seed f) n = Exec.Duplex.oracle ⟨p⟩ pp (alphaAddress a seed f) n) ∧
    (∀ n, Exec.Duplex.oracle ⟨q⟩ pp (HistoryAdaptiveFork.checkpoint a seed f) n =
      (Exec.Duplex.bytesOfElems (List.ofFn y)).take n) :=
  replay_file a seed f p A y fresh free

open Exec.IVC.CheckpointFinalBlock Exec.IVC.CheckpointPermutation Finset Fintype in
open scoped BigOperators in
/-- For a fixed output and exposed log, bound the probability that five uniform replacement
words reuse an exposed answer or decode to the same ring challenge. -/
theorem final_block_exclusions (b : Block) (h : List (Block × Block)) :
    (𝔼 y : Words, if withFinal b y ∈ h.map Prod.snd ∨
      Exec.IVC.CheckpointFinalEntry.decode y = Exec.IVC.CheckpointFinalEntry.decode (finalWords b) then (1:ℝ) else 0) ≤
      h.length / (Params.v1Modulus : ℝ)^5 + (1+1/2^171)/5^64 :=
  retry_excluded b h

open Exec Exec.IVC.CheckpointFinalBlock Exec.IVC.CheckpointPermutation Exec.IVC.CheckpointBlockExposure
  HistoryFoldCollision Exec.IVC.HistoryCheckpointBytes HistoryAdaptiveFork.ChosenFile
  OracleComp OracleSpec RoK.SelectedCheckpoint in
/-- From the submitted file and its checked witness, locate the first primitive query of the final block.
When the full trace avoids capacity collisions, every call used to derive that input is already in its
prefix. A consistent permutation preserves that input. Its resumed suffix returns its own full run's result and trace. -/
theorem accepted_block_checkpoint (a : Application) (seed : List UInt8) (p : Equiv.Perm Block)
    (A : OracleComp Mixed (Option (Submission a seed))) (r : Submission a seed)
    (returned : evalWithAnswerFn (answers p) (simulateQ (lower a seed) A) = some r)
    (accepted : checkedUnder a seed (LaneReplyFork.withOracle (a.lane seed).xof
      (Duplex.oracle ⟨p⟩ (tag a seed))) r.1 r.2) :
    let B := simulateQ (lower a seed) (guard a seed (verified a seed A))
    let x := finalInput a seed r.1 p
    let pp := tag a seed
    let tr := (absorbProgram pp (beforeF a seed r.1) (RqC.encodeVec r.1.proof.F)).trace p
    ¬ RoK.TraceEscapes (RoK.capEsc {Duplex.rootOf pp}) [] ((forward B).trace (RoK.PermQuery.answer p)) →
    ∃ s : Site Block (Option (Submission a seed)),
      (inspect x (forward B) []).run (RoK.PermQuery.answer p) = .found s ∧
      RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ (∀ e ∈ tr, e ∈ s.before) ∧
      (s.next (p x)).run (RoK.PermQuery.answer p) = some r ∧
      ∀ q : Equiv.Perm Block, RoK.Agrees q s.before →
        finalInput a seed r.1 q = x ∧
        evalWithAnswerFn (answers q) B = (s.next (q x)).run (RoK.PermQuery.answer q) ∧
        (forward B).trace (RoK.PermQuery.answer q) =
          s.before.reverse.map forwardEntry ++ (.inl x,q x) :: (s.next (q x)).trace (RoK.PermQuery.answer q) :=
  Exec.IVC.CheckpointBlockChronology.accepted_history a seed p A r returned accepted

open Exec.IVC.CheckpointPermutation Exec.IVC.CheckpointBlockExposure HistoryAdaptiveFork.ChosenFile
  OracleComp Finset Fintype in
open scoped Classical in
/-- For a uniform permutation, bound the capacity escape event of the complete checked producer
and its final read using the primitive query bound of that program. -/
theorem final_checkpoint_capacity (a : Application) (seed : List UInt8)
    (A : OracleComp Mixed (Option (Submission a seed))) (calls : ℕ) :
    let B := forward (simulateQ (lower a seed) (guard a seed (verified a seed A)))
    B.QueryBound calls → calls ≤ Params.v1Modulus^12 →
    ((Finset.univ.filter (fun p : Equiv.Perm Block => RoK.TraceEscapes (RoK.capEsc {Exec.Duplex.rootOf (tag a seed)})
      [] (B.trace (RoK.PermQuery.answer p)))).card : ℚ) / (Fintype.card Block).factorial ≤
      ((calls^2 + calls : ℕ) : ℚ) / (Params.v1Modulus^4-1 : ℕ) :=
  Exec.IVC.CheckpointBlockChronology.checked_capacity a seed A calls

end ProtogaLattice.Claims.HistoryFinalFork
