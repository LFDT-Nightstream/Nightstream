import ProtogaLattice.Proofs.History.Checkpoint.Replay.Probes.Capture

/-! # Lookup and replay at a recorded checkpoint -/

namespace ProtogaLattice.Claims.HistoryExtraction

open Exec.IVC.AdaptiveFoldGame

open Exec.IVC.CheckpointCapture Exec.IVC.HistoryByteSubmission Exec.IVC.HistoryAddressResume
  Exec.IVC.HistoryJointOracle HistoryAdaptiveFork.ChosenFile OracleComp in
/-- The driver runs the submitter and verifier, takes the final address from their log, and
uses the logged replies to recover the continuation before its first affected read. For a checked
original submission, the branch returns exactly the result of a fresh run under the replay oracle.
The base calls are the original log followed by the uncached suffix calls. -/
theorem original_checkpoint_replay (a : Application) (seed : List UInt8) (A : Submitter a seed)
    (row : Submission a seed) (x : Exec.IVC.HistoryRawPayload.Input)
    (got : evalWithAnswerFn (answer (a.lane seed).xof.toFS.oracle) (checked a seed A) = some row) :
    let H := (a.lane seed).xof.toFS.oracle
    let G := Exec.IVC.HistoryRawPath.oracle a seed row.1 x.1 x.2
    let tr := HistoryAdaptiveFork.checkpoint a seed row.1
    let A' := checked a seed A
    let log := runLog (answer H) A'
    let prior := log.takeWhile (fun e => !Exec.IVC.CheckpointCapture.target tr e.1.1)
    let run := originalReplay a seed A x
    evalWithAnswerFn (answer H) run = some (row,evalWithAnswerFn (answer G) A') ∧
      runLog (answer G) A' = prior ++ (runLog (answer G) A').drop prior.length ∧
      runLog (answer H) run = log ++ ((runLog (answer G) A').drop prior.length).filterMap
        (Exec.IVC.CheckpointObserved.uncached H (Exec.IVC.CheckpointObserved.lookup tr x)) :=
  original_branch a seed A row x got

open Exec.IVC.CheckpointUniform HistoryAdaptiveFork.ChosenFile in
/-- One finite lookup machine serves all complete 33-read checkpoints, with one control bound
and input-dependent time. Every v1 fold file supplies such a job. A query returns its exact raw
reply row on a hit and an empty list on a miss. -/
theorem uniform_checkpoint_lookup : TimedLookup ∧
    ∀ (a : Application) (seed : List UInt8) (f : File a seed) (p : Exec.IVC.CheckpointScan.Request),
      output (fileJob a seed f p) = (Exec.IVC.HistoryRawRoute.lookup a seed f p.2 p.1).getD [] :=
  files

open scoped Exec.IVC.CheckpointScan Exec.IVC.CheckpointExpand in
open Exec.IVC.CheckpointParser HistoryAdaptiveFork.ChosenFile in
/-- The machine reads the query key, the full observed checkpoint key, and the prepared reply bytes.
For an exact file checkpoint it returns the matching raw reply row or an empty list on a miss.
Its transition bound includes parsing the two keys, constructing the address table and searching it. -/
theorem observed_checkpoint_lookup (a : Application) (seed : List UInt8) (f : File a seed)
    (observed : Exec.Transcript) (hit : observed = HistoryAdaptiveFork.checkpoint a seed f) :
    Exec.IVC.LaneCost.ByteTime.Timed (parseControl + expandControl + 6)
      (fun p => parseTime observed p.1 + finishTime (Exec.IVC.CheckpointObserved.records observed) p + 2)
      (input observed) (fun p => (Exec.IVC.CheckpointObserved.lookup observed p.2 p.1).getD []) :=
  lookup a seed f observed hit

open Exec.IVC.CheckpointObserved Exec.IVC.HistoryAddressResume OracleComp in
/-- The full transcript ending in the final request determines the replay addresses for every file with that checkpoint.
An adaptive byte-oracle program gets the file replay's result. Its base log contains exactly
the uncached reads, in order, with their original base replies. -/
theorem observed_checkpoint_replay {α : Type} (a : Application) (seed : List UInt8)
    (f : HistoryAdaptiveFork.ChosenFile.File a seed) (observed : Exec.Transcript) (x : Exec.IVC.HistoryRawPayload.Input)
    (A : OracleComp Exec.IVC.HistoryAddressResume.Spec α) (atFile : observed = HistoryAdaptiveFork.checkpoint a seed f) :
    let H := (a.lane seed).xof.toFS.oracle
    let G := Exec.IVC.HistoryRawPath.oracle a seed f x.1 x.2
    let table := lookup observed x
    let run := simulateQ (handler table) A
    evalWithAnswerFn (answer H) run = evalWithAnswerFn (answer G) A ∧
      runLog (answer H) run = (runLog (answer G) A).filterMap (uncached H table) :=
  replay a seed f observed x A atFile

open scoped Exec.IVC.CheckpointScan in
open Exec.IVC.CheckpointExpand HistoryAdaptiveFork.ChosenFile in
/-- Given the framed query key in forward order, the indexed and framed transcript segments, and
the reply payload, one machine builds the table and returns the matching row or an empty list. -/
theorem fixed_checkpoint_preparation (a : Application) (seed : List UInt8) (f : File a seed) :
    let ds := segments a seed f
    Exec.IVC.LaneCost.ByteTime.Timed expandControl (fun p : Exec.IVC.CheckpointScan.Request =>
      cost (Exec.IVC.HistoryRouteMatch.key p.1) ds +
        (2 * (Exec.IVC.HistoryRouteMatch.key p.1).length + (Exec.IVC.CheckpointScan.table (expand [] ds)).length + 7) + 2)
      (input a seed f) (fun p => (Exec.IVC.HistoryRawRoute.lookup a seed f p.2 p.1).getD []) :=
  lookup a seed f

open Exec.IVC.CheckpointScan in
/-- Starting with one framed query, all scheduled address records and the prepared reply payload,
the machine returns the matching raw row or an empty list. The bound counts TM2 transitions. -/
theorem fixed_checkpoint_lookup (a : Application) (seed : List UInt8) (f : HistoryAdaptiveFork.ChosenFile.File a seed) :
    let addresses := Exec.IVC.HistoryRawRoute.addresses a seed f
    Exec.IVC.LaneCost.ByteTime.Timed scanControl
      (fun (p : Request) => 2 * (Exec.IVC.HistoryRouteMatch.key p.1).length + (table (scheduled addresses)).length + 7)
      (input addresses) (fun p => (Exec.IVC.HistoryRawRoute.lookup a seed f p.2 p.1).getD []) ∧
    ∀ p : Request, decodeRow ((Exec.IVC.HistoryRawRoute.lookup a seed f p.2 p.1).getD []) =
      Exec.IVC.HistoryRawRoute.lookup a seed f p.2 p.1 :=
  fixed_file a seed f

open Exec.IVC.HistoryRouteMatch Exec.IVC.LaneCost in
/-- The tape holds the framed query and candidate keys, a valid row index and the prepared replies.
The machine returns that row on full transcript equality or an empty list on mismatch. -/
theorem fixed_checkpoint_candidate : ByteTime.Timed
    (Protocols.IVC.controlSize program.tm + Protocols.IVC.controlSize dispatch.tm + 6)
    (fun p => 2 * (key p.query).length + (key p.candidate).length + 8) input outcome :=
  Exec.IVC.HistoryRouteMatch.read

open Exec Exec.IVC.HistoryRawRoute Exec.IVC.HistoryAddressResume HistoryAdaptiveFork.ChosenFile OracleComp in
/-- For every transcript and requested length, the depth lookup followed by exact address equality
returns the original raw-oracle answer and logs exactly the base reads required by the cache. -/
theorem fixed_checkpoint_route (a : Application) (seed : List UInt8) (f : File a seed)
    (x : Exec.IVC.HistoryRawPayload.Input) (tr : Exec.Transcript) (n : ℕ) :
    let H := (a.lane seed).xof.toFS.oracle
    let table := Exec.IVC.HistoryRawRoute.lookup a seed f x
    let run := handler table (tr,n)
    evalWithAnswerFn (answer H) run = Exec.IVC.HistoryRawPath.oracle a seed f x.1 x.2 tr n ∧
      runLog (answer H) run = (if cachedRead table (tr,n) then [] else [⟨(tr,n),H tr n⟩]) :=
  Exec.IVC.HistoryRawRoute.query a seed f x tr n

end ProtogaLattice.Claims.HistoryExtraction
