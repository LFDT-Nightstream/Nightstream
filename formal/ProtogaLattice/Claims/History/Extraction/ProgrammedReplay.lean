import ProtogaLattice.Proofs.History.Checkpoint.Replay.Gamma.Replay
import ProtogaLattice.Proofs.History.Checkpoint.Replay.TableResume

/-! # Programmed queries and gamma replay -/

namespace ProtogaLattice.Claims.HistoryExtraction

open Exec.IVC.AdaptiveFoldGame

open Exec Exec.IVC.HistoryTableResume Exec.IVC.HistoryAddressResume Exec.IVC.InteractiveGame
  HistoryAdaptiveFork.ChosenFile HistoryFoldCollision OracleComp in
set_option maxRecDepth 5000 in
/-- Once the path replies have been prepared, the fixed file's challenge pass reads all
33 answers locally. Table preparation and verifier execution carry separate time costs. -/
theorem programmed_reads_local (a : Application) (seed : List UInt8) (f : File a seed) (y : Path) :
    let X := (a.lane seed).xof
    let A := Exec.IVC.HistoryChallengeSchedule.run X (fileStatement a seed f) f.proof
    (runLog (answer X.toFS.oracle) (simulateQ (handler (pathCache a seed f y)) A)).length = 0 :=
  verified_reads_local a seed f y

open Exec.IVC.HistoryTableResume Exec.IVC.HistoryAddressResume Exec.IVC.HistoryPathFeed
  Exec.IVC.InteractiveGame HistoryAdaptiveFork.ChosenFile OracleComp in
set_option maxRecDepth 5000 in
/-- For the fixed file, save the adaptive submitter before its first query to any scheduled
address. Changing the interactive path reuses that prefix and charges each suffix read
at an uncached address or longer than its cached reply. -/
theorem programmed_prover_replay {α : Type} (a : Application) (seed : List UInt8) (f : File a seed)
    (y : Path) (A : OracleComp Exec.IVC.HistoryAddressResume.Spec α) :
    let H := (a.lane seed).xof.toFS.oracle
    let targets := fun tr => ((HistoryFileSchedule.reads a seed f).map Prod.fst).contains tr
    let saved := save H targets A
    let cached := pathCache a seed f y
    let G := (pathHash a seed f y).toFS.oracle
    let branch := simulateQ (handler cached) saved.2
    evalWithAnswerFn (answer H) branch = evalWithAnswerFn (answer G) A ∧
      saved.1 = (runLog (answer H) A).takeWhile (fun e => !targets e.1.1) ∧
      runLog (answer G) A = saved.1 ++ runLog (answer G) saved.2 ∧
      (runLog (answer H) branch).length = ((runLog (answer G) saved.2).filter (fun e => !cachedRead cached e.1)).length :=
  path_replay a seed f y A

open Exec HistoryAdaptiveFork.ChosenFile HistoryFoldCollision in
/-- Replacing the exact pre-message gamma reply in the byte oracle gives the chosen
extension-field element and preserves every other challenge for the same proof bytes. -/
theorem programmed_gamma (a : Application) (seed : List UInt8) (f : File a seed) (z : Fq2 Params.v1Modulus 2) :
    let X := (a.lane seed).xof
    let st := fileStatement a seed f
    laneChallenges (LaneReplyFork.fork X LaneGammaFork.request (LaneGammaFork.before X st) (LaneGammaFork.reply z)) st f.proof =
      {laneChallenges X st f.proof with γ := z} :=
  HistoryGammaReplay.programmed_gamma a seed f z

open Exec Exec.IVC.HistoryAddressResume OracleComp HistoryAdaptiveFork.ChosenFile HistoryFoldCollision in
/-- The checkpoint runs the base oracle up to the first gamma read, or through completion
if there is none. Each resumed suffix calls it once per read except at that address for up to 16 bytes. -/
theorem gamma_prover_replay {α : Type} (a : Application) (seed : List UInt8) (f : File a seed)
    (A : OracleComp Exec.IVC.HistoryAddressResume.Spec α) (z : Fq2 Params.v1Modulus 2) :
    let X := (a.lane seed).xof
    let H := X.toFS.oracle
    let p := LaneGammaFork.before X (fileStatement a seed f)
    let op := LaneGammaFork.request
    let bytes := LaneGammaFork.reply z
    let G := LaneReplyFork.program op H p bytes
    let saved := Exec.IVC.HistoryAddressResume.checkpoint H (p ++ [op]) A
    let prior := saved.1
    let rest := saved.2
    let rerun := simulateQ (simulateReply op p bytes) rest
    evalWithAnswerFn (answer H) rerun = evalWithAnswerFn (answer G) A ∧
      prior = (runLog (answer H) A).takeWhile (fun e => decide (e.1.1 ≠ p ++ [op])) ∧
      runLog (answer G) A = prior ++ runLog (answer G) rest ∧
      (runLog (answer H) rerun).length =
        ((runLog (answer G) rest).filter (fun e => !localRead op p (width := 16) e.1)).length :=
  HistoryGammaReplay.gamma_prover_replay a seed f A z

end ProtogaLattice.Claims.HistoryExtraction
