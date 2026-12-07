import ProtogaLattice.Proofs.History.Checkpoint.Addresses.Resume
import ProtogaLattice.Proofs.History.Submission.ChosenFile

/-! # Gamma replay for a v1 fold file and its adaptive submitter -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryGammaReplay

open HistoryAdaptiveFork.ChosenFile HistoryFoldCollision in

theorem programmed_gamma (a : Application) (seed : List UInt8) (f : File a seed) (z : Fq2 Params.v1Modulus 2) :
    let X := (a.lane seed).xof
    let st := fileStatement a seed f
    laneChallenges (LaneReplyFork.fork X LaneGammaFork.request (LaneGammaFork.before X st) (LaneGammaFork.reply z)) st f.proof =
      {laneChallenges X st f.proof with γ := z} :=
  LaneGammaFork.challenges (a.lane seed).xof (fileStatement a seed f) f.proof (by decide) z

open Exec.IVC.HistoryAddressResume OracleComp HistoryAdaptiveFork.ChosenFile HistoryFoldCollision in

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
  saved_replay (a.lane seed).xof.toFS.oracle LaneGammaFork.request
    (LaneGammaFork.before (a.lane seed).xof (fileStatement a seed f)) (LaneGammaFork.reply z) A

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryGammaReplay
