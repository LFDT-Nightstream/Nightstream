import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Requests

/-! # Pointwise agreement between typed checkpoints and v1 transcript requests -/

namespace ProtogaLattice.Claims.Security

open Exec Exec.IVC AdaptiveFoldGame Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint
  Protocols.IVC RoK ChallengeWords HistoryAdaptiveFork.ChosenFile
open scoped BigOperators Classical
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet

open Exec.IVC.InteractiveGame.Checkpoint.Ideal

open Exec.IVC.AdaptiveFoldGame.HistoryFoldCollision

variable (a : Application) (seed : List UInt8) (f : FoldClaim (a.lane seed).types)

theorem ideal_encoding_proof : proofOf (fileTranscript a seed f) = f.proof :=
  Ideal.file_proof a seed f

theorem ideal_encoding_zero : (fileTranscript a seed f).foldPolynomial = 0 :=
  Ideal.file_zero a seed f

theorem ideal_encoding_requests :
    (schedule (fileTranscript a seed f)).map (fun k => (encodeKey (origin a seed f) k,width k)) =
      HistoryFileSchedule.reads a seed f :=
  Ideal.requests a seed f

theorem ideal_encoding_final :
    encodeKey (origin a seed f) (lastKey (fileTranscript a seed f)) = HistoryAdaptiveFork.checkpoint a seed f :=
  Ideal.final_request a seed f

theorem ideal_encoding_shared (g : FoldClaim (a.lane seed).types) (left : f.folds < 64) (right : g.folds < 64)
    (eq : HistoryAdaptiveFork.checkpoint a seed f = HistoryAdaptiveFork.checkpoint a seed g) :
    f.folds = g.folds ∧ f.fresh = g.fresh ∧ f.proof = g.proof ∧
      ((f.running = g.running ∧ lastKey (fileTranscript a seed f) = lastKey (fileTranscript a seed g)) ∨
       (f.running ≠ g.running ∧ (a.lane seed).xof.digest f.running = (a.lane seed).xof.digest g.running)) :=
  Ideal.shared_key a seed f g left right eq

theorem ideal_encoding_programmed (H : Exec.Transcript → ℕ → List UInt8) :
    readPath (decoded H (origin a seed f)) (fileTranscript a seed f) =
      stackTuple (laneChallenges (LaneReplyFork.withOracle (a.lane seed).xof H) (fileStatement a seed f) f.proof) :=
  Ideal.programmed a seed f H

theorem ideal_encoding_path :
    readPath (fileAnswers a seed f) (fileTranscript a seed f) = filePath a seed f :=
  Ideal.file_path a seed f

theorem ideal_encoding_checked (ok : f.Accepted (a.scheme seed) (a.relation seed)) :
    checkedPath (seed := seed) ⟨a,f.folds,f.running,f.fresh⟩ (fileTranscript a seed f)
      (fileAnswers a seed f) :=
  Ideal.file_checked a seed f ok

variable {I : Type} (A : StrategyTree I) (stmt : I → Statement seed)

theorem ideal_encoding_accepts (i : I) (st : stmt i = ⟨a,f.folds,f.running,f.fresh⟩)
    (submission : A.run (deployedTable seed stmt) = (i,fileTranscript a seed f))
    (ok : f.Accepted (a.scheme seed) (a.relation seed)) :
    Accepts A stmt (deployedTable seed stmt) :=
  Ideal.file_accepts a seed f A stmt i st submission ok

end ProtogaLattice.Claims.Security
