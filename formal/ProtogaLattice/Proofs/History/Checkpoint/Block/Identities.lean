import ProtogaLattice.Proofs.History.Checkpoint.Block.Opening
import ProtogaLattice.Proofs.History.Checkpoint.Block.Prior
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Branches.TwoWorld

/-! # Fold residual identities from a successful adaptive final-block retry -/

namespace ProtogaLattice.Exec.IVC.CheckpointBlockIdentities
open CheckpointBlockChosen
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision
open CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockVisit CheckpointBlockFamily CheckpointBlockLeaf
open OracleSpec OracleComp RoK.SelectedCheckpoint
open HistoryByteSubmission CheckpointSupport Math Protocols Protocols.IVC
open CheckpointFoldResidual CheckpointJointSum CheckpointRoundCausal CheckpointBlockPrior

variable (a : Application) (seed : List UInt8)

theorem attempt_identities (A : OracleComp Mixed (Option (Submission a seed))) (r : Submission a seed)
    (s : Site Block (Option (Submission a seed))) (p : Completion s.before)
    (one : evalWithAnswerFn (answers p.val) (simulateQ (lower a seed) (verified a seed A)) = some r)
    (clean : Clean a seed (guardedRun a seed A) p.val)
    (site : (inspect (finalInput a seed r.1 p.val) (forward (guardedRun a seed A)) []).run
      (RoK.PermQuery.answer p.val) = .found s)
    (fresh : finalInput a seed r.1 p.val ∉ s.before.map Prod.fst)
    (room : s.before.length < Params.v1Modulus^5) (n : ℕ)
    (xs : Retry.Tape (UnusedWords (key (finalInput a seed r.1 p.val) s.before p) s.before) n)
    (q : World) (t : Submission a seed)
    (hit : attempt p fresh room (report a seed (finalInput a seed r.1 p.val) s.next s.before) n xs = some (q,t)) :
    let H := leafOracle a seed p.val
    let G := leafOracle a seed q
    let w := CheckpointPredecessor.candidate (CheckpointLeaf.read a seed H r) (CheckpointLeaf.read a seed G t)
    let c := ch a seed H r.1
    let row := fun b : Bool => witnessRow a seed H r.1 (if b then w.2 else w.1) b
    CheckpointTerminalRows.DigestCollision a seed r.1 t.1 ∨
      ∀ b : Bool, (row b 0 + c.σ.toRq * row b 1) +
        c.αF.toRq * (c.δ.toRq * row b 1 - (if b then 0 else (r.1.proof.F 0).toRq)) = 0 := by
  obtain ⟨whole,_,agree,key,alpha,diff⟩ := CheckpointBlockOpening.attempt_match a seed A r s p
    one clean site fresh room n xs q t hit
  apply two_world_identities a seed _ _ r t (verified_check a seed p.val A r one)
    (verified_check a seed q A t whole) key
  · rw [leaf_challenge,leaf_challenge]
    exact fun eq => diff (RqC.toRq_injective eq)
  · intro run
    exact matched_challenges a seed p.val q A r t s one whole clean site agree key run alpha

end ProtogaLattice.Exec.IVC.CheckpointBlockIdentities
