import ProtogaLattice.Proofs.History.Checkpoint.Block.Identities
import ProtogaLattice.Proofs.History.Checkpoint.Block.Opening
import ProtogaLattice.Proofs.History.Checkpoint.Sampling.Yield

/-! # Opening evidence returned by finite-bit checkpoint retries -/

namespace ProtogaLattice.Exec.IVC.CheckpointBlockSampling
open Exec.IVC.CheckpointBlockLeaf Exec.IVC.CheckpointBlockMatch
open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile
open CheckpointBlockChosen CheckpointBlockFamily CheckpointBlockVisit CheckpointBlockWork
  CheckpointBlockExposure CheckpointFinalBlock CheckpointPermutation CheckpointBlockSampling
  CheckpointBlockYield CheckpointUnusedSampler HistoryByteSubmission CheckpointSupport HistoryFoldCollision
open OracleSpec OracleComp RoK.SelectedCheckpoint Math Protocols Protocols.IVC Finset Fintype
open scoped Matrix BigOperators

theorem sampled_attempt_openings (a : Application) (seed : List UInt8) (A : OracleComp Mixed (Option (Submission a seed))) (r : Submission a seed)
    (s : Site Block (Option (Submission a seed))) (p : Completion s.before)
    (one : evalWithAnswerFn (answers p.val) (simulateQ (lower a seed) (verified a seed A)) = some r)
    (clean : Clean a seed (guardedRun a seed A) p.val)
    (site : (inspect (finalInput a seed r.1 p.val) (forward (guardedRun a seed A)) []).run
      (RoK.PermQuery.answer p.val) = .found s)
    (fresh : finalInput a seed r.1 p.val ∉ s.before.map Prod.fst)
    (room : s.before.length < Params.v1Modulus^5) (slack n : ℕ)
    (bits : Retry.Tape (BitTrial (key (finalInput a seed r.1 p.val) s.before p) s.before slack) n)
    (q : World) (t : Submission a seed)
    (hit : sampledAttempt p fresh room (report a seed (finalInput a seed r.1 p.val) s.next s.before) slack n bits = some (q,t)) :
    let l := CheckpointLeaf.read a seed (leafOracle a seed p.val) r
    let v := CheckpointLeaf.read a seed (leafOracle a seed q) t
    let w := interpolate l.1 v.1 l.2 v.2
    let M := (a.lane seed).key.map RqC.toRq
    (Bounded a seed r.1 l ∧ Bounded a seed r.1 v ∧
      M *ᵥ w.1 = (fun i => RqC.toRq (r.1.running.cm i)) ∧ M *ᵥ w.2 = (fun i => RqC.toRq (r.1.fresh.1 i))) ∨
      (r.1.running ≠ t.1.running ∧ (a.lane seed).xof.digest r.1.running = (a.lane seed).xof.digest t.1.running) :=
  CheckpointBlockOpening.attempt_leaf a seed A r s p one clean site fresh room n _ q t hit

open CheckpointRoundCausal CheckpointJointSum

theorem sampled_attempt_identities (a : Application) (seed : List UInt8) (A : OracleComp Mixed (Option (Submission a seed))) (r : Submission a seed)
    (s : Site Block (Option (Submission a seed))) (p : Completion s.before)
    (one : evalWithAnswerFn (answers p.val) (simulateQ (lower a seed) (verified a seed A)) = some r)
    (clean : Clean a seed (guardedRun a seed A) p.val)
    (site : (inspect (finalInput a seed r.1 p.val) (forward (guardedRun a seed A)) []).run
      (RoK.PermQuery.answer p.val) = .found s)
    (fresh : finalInput a seed r.1 p.val ∉ s.before.map Prod.fst)
    (room : s.before.length < Params.v1Modulus^5) (slack n : ℕ)
    (bits : Retry.Tape (BitTrial (key (finalInput a seed r.1 p.val) s.before p) s.before slack) n)
    (q : World) (t : Submission a seed)
    (hit : sampledAttempt p fresh room (report a seed (finalInput a seed r.1 p.val) s.next s.before) slack n bits = some (q,t)) :
    let H := leafOracle a seed p.val
    let G := leafOracle a seed q
    let w := CheckpointPredecessor.candidate (CheckpointLeaf.read a seed H r) (CheckpointLeaf.read a seed G t)
    let c := ch a seed H r.1
    let row := fun b : Bool => witnessRow a seed H r.1 (if b then w.2 else w.1) b
    CheckpointTerminalRows.DigestCollision a seed r.1 t.1 ∨
      ∀ b : Bool, (row b 0 + c.σ.toRq * row b 1) +
        c.αF.toRq * (c.δ.toRq * row b 1 - (if b then 0 else (r.1.proof.F 0).toRq)) = 0 :=
  CheckpointBlockIdentities.attempt_identities a seed A r s p one clean site fresh room n _ q t hit

end ProtogaLattice.Exec.IVC.CheckpointBlockSampling
