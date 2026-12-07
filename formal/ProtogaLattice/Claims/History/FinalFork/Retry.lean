import ProtogaLattice.Proofs.History.Checkpoint.Block.Emulate
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Four.Experiment
import ProtogaLattice.Proofs.History.Checkpoint.Sampling.Opening

/-! # Fixed-block retries and adaptive openings -/

namespace ProtogaLattice.Claims.HistoryFinalFork

open Exec.IVC.AdaptiveFoldGame

open Exec.IVC.CheckpointBlockVisit Exec.IVC.CheckpointPermutation Finset Fintype in
open scoped BigOperators in
/-- For a fixed recorded prefix and fresh input, average over uniform permutations extending the prefix.
Retries preserve the eleven retained coordinates and sample unused five-word alternatives. Both loss
and work are weighted by acceptance of the original run. The test can depend on the whole permutation. -/
theorem fixed_block_retry {x : Block} {h : List (Block × Block)} (p₀ : Completion h)
    (fresh : x ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^5)
    (accept : Equiv.Perm Block → Bool) (n : ℕ) :
    (𝔼 p, fixedMiss fresh room accept n p) ≤ loss h.length n ∧
    (𝔼 p, fixedRuns fresh room accept n p) ≤ 1 :=
  fixedRetry p₀ fresh room accept n

open Exec Exec.IVC.CheckpointBlockWork Exec.IVC.CheckpointFinalBlock Exec.IVC.CheckpointPermutation
  Exec.IVC.CheckpointBlockExposure Exec.IVC.HistoryCheckpointBytes HistoryAdaptiveFork.ChosenFile
  OracleComp RoK.SelectedCheckpoint in
/-- Count primitive calls to locate the returned file's first final-block query, including the reads
needed to derive its input. For a consistent alternative, charge the exact length of its resumed suffix. -/
theorem accepted_checkpoint_work (a : Application) (seed : List UInt8) (p : Equiv.Perm Block) (A : OracleComp Mixed (Option (Submission a seed)))
    (r : Submission a seed) (returned : evalWithAnswerFn (answers p) (simulateQ (lower a seed) A) = some r)
    (accepted : checkedUnder a seed (LaneReplyFork.withOracle (a.lane seed).xof
      (Duplex.oracle ⟨p⟩ (tag a seed))) r.1 r.2) :
    let B := simulateQ (lower a seed) (guard a seed (verified a seed A))
    let x := finalInput a seed r.1 p
    let cost := fun q => mixedCost a seed q A
    ∃ s : Site Block (Option (Submission a seed)),
      (replayFile a seed A).run (RoK.PermQuery.answer p) = some (x,.found s) ∧
      ((replayFile a seed A).trace (RoK.PermQuery.answer p)).length ≤ 2 * cost p + inputCalls a seed r.1 ∧
      ∀ q : Equiv.Perm Block, RoK.Agrees q s.before →
        s.before.length + (1 + ((s.next (q x)).trace (RoK.PermQuery.answer q)).length) =
          (runLog (answers q) B).length ∧ (runLog (answers q) B).length ≤ cost q :=
  accepted_cost a seed p A r returned accepted

open Exec.IVC.CheckpointBlockLeaf Exec.IVC.CheckpointBlockMatch
open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile
open CheckpointBlockChosen CheckpointBlockFamily CheckpointBlockVisit CheckpointBlockWork
  CheckpointBlockExposure CheckpointFinalBlock CheckpointPermutation CheckpointBlockSampling
  CheckpointBlockYield CheckpointUnusedSampler HistoryByteSubmission CheckpointSupport HistoryFoldCollision
open OracleSpec OracleComp RoK.SelectedCheckpoint Math Protocols Protocols.IVC Finset Fintype
open scoped Matrix BigOperators

/-- Lower bound on pair recovery from the original checked run over a uniform permutation, using
up to n retries with finite random bit tapes at the checkpoint selected by the returned file. -/
theorem adaptive_block_pair_yield (a : Application) (seed : List UInt8) (A : Producer a seed) (N n slack : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, accepted a seed A p) - (capacityLoss N + N * loss N n + n * (1/2^slack)) ≤
      (𝔼 p : World, sampledRecovered a seed A p slack n) :=
  sampled_opening_yield a seed A N n slack budget room

/-- Each successful bit-tape retry yields two bounded folded leaves and interpolated vectors satisfying
the original commitment equations, or two distinct running accumulators with the same digest. -/
theorem adaptive_block_pair_openings (a : Application) (seed : List UInt8) (A : OracleComp Mixed (Option (Submission a seed))) (r : Submission a seed)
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
  sampled_attempt_openings a seed A r s p one clean site fresh room slack n bits q t hit

open CheckpointBlockEmulate CheckpointBlockVisits RoK.PermQuery in
/-- Emulate the alternative permutation using the original permutation. Count the primitive calls
for the resumed computation and the address of any returned file. -/
theorem adaptive_block_report_calls (a : Application) (seed : List UInt8) (x : Block) (h : List (Block × Block))
    (p : Completion h) (fresh : x ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^5)
    (y : UnusedWords (key x h p) h) (k : Block → Machine a seed) :
    let center := key x h p
    let e := bins x center h fresh (hub_free (p.val x) h room)
    let next := (e ((e.symm (own x h p room)).1,y)).val
    let call := readReport (Duplex.rootOf (tag a seed)) h x (p.val x) center y.val k (fun r => inputProgram a seed r.1)
    let row := (k (next x)).run (answer next)
    call.run (answer p.val) = report a seed x k h next ∧
      (call.trace (answer p.val)).length ≤ ((k (next x)).trace (answer next)).length +
        ((row.map fun r => inputCalls a seed r.1).getD 0) :=
  CheckpointBlockEmulate.candidate_report a seed x h p fresh room y k

open CheckpointRoundCausal CheckpointJointSum in
/-- For each interpolated predecessor, the two round residuals obey the original verifier’s
weighted equation, unless the retry exhibits a running-accumulator digest collision. -/
theorem adaptive_block_pair_residuals (a : Application) (seed : List UInt8) (A : OracleComp Mixed (Option (Submission a seed))) (r : Submission a seed)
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
  sampled_attempt_identities a seed A r s p one clean site fresh room slack n bits q t hit

open CheckpointSampledWork in
/-- Mean number of resumed attempts per original run, including the finite-bit sampling loss. -/
theorem adaptive_block_pair_attempts (a : Application) (seed : List UInt8) (A : Producer a seed) (N n slack : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, selectedWork a seed A p slack n) ≤ N + workBias n slack :=
  finite_bit_reruns a seed A N n slack budget room

open CheckpointSelectedCharge CheckpointFourRate CheckpointBlockAlpha CheckpointAlphaBlock CheckpointNestedBlock

/-- From the original checked run, recover two final-challenge pairs at distinct fold/alpha values.
The work bound counts calls to the checked report, including rejected proposals. -/
theorem adaptive_four_leaf_yield (a : Application) (seed : List UInt8) (A : Producer a seed) (N n m slack : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed A)) N) (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, accepted a seed A p) - (capacityLoss N + N*retryLoss N n m slack) ≤
      (𝔼 p : World, 𝔼 i, 𝔼 o, win (CheckpointFourExperiment.run a seed A slack n m i o p)) ∧
    (𝔼 p : World, measured a seed A (callsAt a seed n m slack) p) ≤ N*reportCalls n m slack :=
  CheckpointFourExperiment.original_yield a seed A N n m slack budget room

/-- A returned four-leaf tree satisfies the two separated fold equations for both predecessors,
or exposes a digest collision or a short nonzero kernel vector for the actual seeded matrix. -/
theorem adaptive_four_leaf_rows (a : Application) (seed : List UInt8) (A : Producer a seed) (slack n m : ℕ)
    (i : Retry.Tape (Coin slack) n) (o : Retry.Tape (Coin slack) m) (p : World)
    (r t g z : Row a seed) (u w v : World)
    (hit : CheckpointFourExperiment.run a seed A slack n m i o p = some ((r,u,t),w,(g,v,z))) :
    evalWithAnswerFn (answers p) (simulateQ (lower a seed) (verified a seed A)) = some r ∧
    RowsOrBreak a seed ![p,u,w.trans exchange.symm,v] ![r,t,g,z] :=
  CheckpointFourExperiment.original_rows a seed A slack n m i o p r t g z u w v hit

end ProtogaLattice.Claims.HistoryFinalFork
