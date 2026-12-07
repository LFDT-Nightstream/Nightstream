import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Loss
import ProtogaLattice.Proofs.History.Checkpoint.Tree.Coverage

/-! # Round strategies and adaptive roots -/

namespace ProtogaLattice.Claims.HistoryFinalFork

open Exec.IVC.AdaptiveFoldGame

open Exec Exec.IVC.CheckpointSupport Exec.IVC.CheckpointTreeRows Exec.IVC.CheckpointRoundTree Exec.IVC.CheckpointDistinct Exec.IVC.HistoryByteSubmission
  Exec.IVC.HistoryAddressResume Exec.IVC.HistoryJointOracle HistoryFoldCollision HistoryAdaptiveFork.ChosenFile OracleComp in
open scoped Matrix in
set_option maxRecDepth 5000 in
/-- If recovery from a returned tree yields no evidence, its interpolated pair satisfies both
original commitment equations. For each interactive strategy the bound limits the fraction of
uniform paths that pass the fold checks and produce a folded witness on this line. -/
theorem tree_failed_line_density (a : Application) (seed : List UInt8) (H : Oracle) (A : Submitter a seed) (n : ℕ) (xs ys : Retry.Tape Exec.IVC.CheckpointFinalEntry.Words n)
    (ss : Schedule) (cs : Coins ss) (tr : Tree (Three (Submission a seed)) ss)
    (got : evalWithAnswerFn (answer H) (Exec.IVC.CheckpointFoldTree.build a seed id A n xs ys ss cs) = some tr)
    (miss : recover a seed (rootFile a seed ss tr) (evalWithAnswerFn (answer H) (collect a seed ss tr)) = none) :
    let f := rootFile a seed ss tr
    let rows := evalWithAnswerFn (answer H) (collect a seed ss tr)
    ∃ l v tail, rows = l::v::tail ∧
      let uv := Exec.IVC.CheckpointPredecessor.candidate l.2 v.2
      ((a.lane seed).key.map RqC.toRq) *ᵥ uv.1 = (fun i => RqC.toRq (f.running.cm i)) ∧
      ((a.lane seed).key.map RqC.toRq) *ᵥ uv.2 = (fun i => RqC.toRq (f.fresh.1 i)) ∧
      ∀ pr : Exec.IVC.InteractiveGame.Strategy, lineRate a seed f uv pr ≤ 3/(5^64) + 236/(Params.v1Modulus : ℚ)^2 :=
  Exec.IVC.CheckpointTreeRows.sparse a seed H A n xs ys ss cs tr got miss

open Exec.IVC.CheckpointRoundCausal Exec.IVC.CheckpointReportFork Exec.IVC.CheckpointSupport
  Exec.IVC.HistoryByteSubmission Exec.IVC.HistoryAddressResume Exec.IVC.HistoryJointOracle HistoryAdaptiveFork.ChosenFile OracleComp in
/-- A retained round fork yields a running-accumulator digest collision or two runs that agree on
the initial α, βlo and γ challenges, all earlier round challenges and every reconstructed polynomial
through the selected round. In this branch the original selected challenge differs from the replacement y. -/
theorem round_polynomial_prefix (a : Application) (seed : List UInt8) (H : Oracle) (A : Submitter a seed) (j : Fin 25) (n : ℕ) (xs : Retry.Tape Exec.IVC.CheckpointGamma.E n)
    (r s : Submission a seed) (y : Exec.IVC.CheckpointGamma.E)
    (got : (evalWithAnswerFn (answer H) (fork a seed id A j n xs)).1 = some (r,y,s)) :
    let G := replace H (Exec.IVC.CheckpointRound.addr a seed r.1 j) y
    (r.1.running ≠ s.1.running ∧ (a.lane seed).xof.digest r.1.running = (a.lane seed).xof.digest s.1.running) ∨
      ((ch a seed H r.1).α = (ch a seed G s.1).α ∧ (ch a seed H r.1).βlo = (ch a seed G s.1).βlo ∧
       (ch a seed H r.1).γ = (ch a seed G s.1).γ ∧ (∀ i ≤ j, polynomial a seed H r.1 i = polynomial a seed G s.1 i) ∧
       (∀ i < j, (ch a seed H r.1).ρ i = (ch a seed G s.1).ρ i) ∧ (ch a seed H r.1).ρ j ≠ y ∧ (ch a seed G s.1).ρ j = y) :=
  Exec.IVC.CheckpointRoundCausal.retained a seed H A j n xs r s y got

open Exec.IVC.CheckpointTreePrefix Exec.IVC.CheckpointRoundTree Exec.IVC.CheckpointRoundCausal Exec.IVC.CheckpointDistinct
  Exec.IVC.CheckpointSupport Exec.IVC.HistoryByteSubmission Exec.IVC.HistoryAddressResume Exec.IVC.HistoryJointOracle
  HistoryAdaptiveFork.ChosenFile OracleComp in
/-- For a returned tree with increasing round indices, the original file has a running-digest
collision with a file at a leaf, or a single rule reproduces every sum-check polynomial for the
first submission at every terminal triple using only the round index and earlier round challenges. -/
theorem tree_round_strategy (a : Application) (seed : List UInt8) (A : Submitter a seed) (n : ℕ) (xs ys : Retry.Tape Exec.IVC.CheckpointFinalEntry.Words n) (H : Oracle) (ss : Schedule)
    (cs : Exec.IVC.CheckpointRoundTree.Coins ss) (tr : Tree (Three (Submission a seed)) ss)
    (ordered : ss.Pairwise (fun x y => x.1 < y.1))
    (hit : evalWithAnswerFn (answer H) (Exec.IVC.CheckpointFoldTree.build a seed id A n xs ys ss cs) = some tr) :
    Collision a seed ss tr ∨
      ∃ msg : (i : Fin 25) → (Fin i.val → Exec.IVC.CheckpointGamma.E) → Polynomial Exec.IVC.CheckpointGamma.E,
        ∀ (b : Branch ss) (i : Fin 25), let z := Exec.IVC.CheckpointTreePrefix.leaf a seed H ss tr b
          msg i (Fin.take i i.isLt.le (ch a seed z.1 z.2).ρ) = polynomial a seed z.1 z.2 i :=
  Exec.IVC.CheckpointTreePrefix.messages a seed A n xs ys H ss cs tr ordered hit

open Exec.IVC.CheckpointTerminalRows Exec.IVC.CheckpointTreePrefix Exec.IVC.CheckpointRoundTree Exec.IVC.CheckpointRoundCausal
  Exec.IVC.CheckpointDistinct Exec.IVC.CheckpointSupport Exec.IVC.HistoryByteSubmission Exec.IVC.HistoryAddressResume
  Exec.IVC.HistoryJointOracle HistoryAdaptiveFork.ChosenFile OracleComp in
/-- A returned tree with strictly increasing round indices exposes a running-accumulator digest
collision between recorded files, or one rule reconstructs the sum-check polynomials for all three
submissions at every leaf from the round index and earlier challenges. Each submission uses the byte oracle of its own run. -/
theorem all_rows_round_strategy (a : Application) (seed : List UInt8) (A : Submitter a seed) (n : ℕ) (xs ys : Retry.Tape Exec.IVC.CheckpointFinalEntry.Words n) (H : Oracle) (ss : Schedule)
    (cs : Exec.IVC.CheckpointRoundTree.Coins ss) (tr : Tree (Three (Submission a seed)) ss)
    (ordered : ss.Pairwise (fun x y => x.1 < y.1))
    (hit : evalWithAnswerFn (answer H) (Exec.IVC.CheckpointFoldTree.build a seed id A n xs ys ss cs) = some tr) :
    let atBranch := terminal a seed H ss tr
    (Exec.IVC.CheckpointTreePrefix.Collision a seed ss tr ∨ ∃ b c, let t := atBranch b
      DigestCollision a seed (Exec.IVC.CheckpointFoldTree.first t.2).1 (row a seed t.1 t.2 c).2) ∨
      ∃ msg : (i : Fin 25) → (Fin i.val → Exec.IVC.CheckpointGamma.E) → Polynomial Exec.IVC.CheckpointGamma.E,
        ∀ (b : Branch ss) (c : Choice) (i : Fin 25), let t := atBranch b
          let z := row a seed t.1 t.2 c
          msg i (Fin.take i i.isLt.le (ch a seed z.1 z.2).ρ) = polynomial a seed z.1 z.2 i :=
  Exec.IVC.CheckpointTerminalRows.all_messages a seed A n xs ys H ss cs tr ordered hit

open Exec.IVC.CheckpointTreeStrategy Exec.IVC.CheckpointRoundTree Exec.IVC.CheckpointTreeRows Exec.IVC.CheckpointDistinct
  Exec.IVC.CheckpointSupport Exec.IVC.HistoryByteSubmission Exec.IVC.HistoryAddressResume Exec.IVC.HistoryJointOracle
  HistoryAdaptiveFork.ChosenFile OracleComp in
/-- If predecessor recovery fails on a returned ordered tree, one interactive prover reproduces
each reconstructed transcript, including its folded witness, and passes the fold verifier for the original public
inputs on every represented challenge path, including both final retries. -/
theorem tree_accepted_strategy (a : Application) (seed : List UInt8) (H : Oracle) (ss : Schedule)
    (tr : Tree (Three (Submission a seed)) ss) (A : Submitter a seed) (n : ℕ) (xs ys : Retry.Tape Exec.IVC.CheckpointFinalEntry.Words n) (cs : Coins ss)
    (ord : ss.Pairwise (fun i j => i.1 < j.1))
    (hit : evalWithAnswerFn (answer H) (Exec.IVC.CheckpointFoldTree.build a seed id A n xs ys ss cs) = some tr)
    (miss : Exec.IVC.CheckpointTreeRows.recover a seed (rootFile a seed ss tr)
      (evalWithAnswerFn (answer H) (Exec.IVC.CheckpointTreeRows.collect a seed ss tr)) = none) :
    let f := rootFile a seed ss tr
    ∃ pr : Exec.IVC.InteractiveGame.Strategy, ∀ k : Exec.IVC.CheckpointTreeStrategy.Index ss,
      Exec.IVC.InteractiveGame.transcript pr (path a seed H ss tr k) = record a seed H ss tr k ∧
        Exec.IVC.InteractiveGame.accepts seed ⟨a,f.folds,f.running,f.fresh⟩ pr (path a seed H ss tr k) :=
  Exec.IVC.CheckpointTreeStrategy.original_strategy a seed H ss tr A n xs ys cs ord hit miss

open Exec.IVC.CheckpointTreeCoverage Exec.IVC.CheckpointRoundTree Exec.IVC.CheckpointDistinct Exec.IVC.CheckpointSupport
  Exec.IVC.InteractiveGame HistoryAdaptiveFork.ChosenFile in
/-- One binary tree with strictly increasing round indices and three final submissions per leaf
represents a fraction strictly below 3/5^64 of uniform full challenge paths. -/
theorem tree_uniform_coverage_limit (a : Application) (seed : List UInt8) (H : Oracle) (ss : Schedule)
    (tr : Tree (Three (Submission a seed)) ss) (ord : ss.Pairwise (fun x y => x.1 < y.1)) :
    ((covered a seed H ss tr).card : ℚ) / paths.card < 3/(5^64) :=
  Exec.IVC.CheckpointTreeCoverage.insufficient a seed H ss tr ord

open Exec.IVC.CheckpointRoundRoots Exec.IVC.CheckpointReportFork Exec.IVC.CheckpointSupport
  Exec.IVC.HistoryAddressResume Exec.IVC.HistoryByteSubmission HistoryAdaptiveFork.ChosenFile Finset Fintype in
open scoped BigOperators in
open Classical in
/-- Across all 25 sum-check rounds with uniform field entries, bound the probability that a
checked submission selects a round where distinct polynomials agree at the verifier challenge.
The reference file must match the selected address and public statement. Its supplied comparison
polynomial has degree at most eight. Both may depend on the address and on the oracle with that
entry set to zero. The bound multiplies 8/q² by the mean submitter read count plus 25. -/
theorem adaptive_round_roots (a : Application) (seed : List UInt8) (A : Submitter a seed) (base : Oracle)
    (ref : Fin 25 → Reference a seed) :
    (𝔼 t : Table a seed, if ∃ i, Reconciles a seed A i base (ref i) t then (1:ℝ) else 0) ≤
      ((𝔼 t : Table a seed, ((reads (field a seed base t) A).length : ℝ)) + 25) *
        (8/(Params.v1Modulus:ℝ)^2) :=
  Exec.IVC.CheckpointRoundRoots.all_rounds a seed A base ref

open Exec.IVC.CheckpointTrueRound Exec.IVC.CheckpointRoundRoots Exec.IVC.CheckpointReportFork
  Exec.IVC.CheckpointSupport Exec.IVC.HistoryAddressResume Exec.IVC.HistoryByteSubmission
  HistoryAdaptiveFork.ChosenFile Finset Fintype in
open scoped BigOperators in
open Classical in
/-- Fix a public fold statement and two candidate witnesses before sampling the round table.
A checked file for that statement starts with a false sum for the lane polynomial on these
witnesses but ends at its true evaluation with probability at most the displayed bound.
The prover selects its file after interacting with the oracle. -/
theorem adaptive_lane_false_sum (a : Application) (seed : List UInt8) (f₀ : File a seed)
    (A : Submitter a seed) (base : Oracle) (u v : Witness) :
    (𝔼 t : Table a seed, if FalseSum a seed f₀ A (field a seed base t) (lane a seed f₀ u v) then (1:ℝ) else 0) ≤
      ((𝔼 t : Table a seed, ((reads (field a seed base t) A).length : ℝ)) + 25) * (8/(Params.v1Modulus:ℝ)^2) :=
  Exec.IVC.CheckpointTrueRound.lane_bound a seed f₀ A base u v

open Exec.IVC.CheckpointSupport Exec.IVC.HistoryAddressResume Exec.IVC.HistoryJointOracle Exec.IVC.HistoryByteSubmission
  HistoryAdaptiveFork.ChosenFile Exec.IVC.CheckpointPredecessor Exec.IVC.CheckpointKernelCheck OracleComp in
/-- Two pairs of verifier-checked submissions share a sum-check address. Each pair uses two distinct
final ring challenges. If they interpolate different predecessor candidates, the files exhibit a running-accumulator
digest collision or one of the two displayed difference vectors passes the seeded v1 Module-SIS check. -/
theorem checked_pair_agreement (a : Application) (seed : List UInt8) (j : Fin 25) (H : Fin 4 → Oracle) (s : Fin 4 → Submission a seed)
    (checkedRows : ∀ i, evalWithAnswerFn (answer (H i)) (check a seed (s i)) = true)
    (same : ∀ i, Exec.IVC.CheckpointRound.addr a seed (s i).1 j = Exec.IVC.CheckpointRound.addr a seed (s 0).1 j)
    (first : (Exec.IVC.CheckpointLeaf.read a seed (H 0) (s 0)).1 ≠ (Exec.IVC.CheckpointLeaf.read a seed (H 1) (s 1)).1)
    (second : (Exec.IVC.CheckpointLeaf.read a seed (H 2) (s 2)).1 ≠ (Exec.IVC.CheckpointLeaf.read a seed (H 3) (s 3)).1) :
    let z := fun i => Exec.IVC.CheckpointLeaf.read a seed (H i) (s i)
    (∃ i, (s 0).1.running ≠ (s i).1.running ∧ (a.lane seed).xof.digest (s 0).1.running = (a.lane seed).xof.digest (s i).1.running) ∨
      candidate (z 2) (z 3) = candidate (z 0) (z 1) ∨ kernel a seed (difference (z 0) (z 1) (z 2)) = true ∨
        kernel a seed (difference (z 0) (z 1) (z 3)) = true :=
  Exec.IVC.CheckpointPairComparison.checked_pairs a seed j H s checkedRows same first second

open Exec.IVC.CheckpointSupport Exec.IVC.HistoryAddressResume Exec.IVC.HistoryByteSubmission
  Exec.IVC.CheckpointReportFork HistoryAdaptiveFork.ChosenFile OracleComp in
/-- On a successful round fork, erasing the selected entry still gives the same replacement
challenge, alternate report and number of retry attempts when replayed at that address with the
same tape. The alternate report can itself contain a pair of final-checkpoint submissions. -/
theorem erased_round_retry {B : Type} (a : Application) (seed : List UInt8) (row : B → Submission a seed)
    (A : Reports B) (j : Fin 25) (H : Oracle) (n : ℕ) (xs : Retry.Tape Exec.IVC.CheckpointGamma.E n)
    (l r : B) (y : Exec.IVC.CheckpointGamma.E)
    (got : (evalWithAnswerFn (answer H) (fork a seed row A j n xs)).1 = some (l,y,r)) :
    let addr := Exec.IVC.CheckpointRound.addr a seed (row l).1 j
    let Z := replace H addr 0
    let retried := Exec.IVC.CheckpointBlindRetry.attempts a seed row A j Z addr n xs
    retried.1 = some (y,r) ∧ retried.2 = (evalWithAnswerFn (answer H) (fork a seed row A j n xs)).2 :=
  Exec.IVC.CheckpointBlindRetry.retained a seed row A j H n xs l r y got

open Exec.IVC.CheckpointPairSum Exec.IVC.CheckpointRoundRoots Exec.IVC.CheckpointReportFork
  Exec.IVC.CheckpointSupport Exec.IVC.HistoryAddressResume Exec.IVC.HistoryByteSubmission HistoryAdaptiveFork.ChosenFile
  Finset Fintype in
open scoped BigOperators in
open Classical in
/-- The final retry pair determines both the statement and its interpolated predecessor candidates
after the prover sees the oracle. Fix the retry tapes and sample a uniform round table. Bound the joint
event that the lane sum starts false and ends at its true evaluation, each of the 25 round forks returns
the original pair and an alternate final pair, and none exhibits a digest or Module-SIS break. -/
theorem adaptive_pair_false_sum (a : Application) (seed : List UInt8) (A : Submitter a seed)
    (n : ℕ) (xs : Retry.Tape Exec.IVC.CheckpointFinalEntry.Words n) (m : ℕ) (ys : Fin 25 → Retry.Tape Exec.IVC.CheckpointGamma.E m) (base : Oracle) :
    (𝔼 t : Table a seed, if ∃ p, Passed a seed A n xs m ys (field a seed base t) p ∧ FalseClaim a seed (field a seed base t) p then (1:ℝ) else 0) ≤
      ((𝔼 t : Table a seed, ((reads (field a seed base t) A).length : ℝ)) + 25) * (8/(Params.v1Modulus:ℝ)^2) :=
  Exec.IVC.CheckpointPairSum.bound a seed A n xs m ys base

open Exec.IVC.CheckpointPairLoss Exec.IVC.CheckpointPairSum Exec.IVC.CheckpointNestedPair Exec.IVC.CheckpointRoundRoots
  Exec.IVC.CheckpointReportFork Exec.IVC.CheckpointSupport Exec.IVC.HistoryAddressResume Exec.IVC.HistoryByteSubmission
  HistoryAdaptiveFork.ChosenFile OracleComp Finset Fintype in
open scoped BigOperators in
/-- Fix the final retry tape. Average over uniform round entries and one independent uniform retry
tape shared by the 25 round forks. A returned final pair that starts with a false lane sum and ends
at its true evaluation is charged to a concrete break, a degree-eight root, or an exhausted or
equal-challenge retry. The second bound counts expected resumed attempts across all 25 round forks. -/
theorem adaptive_pair_sum_loss (a : Application) (seed : List UInt8) (A : Submitter a seed)
    (n : ℕ) (xs : Retry.Tape Exec.IVC.CheckpointFinalEntry.Words n) (m : ℕ) (base : Oracle) :
    let H := field a seed base
    let orig := fun t => original a seed A n xs (H t)
    let P := submit a seed Prod.fst (reports a seed A n xs)
    ((𝔼 t : Table a seed, mass (∃ p, orig t = some p ∧ FalseClaim a seed (H t) p)) ≤
      (𝔼 t : Table a seed, 𝔼 ys : Retry.Tape Exec.IVC.CheckpointGamma.E m, mass (Exposed a seed A n xs m (H t) ys)) +
      readCost a seed base A * (8/(Params.v1Modulus:ℝ)^2) + readCost a seed base P * Exec.IVC.CheckpointReportFork.loss m) ∧
    (𝔼 t : Table a seed, 𝔼 ys : Retry.Tape Exec.IVC.CheckpointGamma.E m, ∑ j : Fin 25,
      ((evalWithAnswerFn (answer (H t)) (forkPairs a seed A n xs j m ys)).2 : ℝ)) ≤ readCost a seed base P :=
  Exec.IVC.CheckpointPairLoss.charged_work a seed A n xs m base

end ProtogaLattice.Claims.HistoryFinalFork
