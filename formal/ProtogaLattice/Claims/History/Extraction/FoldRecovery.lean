import ProtogaLattice.Proofs.History.Checkpoint.Replay.DeployedReply
import ProtogaLattice.Proofs.History.Extraction.Fork.WordTapes
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Strategy

/-! # Deployed fold acceptance and recovery from forked files -/

namespace ProtogaLattice.Claims.HistoryExtraction

open Exec.IVC.AdaptiveFoldGame

open HistoryAdaptiveFork ChosenFile HistoryFoldFork in
/-- A file is accepted exactly when replay at the deployed reply passes verification,
reproduces the recorded folded accumulator, and validates its successor witness. -/
theorem deployed_fold_acceptance (a : Application) (seed : List UInt8) (f : File a seed) :
    f.Accepted (a.scheme seed) (a.relation seed) ↔
      verifies a seed f (actualWords a seed f) = true ∧
      forkOutput a seed f (actualWords a seed f) = f.folded ∧
      (a.relation seed).running (f.folds+1) (forkOutput a seed f (actualWords a seed f)) f.witness :=
  ChosenFile.actual_acceptance a seed f

open HistoryFoldFork in
/-- Fraction of uniform five-word v1 draws in the incomplete block of the challenge sampler. -/
theorem fork_sampler_tail :
    (Nat.card {w : Words // incomplete w} : ℚ) / (Params.v1Modulus : ℚ)^5 =
      ((Params.v1Modulus^5 % 5^64 : ℕ) : ℚ) / (Params.v1Modulus : ℚ)^5 ∧
    (Nat.card {w : Words // incomplete w} : ℚ) / (Params.v1Modulus : ℚ)^5 < 1 / 2^171 :=
  tail_rate

open HistoryFoldFork in
/-- For any event evaluated on n independent five-word replies, including events that
inspect the entire reply, restricting each draw to complete blocks changes its probability
by at most n times the single-draw tail mass. -/
theorem fork_word_tapes (n : ℕ) (event : (Fin n → Words) → Prop) :
    |frequency event - frequency (event ∘ completeTape n)| ≤
      n * (((Params.v1Modulus^5 % 5^64 : ℕ) : ℚ) / (Params.v1Modulus : ℚ)^5) :=
  tape_bias n event

attribute [local instance] HistoryCheckpointGame.wordMeasure in
open scoped ENNReal in
open Protocols.IVC HistoryCheckpointGame HistoryAdaptiveFork in
/-- For a fixed fold in the complete-block word-oracle game, p is the probability that the
target is among the first k+1 cache misses and the submitted witness passes the decider at
its logged reply. VCVio replay yields vectors satisfying both original commitment equations. -/
theorem cached_fork_openings (a : Application) (seed : List UInt8) (f : FoldClaim (a.lane seed).types) (k : ℕ)
    (submit : OracleComp Source (Option (W a seed))) :
    let driver := cached a seed f k submit
    let p := HistoryAdaptiveFork.mass a seed f k driver
    p * (p / (k+1 : ℕ) - ((5^64 : ℕ) : ℝ≥0∞)⁻¹) ≤
      Pr{let r ← experiment a seed f k driver}[opens a seed f (extract a seed k r)] :=
  cached_reduction a seed f k submit

attribute [local irreducible] Exec.IVC.InteractiveGame.paths HistoryFoldCollision.fileStrategy HistoryFoldCollision.filePath in
set_option maxRecDepth 4000 in
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 in
open Exec Exec.IVC Protocols.IVC HistoryFoldCollision InteractiveGame in
/-- An accepted leaf on the same input statement gives a path in the interactive path space
and supplies matching replay evidence for any
interactive strategy whose answers agree with the decoded proof and witness on the derived path. -/
theorem replay_file_readback (a : Application) (seed : List UInt8) (f h : FoldClaim (a.lane seed).types)
    (accepted : h.Accepted (a.scheme seed) (a.relation seed)) (folds : h.folds = f.folds)
    (running : h.running = f.running) (fresh : h.fresh = f.fresh) (pr : Strategy)
    (answers : InteractiveGame.transcript (fileStrategy a seed h) (filePath a seed h) = InteractiveGame.transcript pr (filePath a seed h)) :
    filePath a seed h ∈ paths ∧ MatchedLeaf a seed f h pr (filePath a seed h) :=
  matched_of_transcript a seed f h accepted folds running fresh pr answers

open Exec.IVC Protocols.IVC HistoryFoldCollision InteractiveGame in
/-- A family of accepted leaves on one input statement has a common matching interactive
strategy when each message agrees across leaves with the same preceding challenge prefix. -/
theorem common_file_strategy {I : Type*} (a : Application) (seed : List UInt8) (f : FoldClaim (a.lane seed).types)
    (leaf : I → FoldClaim (a.lane seed).types) (accepted : ∀ i, (leaf i).Accepted (a.scheme seed) (a.relation seed))
    (folds : ∀ i, (leaf i).folds = f.folds) (running : ∀ i, (leaf i).running = f.running)
    (fresh : ∀ i, (leaf i).fresh = f.fresh)
    (agree : PrefixConsistent (filePath a seed ∘ leaf) (fileTranscript a seed ∘ leaf)) :
    ∃ pr : Strategy, ∀ i, MatchedLeaf a seed f (leaf i) pr (filePath a seed (leaf i)) :=
  matched_family a seed f leaf accepted folds running fresh agree

attribute [local instance] Exec.Circuit.fact_nonSquare_v1 in
open Exec Exec.IVC Protocols.IVC HistoryFoldCollision InteractiveGame in
/-- Given two accepted leaves with common commitments and distinct challenges, the fraction of
uniform interactive paths that pass the fold checks and yield no valid extraction output is bounded
by the fraction passing those checks without a matching replay leaf, plus the binding error. -/
theorem third_leaf_replay_loss (a : Application) (seed : List UInt8) (f g : FoldClaim (a.lane seed).types)
    (hf : f.Accepted (a.scheme seed) (a.relation seed)) (hg : g.Accepted (a.scheme seed) (a.relation seed))
    (running : g.running.cm = f.running.cm) (fresh : g.fresh.1 = f.fresh.1)
    (distinct : RqC.toRq ((a.lane seed).foldChallenge f) ≠ RqC.toRq ((a.lane seed).foldChallenge g))
    (pr : Strategy) (leaf : Path → Option (FoldClaim (a.lane seed).types)) :
    ((replayFailure a seed f g pr leaf).card : ℚ) / paths.card ≤
      ((missingMatch a seed f pr leaf).card : ℚ) / paths.card + (3 / (5^64) + 236 / (Params.v1Modulus : ℚ)^2) :=
  replay_loss a seed f g hf hg running fresh distinct pr leaf

attribute [local instance] Exec.Circuit.fact_nonSquare_v1 in
open Exec Protocols.IVC HistoryFoldCollision in
/-- For a common seeded key and common input commitments, a nonzero discrepancy among three
accepted folded openings gives the break output of the deployed fold extraction relation. -/
theorem three_leaf_break (a : Application) (seed : List UInt8) (f g h : FoldClaim (a.lane seed).types)
    (hf : f.Accepted (a.scheme seed) (a.relation seed)) (hg : g.Accepted (a.scheme seed) (a.relation seed))
    (hh : h.Accepted (a.scheme seed) (a.relation seed)) (rg : g.running.cm = f.running.cm)
    (rh : h.running.cm = f.running.cm) (fg : g.fresh.1 = f.fresh.1) (fh : h.fresh.1 = f.fresh.1) :
    discrepancy a seed f g h = 0 ∨ f.Extracted (a.relation seed)
      (.inr (fun j => RqC.ofRq (discrepancy a seed f g h j))) :=
  extracted_break a seed f g h hf hg hh rg rh fg fh

end ProtogaLattice.Claims.HistoryExtraction
