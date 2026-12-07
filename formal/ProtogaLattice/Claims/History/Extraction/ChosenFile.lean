import ProtogaLattice.Proofs.History.Checkpoint.Replay.Gamma.Fixed

/-! # Replay of a chosen file -/

namespace ProtogaLattice.Claims.HistoryExtraction

open Exec.IVC.AdaptiveFoldGame

open HistoryAdaptiveFork in
attribute [local instance] ChosenFile.measure in
open scoped ENNReal in
/-- The submitter chooses the fold file and successor witness after reading cached replies.
With probability p the chosen request is among the first k+1 cache misses, its verifier
accepts under the logged reply and the successor passes the decider. With at least the
stated probability replay yields vectors satisfying both commitment equations for the first
file or distinct running accumulators with the same digest. -/
theorem chosen_file_fork (a : Application) (seed : List UInt8) (k : ℕ)
    (submit : OracleComp HistoryCheckpointGame.Source (Option (ChosenFile.Submission a seed))) :
    let driver := ChosenFile.run a seed k submit
    let p := ChosenFile.mass a seed k driver
    p * (p / (k+1 : ℕ) - ((5^64 : ℕ) : ℝ≥0∞)⁻¹) ≤
      Pr{let r ← ChosenFile.experiment a seed k driver}[ChosenFile.valid a seed (ChosenFile.extract a seed k r)] :=
  ChosenFile.reduction a seed k submit

open HistoryAdaptiveFork in
attribute [local instance] ChosenFile.measure in
open scoped ENNReal in
/-- In the chosen-file oracle game a retained pair gives a digest collision or supports
a third-path extraction attempt for the first file. For every fixed strategy, the uniform
mass of paths that accept and fail to yield a valid opening or seeded break is at most
3/5^64 + 236/q². Rejected third paths are outside that event. -/
theorem chosen_file_third_path (a : Application) (seed : List UInt8) (k : ℕ)
    (submit : OracleComp HistoryCheckpointGame.Source (Option (ChosenFile.Submission a seed))) :
    let driver := ChosenFile.run a seed k submit
    let p := ChosenFile.mass a seed k driver
    p * (p / (k+1 : ℕ) - ((5^64 : ℕ) : ℝ≥0∞)⁻¹) ≤
      Pr{let r ← ChosenFile.experiment a seed k driver}[ChosenFile.thirdReady a seed k r] :=
  ChosenFile.third_reduction a seed k submit

open HistoryAdaptiveFork in
attribute [local instance] ChosenFile.measure in
open scoped ENNReal in
/-- After the chosen-file fork, fresh finite tapes select up to n third paths and the search
stops at its first acceptance. Its loss counts exhaustion and invalid answers. Its expected
number of path evaluations is the geometric sum for the actual rejection probability. -/
theorem chosen_file_retries (a : Application) (seed : List UInt8) (k : ℕ)
    (submit : OracleComp HistoryCheckpointGame.Source (Option (ChosenFile.Submission a seed))) :
    let driver := ChosenFile.run a seed k submit
    let p := ChosenFile.mass a seed k driver
    p * (p / (k+1 : ℕ) - ((5^64 : ℕ) : ℝ≥0∞)⁻¹) ≤
      Pr{let r ← ChosenFile.experiment a seed k driver}[ChosenFile.Retry.ready a seed k r] :=
  ChosenFile.Retry.reduction a seed k submit

open OracleComp HistoryAdaptiveFork in
attribute [local instance] ChosenFile.measure in
open scoped ENNReal in
/-- Given a supported first report and its complete oracle log, every successful retry
preserves that report and file. Failure after m fresh attempts is the m-th power of the
single-attempt failure probability for that same fixed log. -/
theorem recorded_file_retries (a : Application) (seed : List UInt8) (k : ℕ)
    (driver : OracleComp ChosenFile.Spec (Option (ChosenFile.Report a seed k)))
    (t : ChosenFile.Trace a seed k) (seen : t ∈ support driver.withQueryLog) (m : ℕ) :
    Pr{let r ← ChosenFile.retryLog a seed k driver t.2 m}[r = none] =
        Pr{let r ← ChosenFile.retryLog a seed k driver t.2 1}[r = none]^m ∧
      ∀ x y, some (x,y) ∈ support (ChosenFile.retryLog a seed k driver t.2 m) →
        x = t ∧ ChosenFile.Retry.ready a seed k (some (x,y)) :=
  ChosenFile.observed_retries a seed k driver t seen m

open OracleComp HistoryAdaptiveFork in
attribute [local instance] ChosenFile.measure in
open scoped ENNReal in
/-- Mass of eligible first reports whose fixed-log replay succeeds with probability at most τ. -/
theorem rare_replays (a : Application) (seed : List UInt8) (k : ℕ)
    (driver : OracleComp ChosenFile.Spec (Option (ChosenFile.Report a seed k))) (τ : ℝ≥0∞) :
    ChosenFile.rareMass a seed k driver τ ≤ ((k+1 : ℕ) : ℝ≥0∞) * (τ + ((5^64 : ℕ) : ℝ≥0∞)⁻¹) :=
  ChosenFile.rare_bound a seed k driver τ

open OracleComp HistoryAdaptiveFork in
attribute [local instance] ChosenFile.measure in
open scoped ENNReal in
/-- Joint probability of an eligible original report and exhaustion of all n replay attempts.
Each attempt uses the original report's own logged occurrence. -/
theorem original_file_exhaustion (a : Application) (seed : List UInt8) (k : ℕ)
    (driver : OracleComp ChosenFile.Spec (Option (ChosenFile.Report a seed k))) (τ : ℝ≥0∞) (n : ℕ) :
    Pr{let b ← driver.withQueryLog >>= ChosenFile.missed a seed k driver n}[b = true] ≤
      ((k+1 : ℕ) : ℝ≥0∞) * (τ + ((5^64 : ℕ) : ℝ≥0∞)⁻¹) + (1-τ)^n :=
  ChosenFile.exhaustion a seed k driver τ n

open OracleComp HistoryAdaptiveFork in
attribute [local instance] ChosenFile.measure in
open scoped ENNReal in
/-- The verifier reads the chosen file's final challenge after submission, including when the
submitter never read it. With at most k prior cache misses, the joint mass of verification,
successor acceptance and exhaustion of n replays obeys the original-file bound. -/
theorem verifier_cache_exhaustion (a : Application) (seed : List UInt8) (k : ℕ)
    (submit : OracleComp HistoryCheckpointGame.Source (Option (ChosenFile.Submission a seed))) (τ : ℝ≥0∞) (n : ℕ) :
    Pr{let b ← (ChosenFile.afterSubmit a seed k submit).withQueryLog >>= ChosenFile.finalMiss a seed k submit n}[b = true] ≤
      ((k+1 : ℕ) : ℝ≥0∞) * (τ + ((5^64 : ℕ) : ℝ≥0∞)⁻¹) + (1-τ)^n :=
  ChosenFile.verified_exhaustion a seed k submit τ n

open OracleComp HistoryAdaptiveFork in
attribute [local instance] ChosenFile.measure in
open scoped ENNReal in
/-- All verified submissions with checked successors are covered. The cache-count tail costs
the submitter's mean prior miss count on returned files (zero for no file) divided by k+1.
The cutoff k and replay threshold τ can be chosen after bounding the mean. -/
theorem mean_cost_replay (a : Application) (seed : List UInt8) (k : ℕ)
    (submit : OracleComp HistoryCheckpointGame.Source (Option (ChosenFile.Submission a seed))) (τ : ℝ≥0∞) (n : ℕ) :
    Pr{let b ← (ChosenFile.afterSubmit a seed k submit).withQueryLog >>= ChosenFile.fullMiss a seed k submit n}[b = true] ≤
      ChosenFile.meanMisses a seed k submit / ((k+1 : ℕ) : ℝ≥0∞) +
        (((k+1 : ℕ) : ℝ≥0∞) * (τ + ((5^64 : ℕ) : ℝ≥0∞)⁻¹) + (1-τ)^n) :=
  ChosenFile.all_exhaustion a seed k submit τ n

open OracleComp HistoryAdaptiveFork ChosenFile in
attribute [local instance] ChosenFile.measure in
/-- Every retained replay pair preserves the original trace. Over fresh third-path bits,
the probability of failing to return an extracted result or a digest collision is bounded by pathLoss. -/
theorem original_file_answer (a : Application) (seed : List UInt8) (k : ℕ)
    (driver : OracleComp Spec (Option (ChosenFile.Report a seed k))) (plan : Plan a seed)
    (slack n m : ℕ) (t : ChosenFile.Trace a seed k) (seen : t ∈ support driver.withQueryLog)
    {j : Fin (k+1)} {f : File a seed} {w : HistoryCheckpointGame.W a seed} (first : t.1 = some (j,f,w)) {x y : ChosenFile.Trace a seed k}
    (retained : some (x,y) ∈ support (retryLog a seed k driver t.2 m)) :
    x = t ∧ risk a seed k plan slack n f x y ≤ pathLoss a seed plan slack n f :=
  ChosenFile.original_answer a seed k driver plan slack n m t seen first retained

open HistoryAdaptiveFork ChosenFile OracleComp in
attribute [local instance] ChosenFile.measure in
open scoped ENNReal in
/-- For verified submissions with checked successor witnesses, the joint failure bound
charges replay exhaustion and the mean third-path loss on the original submission distribution. -/
theorem original_stage_loss (a : Application) (seed : List UInt8) (k : ℕ)
    (submit : OracleComp HistoryCheckpointGame.Source (Option (Submission a seed))) (plan : Plan a seed)
    (slack n m : ℕ) (τ : ℝ≥0∞) :
    Pr{let b ← (afterSubmit a seed k submit).withQueryLog >>= checkAnswer a seed k submit plan slack n m}[b = true] ≤
      (meanMisses a seed k submit / ((k+1 : ℕ) : ℝ≥0∞) +
        (((k+1 : ℕ) : ℝ≥0∞) * (τ + ((5^64 : ℕ) : ℝ≥0∞)⁻¹) + (1-τ)^m)) +
        meanThirdLoss a seed k submit plan slack n :=
  ChosenFile.original_stage a seed k submit plan slack n m τ

open HistoryAdaptiveFork ChosenFile OracleComp in
attribute [local instance] ChosenFile.measure in
open scoped ENNReal in
/-- A prefix-consistent family of accepted files on each original statement induces one
strategy per file. Missing challenge paths and finite sampler bias bound third-path rejection. -/
theorem compatible_stage_loss (a : Application) (seed : List UInt8) {ι : File a seed → Type}
    (files : (f : File a seed) → ι f → File a seed) (valid : ∀ f, Compatible a seed f (files f))
    (k : ℕ) (submit : OracleComp HistoryCheckpointGame.Source (Option (Submission a seed)))
    (slack n m : ℕ) (τ : ℝ≥0∞) :
    let plan := familyPlan a seed files valid
    Pr{let b ← (afterSubmit a seed k submit).withQueryLog >>= checkAnswer a seed k submit plan slack n m}[b = true] ≤
      (meanMisses a seed k submit / ((k+1 : ℕ) : ℝ≥0∞) +
        (((k+1 : ℕ) : ℝ≥0∞) * (τ + ((5^64 : ℕ) : ℝ≥0∞)⁻¹) + (1-τ)^m)) +
        meanCoverageLoss a seed files k submit slack n :=
  ChosenFile.covered_stage a seed files valid k submit slack n m τ

open HistoryAdaptiveFork ChosenFile in
/-- Files for one deployed statement share their pre-message gamma. Even all such files
miss at least 1 − 1/q² of independent interactive paths. -/
theorem fixed_statement_missing (a : Application) (seed : List UInt8) (f : File a seed) {I : Type}
    (files : I → File a seed) (folds : ∀ i, (files i).folds = f.folds)
    (running : ∀ i, (files i).running = f.running) (fresh : ∀ i, (files i).fresh = f.fresh) :
    1 - 1/(Params.v1Modulus : ℝ)^2 ≤ missingPaths a seed files :=
  ChosenFile.deployed_missing a seed f files folds running fresh

end ProtogaLattice.Claims.HistoryExtraction
