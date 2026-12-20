import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.Accepted
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.TableLimit
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.Sites

/-! # Clear-file work and replay on false submissions -/

namespace ProtogaLattice.Claims.ClearFile

open Exec.IVC Protocols.IVC AdaptiveFoldGame Kind14History CheckpointHistoryReplay
  CheckpointChosenApplication CheckpointChosenTape CheckpointPrimitiveReports
  CheckpointReachedAccumulator LaneCost CheckpointReachedPair HistoryAdaptiveFork.ChosenFile
  Kind14Work
open scoped Classical BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

theorem accepted_machine : TabulatedControl.Admits stationaryProfile (fun _ => 0) stationaryRun :=
  Kind14Work.stationary_admitted

theorem accepted_on_every_seed (z : Seed) (t : Tape (fun _ => 0)) :
    ∃ s, Kind14Arguments.decode (CheckpointChosenTape.bytes stationaryRun t z) = some s ∧
      Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some () ∧ hasRun s z :=
  Kind14Work.stationary_accepted z t

theorem accepted_false_rate : evidenceChance 32 stationaryRun falseFile = 0 :=
  Kind14Work.stationary_false_rate

theorem half_success_price : (128110 : ℕ∞) ≤ tableWorkFactor (1/2) :=
  Kind14Work.table_half_success_floor

theorem reporter_query_caps (b : ReplayBudget) (z : Seed) (a : Raw)
    (h : CheckpointCheckedSeeded.Coins b.limits b.attempts) :
    (∀ encode, (program b.limits b.cap b.attempts z (capped b.queries a) encode h).QueryBound
      b.primitiveCalls) ∧
    (CheckpointBlockExposure.forward (CheckpointTargetCollision.program b.limits b.cap b.attempts
      h z (capped b.queries a))).QueryBound b.targetCalls :=
  Kind14Work.reporter_calls b z a h

variable {a : ℕ → ℕ} {A : Run a}

theorem seeded_submission_bound (b : ReplayBudget) (src : ReplaySource A) :
    (evidenceChance 32 A falseFile : ℝ) ≤ overrun b src +
      (missed b src + state b src + accumulator b src + kernel b src) :=
  Kind14Work.submission_bound b src

theorem mean_query_cutoff (b : ReplayBudget) (src : ReplaySource A) :
    overrun b src ≤ meanQueries src / (b.queries + 1 : ℝ) :=
  Kind14Work.overrun_le b src

theorem conditional_false_file (b : ReplayBudget) (src : ReplaySource A) {l : LossBudget} (h : Covered b src l) :
    (evidenceChance 32 A falseFile : ℝ) ≤ l.total b :=
  Kind14Work.covered_bound b src h

theorem seven_query_caps (w : ℕ) (c : Limits) :
    (seven w c).targetCalls = 450 * w ∧ (seven w c).primitiveCalls = 450 * w + 330 :=
  Kind14Work.seven_calls w c

theorem seven_attempt_bound (src : ReplaySource A) (w : ℕ) (c : Limits) (h : HalfAttempts (seven w c) src)
    (fits : ∀ z t, ((src.produce z t).trace CheckpointDeployedWorld.world).length ≤ w) :
    (evidenceChance 32 A falseFile : ℝ) ≤
      2 * (state (seven w c) src + accumulator (seven w c) src + kernel (seven w c) src) :=
  Kind14Work.seven_bound src w c h fits

theorem table_work_floor (target : ℚ) (work : ℕ) (plan : ℕ → ReplayBudget) (loss : ℕ → LossBudget)
    (cover : ∀ w < work, 4 * 8205980991 * target ≤ (w : ℚ)^2 →
      ∀ p : MachineProfile, fitsPrice w p → ∀ (bits : ℕ → ℕ) (run : Run bits),
      TabulatedControl.Admits p bits run → ∃ source : ReplaySource run, Covered (plan w) source (loss w))
    (small : ∀ w < work, 4 * 8205980991 * target ≤ (w : ℚ)^2 → (loss w).total (plan w) < target) :
    (work : ℕ∞) ≤ tableWorkFactor target :=
  Kind14Work.replay_work_floor target work plan loss cover small

theorem fixed_retry_obstruction (key : KeyInput) (r : State key)
    (f : File key.app (List.ofFn key.seed)) (pending : (StageProjection.split r).2 = some f)
    (valid : f.Accepted key.lane.scheme (key.app.relation (List.ofFn key.seed)))
    (nonzero : f.fresh.1 ≠ 0) (schedule : ℕ → Limits) (cap attempts : ℕ → ℕ) (d : ℕ)
    {p : ℝ} (small : p < 1) :
    ¬ CheckpointMissCount.ReachedBound key schedule cap attempts p (d+1) (pure r) :=
  CheckpointMissCount.fixed_obstruction key r f pending valid nonzero schedule cap attempts d small

theorem seven_attempt_work (w : ℕ) (c : Limits) (p : ReporterPrices) (target : ℚ) (hash acc sis : ℝ)
    (machines : SevenMachines w c p)
    (hs : Hard stateTest (p.state (450*w + 330)) hash)
    (ha : Hard accumulatorTest (p.accumulator (450*w)) acc)
    (hk : Hard kernelTest (p.kernel (450*w + 330)) sis)
    (small : 2 * (hash + acc + sis) < target) :
    ((w+1 : ℕ) : ℕ∞) ≤ tableWorkFactor target :=
  Kind14Work.seven_work w c p target hash acc sis machines hs ha hk small

theorem conditional_hundred_bit_floor (c : Limits) (p : ReporterPrices) (hash acc sis : ℝ)
    (machines : SevenMachines (2^100-1) c p)
    (hs : Hard stateTest (p.state (450*(2^100-1) + 330)) hash)
    (ha : Hard accumulatorTest (p.accumulator (450*(2^100-1))) acc)
    (hk : Hard kernelTest (p.kernel (450*(2^100-1) + 330)) sis)
    (small : hash + acc + sis < 1/4) :
    ((2^100 : ℕ) : ℕ∞) ≤ tableWorkFactor (1/2) :=
  Kind14Work.hundred_bit_conditions c p hash acc sis machines hs ha hk small

theorem lookup_reporters (b : ReplayBudget) (src : ReplaySource A) :
    Machines b src (fullPrices b src) :=
  Kind14Work.full_machines b src

theorem lookup_hardness_limit (b : ReplayBudget) (src : ReplaySource A) (l : LossBudget)
    (bounds : PrimitiveBounds b (fullPrices b src) l) : 1 ≤ l.kernelAt b.primitiveCalls :=
  Kind14Work.full_price_limit b src l bounds

theorem seed_table_limit {w : ℕ} {δ : ℝ} (room : tablePrice (2^31) ≤ w)
    (hard : Hard kernelTest w δ) : 1 ≤ δ :=
  Kind14Work.kernel_table_limit room hard

theorem repeated_challenge_ceiling (b : CheckpointPermutation.Block)
    (history : List (CheckpointPermutation.Block × CheckpointPermutation.Block))
    (space : 2 * history.length ≤ Params.v1Modulus^5) (pad : ℕ) (slack : 128 ≤ pad) :
    CheckpointProposalLoss.repeatBound b history pad ≤ 1/2^127 :=
  CheckpointSingleProposal.repeat_ceiling b history space pad slack

theorem reached_site_bound (w : ℕ) (src : ReplaySource A) (sites : SiteBounds w src)
    (fits : ∀ z t, ((src.produce z t).trace CheckpointDeployedWorld.world).length ≤ w) :
    (evidenceChance 32 A falseFile : ℝ) ≤ 2 * (state (seven w single) src +
      accumulator (seven w single) src + kernel (seven w single) src) :=
  Kind14Work.from_sites w src sites fits

end ProtogaLattice.Claims.ClearFile
