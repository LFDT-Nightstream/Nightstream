import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.ReplayWork

/-! # A seven-attempt clear-file reduction under a conditional opening rate -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work

open Protocols.IVC Kind14History CheckpointHistoryReplay CheckpointChosenApplication
  CheckpointChosenTape CheckpointPrimitiveReports CheckpointReachedAccumulator CheckpointMissCount Finset Fintype
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "pinned" => CheckpointDeployedWorld.world

def seven (w : ℕ) (c : Limits) : ReplayBudget :=
  ⟨w, fun _ => c, fun _ => w, fun _ => 7⟩

theorem seven_calls (w : ℕ) (c : Limits) :
    (seven w c).targetCalls = 450 * w ∧ (seven w c).primitiveCalls = 450 * w + 330 := by
  simp [ReplayBudget.primitiveCalls, ReplayBudget.targetCalls, seven]
  omega

variable {a : ℕ → ℕ} {A : Run a} (b : ReplayBudget) (src : ReplaySource A)

def HalfAttempts : Prop :=
  ∀ (z : Seed) (t : Tape a) (v : Kind14Arguments.Arguments) (s : Submission),
    let raw := boundedSource b src z t
    FalseFile z raw →
    Kind14Arguments.encoding.decode (raw.run pinned) = some v →
    v.check = some s →
    Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some () →
    let P := CheckpointClearFileProducer.producer (s.key z) (replay raw v)
    AttemptBound (s.key z) b.limits b.cap b.attempts (1/2) 64
      (CheckpointClearHistory.start (s.key z) P)

theorem half_retries (trials : ∀ j < 64, 7 ≤ b.attempts j) (h : HalfAttempts b src) :
    RetryBound b src (1/2) := by
  refine ⟨by norm_num, ?_⟩
  intro z t v s raw bad read check ok
  refine ⟨1/128, by norm_num, seven_attempts _ _ _ _ _ _ trials (h z t v s bad read check ok),
    half_tail ?_⟩
  obtain ⟨same,valid⟩ := submission_value z raw v s read check ok
  let k := s.key z
  have len := ClearVerifierDepth.accepted_steps _ _ _ (CheckpointClearFileProducer.accepted k _ valid)
  rw [(CheckpointClearFileProducer.endpoints k _ valid).1] at len
  have eq : (CheckpointClearFileProducer.original k (replay raw v)).steps.toNat = s.steps.toNat :=
    congrArg (fun q : Submission => q.steps.toNat) same
  rw [eq] at len
  omega

theorem seven_bound (w : ℕ) (c : Limits) (h : HalfAttempts (seven w c) src)
    (fits : ∀ z t, ((src.produce z t).trace pinned).length ≤ w) :
    (evidenceChance 32 A falseFile : ℝ) ≤
      2 * (state (seven w c) src + accumulator (seven w c) src + kernel (seven w c) src) := by
  let limits : LossBudget := ⟨0, 1/2, fun _ => state (seven w c) src,
    fun _ => accumulator (seven w c) src, fun _ => kernel (seven w c) src⟩
  have bound := covered_bound (seven w c) src (l := limits)
    ⟨(within_cutoff _ _ fits).le, by norm_num [limits],
      half_retries _ _ (fun _ _ => le_rfl) h, le_rfl, le_rfl, le_rfl⟩
  apply bound.trans
  dsimp [limits, LossBudget.total]
  exact le_of_eq (by ring)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work
