import Mathlib.Data.Nat.Choose.Bounds
import ProtogaLattice.Proofs.History.Checkpoint.Replay.ExhaustionTail
import ProtogaLattice.Proofs.History.Checkpoint.Tree.FixedRow

/-! # Limits of retry amplification on the pinned permutation -/

namespace ProtogaLattice.Exec.IVC.CheckpointMissCount

open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile LaneCost CheckpointReachedPair CheckpointHistoryReplay
  CheckpointCheckedStage CheckpointPermutation CheckpointBlockLeaf HistoryCheckpointBytes
  OracleComp OracleSpec Finset Fintype
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "pinned" => CheckpointDeployedWorld.world

variable (key : KeyInput) (schedule : ℕ → Limits) (cap attempts : ℕ → ℕ)

def AttemptBound (q : ℝ) : (d : ℕ) → Stage key → Prop
  | 0, _ => True
  | d+1, stage =>
    (∀ f, fileOf key (stateAt key stage pinned).2 = some f →
      rate key stage (schedule d) (cap d) f ≤ q) ∧
    ∀ b, AttemptBound q d (next key stage (schedule d) (cap d) (attempts d) b)

theorem amplify {q p : ℝ} (hp : 0 ≤ p) (d : ℕ) (stage : Stage key)
    (trials : ∀ j < d, q ^ attempts j ≤ p)
    (bound : AttemptBound key schedule cap attempts q d stage) :
    ReachedBound key schedule cap attempts p d stage := by
  induction d generalizing stage with
  | zero => trivial
  | succ d ih =>
    rw [AttemptBound] at bound
    rw [ReachedBound]
    constructor
    · unfold CheckpointCheckedStage.loss
      cases row : fileOf key (stateAt key stage pinned).2 with
      | none => exact hp
      | some f =>
        have nn : 0 ≤ rate key stage (schedule d) (cap d) f :=
          expect_nonneg fun _ _ => by split <;> norm_num
        exact (pow_le_pow_left₀ nn (bound.1 f row) _).trans (trials d (by omega))
    · exact fun b => ih _ (fun j hj => trials j (by omega)) (bound.2 b)

theorem seven_attempts (d : ℕ) (stage : Stage key)
    (trials : ∀ j < d, 7 ≤ attempts j)
    (bound : AttemptBound key schedule cap attempts (1/2) d stage) :
    ReachedBound key schedule cap attempts (1/128) d stage := by
  refine amplify key schedule cap attempts (by norm_num) d stage ?_ bound
  intro j hj
  exact (pow_le_pow_of_le_one (by norm_num : (0:ℝ) ≤ 1/2) (by norm_num) (trials j hj)).trans
    (by norm_num)

theorem half_tail {m : ℕ} (hm : 0 < m) :
    (Nat.choose 64 m : ℝ) * (1/128 : ℝ) ^ m ≤ 1/2 := by
  have bound : (Nat.choose 64 m : ℝ) ≤ (64:ℝ) ^ m := by exact_mod_cast Nat.choose_le_pow 64 m
  calc
    _ ≤ (64:ℝ)^m * (1/128 : ℝ) ^ m := by gcongr
    _ = (1/2:ℝ)^m := by rw [← mul_pow]; norm_num
    _ ≤ _ := (pow_le_pow_of_le_one (by norm_num : (0:ℝ) ≤ 1/2) (by norm_num) hm).trans (by norm_num)

variable (r : State key) (f : File key.app (List.ofFn key.seed))
  (pending : (StageProjection.split r).2 = some f)
  (valid : f.Accepted key.lane.scheme (key.app.relation (List.ofFn key.seed)))
  (nonzero : f.fresh.1 ≠ 0)

include pending valid nonzero

theorem fixed_loss (c : Limits) (L n : ℕ) : CheckpointCheckedStage.loss key (pure r) c L n = 1 := by
  have row : fileOf key (stateAt key (pure r) pinned).2 = some f := by
    simpa only [fileOf,stateAt,simulateQ_pure,evalWithAnswerFn_pure] using pending
  have one : rate key (pure r) c L f = 1 := by
    rw [rate_eq _ _ _ _ _ row valid, ← CheckpointDeployedMass.stage_exact]
    simp [CheckpointFixedRow.deployed_missed key c L r f pending valid nonzero]
  rw [CheckpointCheckedStage.loss, row]
  simp [one]

theorem fixed_obstruction (schedule : ℕ → Limits) (cap attempts : ℕ → ℕ) (d : ℕ)
    {p : ℝ} (small : p < 1) : ¬ ReachedBound key schedule cap attempts p (d+1) (pure r) := by
  intro h
  rw [ReachedBound, fixed_loss key r f pending valid nonzero] at h
  exact small.not_ge h.1

end ProtogaLattice.Exec.IVC.CheckpointMissCount
