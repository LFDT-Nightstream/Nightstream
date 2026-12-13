import ProtogaLattice.Proofs.History.Checkpoint.Replay.UniformCredit

/-! # Excess rejection probability along successful replay prefixes -/

namespace ProtogaLattice.Exec.IVC.CheckpointUniformWords
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointReachedPair CheckpointHistoryReplay
  LaneCost Protocols.IVC Finset Fintype CheckpointCheckedStage CheckpointSingleProposal
  HistoryChainSoundness CheckpointCheckedHistory
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "world" => CheckpointDeployedWorld.world

variable (setup : KeyInput) (c : Limits) (L : ℕ)
local notation "proposals" => fun _ : ℕ => c
local notation "caps" => fun _ : ℕ => L
local notation "seven" => fun _ : ℕ => 7

noncomputable def excess (stage : Stage setup) : ℝ :=
  (fileOf setup (stateAt setup stage world).2).elim 0 fun f =>
    max 0 (missBound setup c stage L f ^ 7 - 1/128)

theorem stage_bound (one : c.inner = 1) (stage : Stage setup)
    (inv : Invariant 64 (stateAt setup stage world)) :
    loss setup stage c L 7 ≤ 1/128 + excess setup c L stage := by
  unfold CheckpointCheckedStage.loss excess
  cases pending : fileOf setup (stateAt setup stage world).2 with
  | none => norm_num
  | some f =>
    have valid := accepted_at setup stage f inv pending
    have nn : 0 ≤ rate setup stage c L f := expect_nonneg fun _ _ => by split <;> norm_num
    refine (pow_le_pow_left₀ nn (attempt_le setup c stage L f one pending valid) 7).trans ?_
    exact sub_le_iff_le_add'.mp (le_max_right _ _)

noncomputable def surcharge : (d : ℕ) → Stage setup → ℝ
  | 0, _ => 0
  | d+1, stage => (127/128:ℝ)^d * excess setup c L stage +
      𝔼 b, if (output setup stage c L 7 b).isSome then
        surcharge d (next setup stage c L 7 b) else 0

theorem mass_bound (one : c.inner = 1) (d : ℕ) (stage : Stage setup)
    (inv : Invariant 64 (stateAt setup stage world)) :
    mass setup proposals caps seven d stage ≤ 1 - (127/128:ℝ)^d + surcharge setup c L d stage := by
  induction d generalizing stage with
  | zero => simp [CheckpointCheckedHistory.mass,surcharge]
  | succ d ih =>
    let r := (127/128:ℝ)^d
    let fee := fun b => if (output setup stage c L 7 b).isSome then
      surcharge setup c L d (next setup stage c L 7 b) else 0
    let miss := fun b => if (output setup stage c L 7 b).isNone then (1:ℝ) else 0
    let rest := fun b => if (output setup stage c L 7 b).isSome then
      mass setup proposals caps seven d (next setup stage c L 7 b) else 0
    have point (b) : rest b ≤ (1-r) + fee b - miss b * (1-r) := by
      have child := ih _ (safe_step setup stage c L 64 7 b inv)
      unfold rest fee miss r
      cases hit : output setup stage c L 7 b <;> simp [child]
    have avg := expect_le_expect (s := univ) fun b _ => point b
    rw [expect_sub_distrib,expect_add_distrib,Fintype.expect_const,←expect_mul,
      show (𝔼 b, miss b) = loss setup stage c L 7 from exhaustion ..] at avg
    have localCost := mul_le_mul_of_nonneg_left (stage_bound setup c L one stage inv)
      (show 0 ≤ r by unfold r; positivity)
    rw [CheckpointCheckedHistory.mass,surcharge,pow_succ (127/128:ℝ) d]
    change loss setup stage c L 7 + (𝔼 b, rest b) ≤ 1 - r * (127/128) +
      (r * excess setup c L stage + (𝔼 b, fee b))
    linarith only [avg,localCost]

theorem retained : (3:ℝ)/5 ≤ (127/128:ℝ)^64 := by norm_num

theorem no_excess (stage : Stage setup)
    (good : ∀ f, fileOf setup (stateAt setup stage world).2 = some f →
      missBound setup c stage L f ≤ 1/2) : excess setup c L stage = 0 := by
  unfold excess
  cases pending : fileOf setup (stateAt setup stage world).2 with
  | none => rfl
  | some f =>
    apply max_eq_left
    apply sub_nonpos.mpr
    have bound := (show Odd 7 by decide).strictMono_pow.monotone (good f pending)
    exact bound.trans (by norm_num)

theorem fixed_excess (one : c.inner = 1) (r : State setup)
    (inv : Invariant 64 (stateAt setup (pure r) world))
    (f : File setup.app (List.ofFn setup.seed)) (pending : (StageProjection.split r).2 = some f)
    (valid : f.Accepted setup.lane.scheme (setup.app.relation (List.ofFn setup.seed)))
    (nonzero : f.fresh.1 ≠ 0) :
    127/128 ≤ excess setup c L (pure r) := by
  have bound := stage_bound setup c L one (pure r) inv
  rw [CheckpointMissCount.fixed_loss setup r f pending valid nonzero] at bound
  linarith only [bound]

end ProtogaLattice.Exec.IVC.CheckpointUniformWords
