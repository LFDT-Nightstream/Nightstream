import ProtogaLattice.Proofs.History.Checkpoint.Replay.CachedHistory
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Excess

/-! # Pending folds after the cached replay on its own reached stages -/

namespace ProtogaLattice.Exec.IVC.CheckpointReplayCache
open AdaptiveFoldGame CheckpointReachedPair CheckpointHistoryReplay CheckpointUniformWords
  CheckpointCheckedStage LaneCost HistoryChainSoundness Protocols.IVC Finset Fintype
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "world" => CheckpointDeployedWorld.world

variable (k : KeyInput) (c : Limits) (L : ℕ)
local notation "cap" => fun a => allowance k a L world
local notation "hit" => fun a => output k a c (cap a) 7
local notation "step" => fun a => advance k a c L 7

noncomputable def pendingRate (d : ℕ) (stage : Stage k) : ℝ :=
  𝔼 t : BatchTape c d,
    if (fileOf k (stateAt k (drive k c L d stage t) world).2).isSome then 1 else 0

noncomputable def cachedExcess : (d : ℕ) → Stage k → ℝ
  | 0, _ => 0
  | d+1, stage => (127/128:ℝ)^d * excess k c (cap stage) stage +
      𝔼 b, if (hit stage b).isSome then cachedExcess d (step stage b) else 0

theorem pending_step (d : ℕ) (stage : Stage k) :
    pendingRate k c L (d+1) stage = 𝔼 b, pendingRate k c L d (step stage b) := by
  let stat := fun t : BatchTape c (d+1) =>
    if (fileOf k (stateAt k (drive k c L (d+1) stage t) world).2).isSome then (1:ℝ) else 0
  have split : (𝔼 t, stat t) = 𝔼 b, 𝔼 rest, stat (b,rest) :=
    (congrArg (fun S => S.expect stat) univ_product_univ.symm).trans (expect_product _ _ stat)
  exact split

attribute [local irreducible] advance drive
theorem pending_le (one : c.inner = 1) (d : ℕ) (stage : Stage k)
    (inv : Invariant d (stateAt k stage world)) (safe : Invariant 64 (stateAt k stage world)) :
    pendingRate k c L d stage ≤ 1 - (127/128:ℝ)^d + cachedExcess k c L d stage := by
  induction d generalizing stage with
  | zero =>
    have done : fileOf k (stateAt k stage world).2 = none := by
      have good := inv.2
      cases h : (stateAt k stage world).2.2 with
      | done =>
        change (StageProjection.split (_, (stateAt k stage world).2.2)).2 = none
        rw [h]
        rfl
      | fold =>
        rw [h] at good
        exact False.elim (Nat.not_succ_le_zero 0 (good.1.trans good.2.1))
    have same (t : BatchTape c 0) : drive k c L 0 stage t = stage := by rw [drive]
    simp only [pendingRate,cachedExcess,pow_zero,sub_self,add_zero]
    apply expect_le univ_nonempty
    intro t _
    rw [same t,done]
    simp
  | succ d ih =>
    let r := (127/128:ℝ)^d
    let fee := fun b => if (hit stage b).isSome then cachedExcess k c L d (step stage b) else 0
    let miss := fun b => if (hit stage b).isNone then (1:ℝ) else 0
    have point (b) : pendingRate k c L d (step stage b) ≤ 1-r + fee b + miss b * r := by
      unfold fee miss
      cases h : hit stage b with
      | none =>
        simp only [Option.isSome_none, Bool.false_eq_true, ite_false, Option.isNone_none, ite_true,
          one_mul,add_zero,sub_add_cancel]
        exact expect_le univ_nonempty fun _ _ => by split <;> norm_num
      | some val =>
        have same := advance_value k stage c L world 7 b
        have good : Invariant d (stateAt k (step stage b) world) := by
          rw [same]
          exact preserves k stage c _ d 7 b inv (Option.isSome_iff_exists.mpr ⟨val,h⟩)
        have stay : Invariant 64 (stateAt k (step stage b) world) := by
          rw [same]
          exact safe_step k stage c _ 64 7 b safe
        simpa only [Option.isSome_some,ite_true,Option.isNone_some,Bool.false_eq_true,ite_false,
          zero_mul,add_zero] using ih _ good stay
    have avg := expect_le_expect (s := univ) fun b _ => point b
    rw [expect_add_distrib,expect_add_distrib,Fintype.expect_const,←expect_mul,
      show (𝔼 b, miss b) = CheckpointCheckedStage.loss k stage c (cap stage) 7 from exhaustion ..] at avg
    have localCost := mul_le_mul_of_nonneg_right (stage_bound k c (cap stage) one stage safe)
      (show 0 ≤ r by unfold r; positivity)
    rw [pending_step,cachedExcess,pow_succ (127/128:ℝ) d]
    refine avg.trans ?_
    change 1-r + (𝔼 b, fee b) + _ ≤ 1 - r * (127/128) +
      (r * excess k c (cap stage) stage + (𝔼 b, fee b))
    linarith only [localCost]

theorem history_loss (one : c.inner = 1) (A : CheckpointClearHistory.Producer k)
    (accepted : clearAccepts k.app (List.ofFn k.seed) (CheckpointClearHistory.original k A world)) :
    let start := CheckpointClearHistory.start k A
    pendingRate k c L 64 start ≤ 2/5 + cachedExcess k c L 64 start := by
  have init : Invariant 64 (stateAt k (CheckpointClearHistory.start k A) world) := by
    rw [CheckpointClearHistory.start_value]
    exact initial _ (ClearVerifierDepth.accepted_steps _ _ _ accepted) accepted
  exact (pending_le k c L one 64 _ init init).trans (add_le_add (by linarith only [retained]) le_rfl)

end ProtogaLattice.Exec.IVC.CheckpointReplayCache
