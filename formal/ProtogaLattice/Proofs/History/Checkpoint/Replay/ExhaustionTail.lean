import ProtogaLattice.Proofs.History.Checkpoint.Replay.MissCount

/-! # Exhaustion of adaptive retry batches on the original history tape -/

namespace ProtogaLattice.Exec.IVC.CheckpointMissCount

open Protocols.IVC AdaptiveFoldGame LaneCost CheckpointCheckedHistory CheckpointReachedPair
  CheckpointPermutation OracleComp OracleSpec Finset Fintype
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1

variable (key : KeyInput) (schedule : ℕ → CheckpointHistoryReplay.Limits) (cap attempts : ℕ → ℕ)
  (p : ℝ)

def ReachedBound : (d : ℕ) → Stage key → Prop
  | 0, _ => True
  | d+1, stage =>
    CheckpointCheckedStage.loss key stage (schedule d) (cap d) (attempts d) ≤ p ∧
    ∀ b, ReachedBound d (CheckpointCheckedStage.next key stage (schedule d) (cap d) (attempts d) b)

theorem tail (hp : 0 ≤ p) (d m : ℕ) (stage : Stage key)
    (bound : ReachedBound key schedule cap attempts p d stage) :
    (𝔼 t, if m ≤ misses key schedule cap attempts d stage t then (1 : ℝ) else 0) ≤
      (d.choose m : ℝ) * p ^ m := by
  induction d generalizing stage m with
  | zero =>
    cases m with
    | zero => simp
    | succ m => simp [misses, Nat.choose_eq_zero_of_lt (Nat.succ_pos m)]
  | succ d ih =>
    cases m with
    | zero => simp
    | succ m =>
      let event := fun t =>
        if m+1 ≤ misses key schedule cap attempts (d+1) stage t then (1 : ℝ) else 0
      let exhausted := fun b =>
        (CheckpointCheckedStage.output key stage (schedule d) (cap d) (attempts d) b).isNone
      have split : (𝔼 t, event t) = 𝔼 b, 𝔼 rest, event (b, rest) :=
        (congrArg (fun S => S.expect event) univ_product_univ.symm).trans (expect_product _ _ event)
      rw [ReachedBound] at bound
      calc
        _ = 𝔼 b, 𝔼 rest, event (b, rest) := split
        _ ≤ 𝔼 b, ((if exhausted b then (1 : ℝ) else 0) * (d.choose m * p ^ m) +
            d.choose (m+1) * p ^ (m+1)) := by
          apply expect_le_expect
          intro b _
          have child := fun j => ih j _ (bound.2 b)
          unfold exhausted
          cases h : (CheckpointCheckedStage.output key stage (schedule d) (cap d) (attempts d) b).isNone with
          | false =>
            simp only [event, misses, h, Bool.false_eq_true,
              ite_false, zero_add, zero_mul]
            exact child (m+1)
          | true =>
            simp only [event, misses, h, ite_true, one_mul,
              Nat.add_comm 1, Nat.succ_le_succ_iff]
            exact (child m).trans (le_add_of_nonneg_right (by positivity))
        _ ≤ p * (d.choose m * p ^ m) + d.choose (m+1) * p ^ (m+1) := by
          rw [expect_add_distrib, Fintype.expect_const, ← expect_mul]
          exact add_le_add_left (mul_le_mul_of_nonneg_right
            ((CheckpointCheckedStage.exhaustion ..).trans_le bound.1) (by positivity)) _
        _ = _ := by rw [Nat.choose_succ_succ, Nat.cast_add, pow_succ]; ring

variable (hp : 0 ≤ p) (A : CheckpointClearHistory.Producer key)
local notation "world" => CheckpointDeployedWorld.world
local notation "claim" => CheckpointClearHistory.original key A world
local notation "first" => CheckpointClearHistory.start key A
local notation "out" => fun t => evalWithAnswerFn (answers world) (simulateQ (lower key.app (List.ofFn key.seed))
  (CheckpointCheckedHistory.run key schedule cap attempts A t))

include hp in
theorem loss_tail (accepted : clearAccepts key.app (List.ofFn key.seed) claim)
    (bound : ReachedBound key schedule cap attempts p 64 first) :
    (𝔼 t : Coins schedule attempts 64, if (out t).isNone then (1 : ℝ) else 0) ≤
      (Nat.choose 64 (65 - (claim).steps) : ℝ) * p ^ (65 - (claim).steps) := by
  refine le_trans ?_ (tail key schedule cap attempts p hp 64 (65 - (claim).steps) first bound)
  apply expect_le_expect
  intro t _
  cases h : out t with
  | none => simp [stalled key schedule cap attempts A accepted t h]
  | some => simp; split <;> norm_num

end ProtogaLattice.Exec.IVC.CheckpointMissCount
