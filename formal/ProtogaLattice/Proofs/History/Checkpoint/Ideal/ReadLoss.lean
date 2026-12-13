import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RoundLoss
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Stopped

/-! # The permutation read loss per reached outer trial -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockVisit CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus

open CheckpointPairPresence (retryCharge)
attribute [local irreducible] Good candidate

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n : ℕ)

noncomputable def timeoutLoss :=
  𝔼 i, onInvalid A (initial a seed slack m) (rerun a seed A slack m)
    (fun s _ => (rejection A (initial a seed slack m) (rerun a seed A slack m) s)^n) i

variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Q^5)
include budget room

theorem paid_reads :
    (𝔼 i, allowance A (initial a seed slack m) (rerun a seed A slack m) n i) ≤
      timeoutLoss a seed A slack m n + readFee N * extra a seed A slack m n := by
  let H := initial a seed slack m
  let G := rerun a seed A slack m
  have cost (s : Statement seed) (w : Openings) : hitRate A H s w ≤ readFee N :=
    (same_rate (B := Coin slack) A (environment a seed) s m w).le.trans
      (fixed_read a seed A s w N budget room)
  rw [timeoutLoss,extra,Finset.mul_expect,← expect_add_distrib]
  refine expect_le_expect fun i _ => ?_
  unfold allowance repeats onInvalid
  split
  · simp
  next r _ =>
    dsimp only
    split
    · simp
    next =>
      split
      · simp
      · let s := statement a seed r.1
        have lo : 0 ≤ rejection A H G s := expect_nonneg fun _ _ => by split <;> norm_num
        exact add_le_add le_rfl (mul_le_mul_of_nonneg_right (cost s _) (Retry.calls_nonneg lo n))

theorem charged_loss :
    (𝔼 i, 𝔼 t, failure A (initial a seed slack m) (rerun a seed A slack m) n i t) ≤
      retryCharge N m slack + (𝔼 i, aliasLoss A (initial a seed slack m) (rerun a seed A slack m) i) +
      (timeoutLoss a seed A slack m n + readFee N * extra a seed A slack m n) :=
  (stopped_loss a seed A slack m n N budget room).trans
    (add_le_add le_rfl (paid_reads a seed A slack m n N budget room))

theorem support_loss :
    (𝔼 i, 𝔼 t, failure A (initial a seed slack m) (rerun a seed A slack m) n i t) ≤
      retryCharge N m slack + (𝔼 i, aliasLoss A (initial a seed slack m) (rerun a seed A slack m) i) +
      (sources a seed A).card * (readFee N + 1/((n:ℝ)+1)) := by
  refine (transfer a seed A slack m n N budget room).trans (add_le_add le_rfl ?_)
  rw [← nsmul_eq_mul,← sum_const]
  exact sum_le_sum fun s _ => add_le_add (worst_read a seed A s N budget room) le_rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
