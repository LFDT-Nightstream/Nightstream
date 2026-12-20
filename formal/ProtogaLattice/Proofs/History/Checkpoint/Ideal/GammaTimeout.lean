import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaResidual
import ProtogaLattice.Proofs.History.Checkpoint.Limits.Capped.Stage

/-! # Hard forward query limit for the original-statement report -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer escape)
open CheckpointGamma (E)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] retained result certificate candidate joinForks
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (slack m n : ℕ)

open CheckpointPairFuel (cutoff cutoff_bound cutoff_value)
open HistoryFoldCollision
variable (L : ℕ)
local notation "full" => report a seed A slack m n
local notation "driver" => forkProgram a seed A slack m n

noncomputable def capped (t : Retry.Tape E n) (b : Bits slack m) := cutoff L ((full) t b)

local notation "runAt" => capped a seed A slack m n L

theorem capped_bound (t : Retry.Tape E n) (b : Bits slack m) :
    ((runAt) t b).QueryBound L :=
  cutoff_bound ..

theorem capped_sound (t : Retry.Tape E n) (b : Bits slack m) (p : World) (e : ReturnProof a seed)
    (hit : ((runAt) t b).run p = some e) :
    ∃ r, result A (environment a seed p) = some r ∧ Proves (statement a seed r.1) e := by
  unfold capped at hit
  by_cases fits : (((full) t b).trace p).length ≤ L
  · rw [cutoff_value p L _ fits] at hit
    exact report_sound a seed A slack m n t b p e hit
  · rw [CheckpointCappedStage.exhausted p L _ (Nat.lt_of_not_ge fits)] at hit
    exact nomatch hit

private theorem cut_charge {X Y Z : Type} (P : X → Y) (C : RoK.OracleComp X Y (Option Z)) (acc : Prop) :
    indicator (acc ∧ (cutoff L C).run P = none) ≤
      indicator (acc ∧ C.run P = none) + ((C.trace P).length:ℝ) / (L+1) := by
  by_cases fits : (C.trace P).length ≤ L
  · rw [cutoff_value P L _ fits]
    exact le_add_of_nonneg_right (by positivity)
  · have high : (1:ℝ) ≤ ((C.trace P).length:ℝ) / (L+1) := by
      rw [le_div_iff₀ (by positivity),one_mul]
      exact_mod_cast Nat.lt_of_not_ge fits
    refine le_trans (b := (1:ℝ)) ?_ (le_add_of_nonneg_of_le ?_ high)
    all_goals unfold indicator; split <;> norm_num

variable (g : Predictor seed) (N : ℕ)
  (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Params.v1Modulus^5)

noncomputable def cappedLoss (N slack m n L : ℕ) : ℝ :=
  pairLoss N m n slack + predictionFee N + forkCost N slack / (L+1)

include budget room in
theorem capped_loss :
    (𝔼 p : World, 𝔼 t, 𝔼 b, indicator ((result A (environment a seed p)).isSome ∧
      ((runAt) t b).run p = none)) ≤ cappedLoss N slack m n L + residualMass a seed A slack m n g := by
  unfold cappedLoss
  rw [add_right_comm]
  refine le_trans ?_ (add_le_add (report_loss a seed A slack m n g N budget room)
    (div_le_div_of_nonneg_right (fork_expected a seed A slack m n N budget room) (by positivity)))
  rw [div_eq_mul_inv,Finset.expect_mul,← expect_add_distrib]
  refine expect_le_expect fun p _ => ?_
  rw [Finset.expect_mul,← expect_add_distrib]
  refine expect_le_expect fun t _ => ?_
  rw [Finset.expect_mul,← expect_add_distrib]
  refine expect_le_expect fun b _ => ?_
  rw [← report_trace,← div_eq_mul_inv]
  exact cut_charge L p ((full) t b) _

theorem cap_margin :
    cappedLoss (2^20) 16 (2^142) (2^142) (2^147) < 1/2^100 ∧
    (1:ℝ)/2^58 < forkCost (2^20) 16 / (2^100+1) := by
  constructor
  · refine lt_of_le_of_lt (add_le_add le_rfl ?_) report_margin
    norm_num [forkCost,replayCalls,replayDraws,inflation]
  · norm_num [forkCost,replayCalls,replayDraws,inflation]

theorem fork_profile :
    pairLoss (2^20) (2^142) (2^142) 16 < 1/2^100 ∧
    forkCost (2^20) 16 < 2^43 ∧
    cappedLoss (2^20) 16 (2^142) (2^142) (2^147) < 1/2^100 ∧
    (1:ℝ)/2^58 < forkCost (2^20) 16 / (2^100+1) :=
  ⟨pair_margin,cost_margin,cap_margin⟩

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
