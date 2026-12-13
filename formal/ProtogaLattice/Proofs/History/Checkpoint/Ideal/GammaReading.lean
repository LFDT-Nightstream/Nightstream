import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LoggedReading
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RetryWork

/-! # Forward queries for a saved final fork and their expected cost on clean worlds -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer escape checkedProgram)
open CheckpointPermutation (Block)
open CheckpointBlockExposure (verified forward)
open CheckpointBlockWork (MixedBound)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m : ℕ)

noncomputable def reading (b : Bits slack m) : RoK.OracleComp Block Block (Option (Lazy.Saved a seed)) :=
  Option.map (Lazy.saveReading a seed) <$> CheckpointPairProgram.run a seed A slack m b

theorem reading_run (b : Bits slack m) (p : World) (clean : ¬escape a seed A p) :
    (reading a seed A slack m b).run p = (retained a seed A slack m (p,b)).map Lazy.saveFork := by
  rw [reading,RoK.OracleComp.run_map]
  exact (Lazy.kept_reading a seed A slack m (p,b) clean).symm

theorem reading_bound (b : Bits slack m) (p : World) (N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) :
    ((reading a seed A slack m b).trace p).length ≤ CheckpointPairFuel.limit N m := by
  rw [reading,RoK.OracleComp.trace_map]
  exact CheckpointPairCalls.run_bound a seed A N p slack m b budget

variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Params.v1Modulus^5)
include budget

theorem reading_cost (R : ℝ)
    (limit : (𝔼 p : World, (CheckpointBlockChosen.selected a seed A p m).2) ≤ R) :
    (𝔼 p : World, if escape a seed A p then 0 else
      𝔼 b, (((reading a seed A slack m b).trace p).length:ℝ)) ≤ 3*(N:ℝ)+1 + inflation slack * R * (2*N) := by
  have point (p : World) :
      (if escape a seed A p then 0 else 𝔼 b, (((reading a seed A slack m b).trace p).length:ℝ)) ≤
        3*(N:ℝ)+1 + inflation slack * (CheckpointBlockChosen.selected a seed A p m).2 * (2*N) := by
    by_cases dirty : escape a seed A p
    · rw [ite_eq_left dirty]
      unfold CheckpointBlockChosen.selected
      dsimp only
      rw [CheckpointBlockChosen.record_value]
      dsimp only
      unfold escape at dirty
      cases (forward (checkedProgram a seed A)).run (RoK.PermQuery.answer p) <;> simp [dirty] <;> positivity
    rw [ite_eq_right dirty]
    have draws := selected_draws a seed A slack m p
    simp only [indicator,ite_eq_right dirty,mul_zero,add_zero] at draws
    have calls (b : Bits slack m) :
        (((reading a seed A slack m b).trace p).length:ℝ) ≤
          3*(N:ℝ)+1 + ((CheckpointPhysicalPair.counted a seed A slack m b p).2:ℝ) * (2*N) := by
      rw [reading,RoK.OracleComp.trace_map]
      exact_mod_cast CheckpointPairCalls.run_stops a seed A N p slack m b budget
    apply le_trans (expect_le_expect fun b _ => calls b)
    rw [expect_add_distrib,Fintype.expect_const,← Finset.expect_mul]
    exact add_le_add le_rfl (mul_le_mul_of_nonneg_right draws (by positivity))
  apply le_trans (expect_le_expect fun p _ => point p)
  simp only [expect_add_distrib,Fintype.expect_const,← Finset.expect_mul,← Finset.mul_expect]
  exact add_le_add le_rfl (mul_le_mul_of_nonneg_right
    (mul_le_mul_of_nonneg_left limit
      (zero_le_one.trans (unit_le_inflation _))) (by positivity))

include room in
theorem reading_mean :
    (𝔼 p : World, if escape a seed A p then 0 else
      𝔼 b, (((reading a seed A slack m b).trace p).length:ℝ)) ≤ replayCalls N 0 slack := by
  simpa only [replayCalls,replayDraws,Nat.cast_zero,zero_mul,add_zero] using
    reading_cost a seed A slack m N budget N (CheckpointBlockChosen.selected_retry a seed A N m budget room).2

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
