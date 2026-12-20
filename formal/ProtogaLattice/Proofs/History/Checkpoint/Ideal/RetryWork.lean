import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RetryRate

/-! # Expected draws and permutation calls of the stopped replay -/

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
open CheckpointBlockChosen (siteStats capacityLoss)
open RoK.PermQuery (answer)

noncomputable def replayDraws (N m slack : ℕ) : ℝ :=
  inflation slack * N + m * capacityLoss N

noncomputable def replayCalls (N m slack : ℕ) : ℝ :=
  3*N+1 + replayDraws N m slack * (2*N)

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n : ℕ)
local notation "P" => forward (checkedProgram a seed A)

theorem selected_draws (p : World) :
    (𝔼 bits, ((CheckpointPhysicalPair.counted a seed A slack m bits p).2 : ℝ)) ≤
      inflation slack * (CheckpointBlockChosen.selected a seed A p m).2 + m * indicator (escape a seed A p) := by
  unfold CheckpointBlockChosen.selected
  dsimp only
  rw [CheckpointBlockChosen.record_value]
  dsimp only
  change _ ≤ inflation slack * (match (P).run (answer p) with
    | none => ((0,0):ℝ×ℝ)
    | some r => if escape a seed A p then (1,0) else
      match (inspect (finalInput a seed r.1 p) P []).run (answer p) with
      | .found s => siteStats a seed (finalInput a seed r.1 p) s p m | _ => (1,0)).2 + _
  by_cases dirty : escape a seed A p
  · apply le_trans (b := (m:ℝ)) (expect_le univ_nonempty fun bits _ => ?_)
    · cases (P).run (answer p) <;> simp [indicator,dirty]
    · exact_mod_cast CheckpointPhysicalPair.retries_le a seed A slack m bits p
  simp only [indicator,ite_eq_right dirty,mul_zero,add_zero]
  unfold CheckpointPhysicalPair.counted
  dsimp only
  cases raw : (P).run (answer p) with
  | none => simp
  | some row =>
    dsimp only
    cases (inspect (finalInput a seed row.1 p) P []).run (answer p) with
    | previous | inverse | absent => simp
    | found s =>
      by_cases live : RoK.Agrees p s.before ∧ finalInput a seed row.1 p ∉ s.before.map Prod.fst ∧ s.before.length < Q^5
      · simp only [siteStats,dite_eq_left live,CheckpointPhysicalPair.resume]
        exact trial_cost ⟨p,live.1⟩ live.2.1 live.2.2 _ slack m
      · simp only [siteStats,dite_eq_right live,Nat.cast_zero,Fintype.expect_const,mul_zero,le_refl]

variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Q^5)
include budget room

theorem mean_draws :
    (𝔼 p, 𝔼 bits, ((CheckpointPhysicalPair.counted a seed A slack m bits p).2 : ℝ)) ≤
      replayDraws N m slack := by
  apply le_trans (expect_le_expect fun p _ => selected_draws a seed A slack m p)
  simp only [expect_add_distrib,← Finset.mul_expect]
  exact add_le_add
    (mul_le_mul_of_nonneg_left (CheckpointBlockChosen.selected_retry a seed A N m budget room).2
      (zero_le_one.trans (unit_le_inflation _)))
    (mul_le_mul_of_nonneg_left (escape_rate a seed A N budget room) (Nat.cast_nonneg m))

theorem mean_calls :
    (𝔼 i, (pairCalls a seed A slack m i:ℝ)) ≤ replayCalls N m slack := by
  have point (p : World) (bits : Bits slack m) :
      (pairCalls a seed A slack m (p,bits):ℝ) ≤
        3*(N:ℝ)+1+((CheckpointPhysicalPair.counted a seed A slack m bits p).2:ℝ)*(2*N) := by
    have limit := CheckpointPairMean.program_stops a seed A N p slack m bits budget
    rw [CheckpointPairOpening.trace] at limit
    exact_mod_cast limit
  rw [← univ_product_univ,expect_product]
  apply le_trans (expect_le_expect fun p _ => expect_le_expect fun bits _ => point p bits)
  simp only [expect_add_distrib,Fintype.expect_const,← Finset.expect_mul]
  exact add_le_add le_rfl (mul_le_mul_of_nonneg_right (mean_draws a seed A slack m N budget room) (by positivity))

theorem replay_work :
    (𝔼 i, 𝔼 t, (total A (initial a seed slack m) (rerun a seed A slack m) n
      (pairCalls a seed A slack m) i t:ℝ)) ≤ (1 + extra a seed A slack m n) * replayCalls N m slack := by
  rw [trace_identity]
  exact mul_le_mul_of_nonneg_left (mean_calls a seed A slack m N budget room)
    (add_nonneg zero_le_one (extra_range a seed A slack m n).1)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
