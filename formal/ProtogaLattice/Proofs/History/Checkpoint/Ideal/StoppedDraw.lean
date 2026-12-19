import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SamplingLoss
import ProtogaLattice.Proofs.History.Checkpoint.Replay.DrawCost

/-! # Charging sampler failure only until the first selected trial -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput Finset Fintype
open scoped BigOperators
open FinalResponse
variable {X Y R : Type} [Fintype X] [Nonempty X] [Fintype Y] [Nonempty Y]

noncomputable def stopped (test : X → Bool) (loss : X → ℝ) (n : ℕ) :=
  𝔼 t, withAbort loss (Retry.search test n t).1

theorem stopped_step (test : X → Bool) (loss : X → ℝ) (n : ℕ) :
    stopped test loss (n+1) = 𝔼 x, if test x then loss x else stopped test loss n := by
  unfold stopped
  rw [Retry.mean_step]
  apply expect_congr rfl
  intro x _
  cases h : test x <;> simp [Retry.search,h,withAbort]

def done (test : R → Bool) (r : Option R) := (r.map test).getD true

variable (draw : X → Option R) (view : Y → R) (test : R → Bool) (loss : R → ℝ)
local notation "D" => done test ∘ draw
local notation "T" => test ∘ view
local notation "F" => withAbort loss ∘ draw
local notation "G" => loss ∘ view

theorem stopped_loss (price : Y → ℕ) (δ : ℝ)
    (step : ∀ g : R → ℝ, (∀ r, 0 ≤ g r) →
      (𝔼 x, withAbort g (draw x)) ≤ 𝔼 y, (g (view y) + δ * (price y:ℝ)))
    (pos : ∀ r, 0 ≤ loss r) (n : ℕ) :
    stopped D F n ≤ stopped T G n +
      δ * 𝔼 t : Retry.Tape Y n, (prefixCost price n t (Retry.search T n t).2:ℝ) := by
  rw [search_cost]
  induction n with
  | zero => simp [stopped,Retry.search,withAbort,Retry.calls]
  | succ n ih =>
    let g := fun r => if test r then loss r else stopped D F n
    have lo : 0 ≤ stopped D F n := by
      apply expect_nonneg
      intro t _
      cases (Retry.search D n t).1 with
      | none => exact zero_le_one
      | some x =>
        change 0 ≤ withAbort loss (draw x)
        cases draw x with
        | none => exact zero_le_one
        | some r => exact pos r
    have h := step g (fun r => by unfold g; split; exact pos r; exact lo)
    rw [stopped_step,stopped_step,Retry.calls]
    have eq (x : X) : (if D x then F x else stopped D F n) = withAbort g (draw x) := by
      simp only [Function.comp_apply]
      cases draw x <;> rfl
    simp_rw [eq]
    refine h.trans ?_
    rw [expect_add_distrib,← Finset.mul_expect]
    let fee := δ * ((𝔼 y, (price y:ℝ)) * Retry.calls (Retry.rejects T) n)
    have bound (y : Y) : g (view y) ≤
        (if T y then G y else stopped T G n) + (if T y then (0:ℝ) else 1) * fee := by
      simp only [g,Function.comp_apply]
      by_cases pick : test (view y) = true <;> simp [pick,fee,ih]
    have avg := expect_le_expect (s := univ) (fun y _ => bound y)
    rw [expect_add_distrib,← Finset.expect_mul] at avg
    refine (add_le_add_left avg _).trans_eq ?_
    unfold fee Retry.rejects
    ring

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
