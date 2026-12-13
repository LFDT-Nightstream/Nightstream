import ProtogaLattice.Proofs.History.Checkpoint.Ideal.StoppedDraw

/-! # Transferring sampler loss across retries with a row budget -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput Finset Fintype
open scoped BigOperators
open FinalResponse

variable {X Y R : Type}

def walkRows (draw : X → Option (Option R × ℕ)) : (n : ℕ) → Retry.Tape X n → ℕ → Option R
  | 0, _, _ => none
  | n+1, (x,t), L => (draw x).bind fun o =>
    if o.2 ≤ L then
      match o.1 with
      | none => walkRows draw n t (L - o.2)
      | some r => some r
    else none

variable [Fintype X] [Nonempty X] [Fintype Y] [Nonempty Y]

theorem walk_transfer (draw : X → Option (Option R × ℕ)) (view : Y → Option R × ℕ)
    (loss : R → ℝ) (δ : ℝ) (nonneg : 0 ≤ δ)
    (step : ∀ g : Option R × ℕ → ℝ, (∀ r, 0 ≤ g r) →
      (𝔼 x, withAbort g (draw x)) ≤ 𝔼 y, (g (view y) + δ * ((view y).2:ℝ)))
    (pos : ∀ r, 0 ≤ loss r) (n L : ℕ) :
    (𝔼 t, withAbort loss (walkRows draw n t L)) ≤
      (𝔼 t, withAbort loss (walkRows (fun y => some (view y)) n t L)) +
      δ * 𝔼 t : Retry.Tape Y n, (prefixCost (fun y => (view y).2) n t
        (Retry.search (fun y => (view y).1.isSome) n t).2:ℝ) := by
  induction n generalizing L with
  | zero => simp [walkRows,prefixCost,withAbort]
  | succ n ih =>
    let g := fun o : Option R × ℕ =>
      if o.2 ≤ L then
        match o.1 with
        | none => 𝔼 t, withAbort loss (walkRows draw n t (L - o.2))
        | some r => loss r
      else 1
    have lo (o) : 0 ≤ g o := by
      unfold g
      split
      · split
        · apply expect_nonneg
          intro t _
          cases walkRows draw n t (L - o.2) with
          | none => exact zero_le_one
          | some r => exact pos r
        · exact pos _
      · exact zero_le_one
    have eq (x : X) : (𝔼 t : Retry.Tape X n, withAbort loss (walkRows draw (n+1) (x,t) L)) =
        withAbort g (draw x) := by
      cases h : draw x with
      | none => simp [walkRows,h,withAbort]
      | some o =>
        by_cases ok : o.2 ≤ L <;> cases hit : o.1 <;> simp [walkRows,h,withAbort,g,ok,hit]
    rw [Retry.mean_step,Retry.mean_step (α := Y),Retry.mean_step (α := Y)]
    simp_rw [eq]
    refine (step g lo).trans ?_
    rw [Finset.mul_expect,← expect_add_distrib]
    refine expect_le_expect fun y _ => ?_
    have tail : 0 ≤ δ * 𝔼 t : Retry.Tape Y n, (prefixCost (fun y => (view y).2) n t
        (Retry.search (fun y => (view y).1.isSome) n t).2:ℝ) :=
      mul_nonneg nonneg (expect_nonneg fun _ _ => by positivity)
    by_cases ok : (view y).2 ≤ L <;> cases hit : (view y).1 <;>
      simp [g,walkRows,withAbort,ok,hit,Retry.search,prefixCost,prefix_zero,expect_add_distrib,mul_add]
    · rw [add_left_comm, add_comm _ (δ * ((view y).2:ℝ))]
      exact add_le_add_right (ih (L - (view y).2)) _
    · exact tail

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
