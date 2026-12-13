import ProtogaLattice.Proofs.History.Checkpoint.Ideal.StreamMean

/-! # Tail probability of adaptive bit requests and loss of any report event -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Source
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open scoped BigOperators Classical

variable {C D α : Type} [Fintype C] [Fintype D] (u v : ℕ)

theorem compare_law (p : Source C D α) (f g h : α → ℕ → ℝ)
    (le : ∀ x i, f x i ≤ g x i + h x i) :
    p.law u v f ≤ p.law u v g + p.law u v h := by
  induction p generalizing f g h with
  | finish x => exact le x 0
  | coin next ih | packet next ih =>
    rw [law,law,law,← expect_add_distrib]
    exact expect_le_expect fun c _ => ih c _ _ _ (fun x i => le x _)

theorem divide_law (p : Source C D α) (g : α → ℕ → ℝ) (z : ℝ) :
    p.law u v (fun x i => g x i / z) = p.law u v g / z := by
  induction p generalizing g with
  | finish => rfl
  | coin next ih | packet next ih =>
    rw [law,law,div_eq_mul_inv,Finset.expect_mul]
    exact expect_congr rfl fun c _ => (ih c _).trans (div_eq_mul_inv _ _)

variable [Nonempty C] [Nonempty D]

theorem tail (p : Source C D α) (B : ℕ) :
    p.law u v (fun _ i => indicator (B < i)) ≤ p.mean u v / ((B:ℝ)+1) := by
  conv_rhs => rw [mean,← divide_law,← zero_add (law u v _ p),← constant_law u v p 0]
  apply compare_law
  intro _ i
  rw [zero_add,indicator]
  split
  next h =>
    rw [le_div_iff₀ (by positivity),one_mul]
    exact_mod_cast (show B+1 ≤ i from h)
  next => positivity

omit [Nonempty C] [Nonempty D] in
theorem event_loss (p : Source C D α) (B : ℕ) (event : α → Prop) :
    p.law u v (fun x _ => indicator (event x)) ≤
      p.law u v (fun x i => if i ≤ B then indicator (event x) else 0) +
      p.law u v (fun _ i => indicator (B < i)) := by
  apply compare_law
  intro x i
  by_cases hi : i ≤ B
  · simp [hi,not_lt_of_ge hi,indicator]
  · by_cases h : event x <;> norm_num [hi,h,indicator,lt_of_not_ge hi]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Source
