import ProtogaLattice.Proofs.History.Checkpoint.Ideal.TraceLaw

/-! # Probability lost to finite packets on adaptive traces -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput Finset Fintype
open scoped BigOperators

variable {S α : Type} [DecidableEq S] {M w : ℕ}
variable [Fintype S] {L : ℕ}

noncomputable def gap (M w L : ℕ) : ℝ := 1 - ((M-L : ℕ):ℝ) / (2:ℝ)^w

omit [DecidableEq S] [Fintype S] in
theorem gap_nonneg (fit : M ≤ 2^w) (L : ℕ) : 0 ≤ gap M w L := by
  rw [gap,sub_nonneg,div_le_iff₀ (by positivity),one_mul]
  exact_mod_cast (Nat.sub_le M L).trans fit

theorem reject_range (fit : Fintype.card S ≤ 2^w) (h : Hist S) :
    0 ≤ reject h w ∧ reject h w ≤ 1 := by
  rw [reject,sub_nonneg,div_le_iff₀ (by positivity),one_mul]
  refine ⟨?_,sub_le_self _ (by positivity)⟩
  exact_mod_cast (Fintype.card_subtype_le _).trans fit

theorem reject_le (h : Hist S) (size : h.length ≤ L) :
    reject h w ≤ gap (Fintype.card S) w L := by
  apply sub_le_sub_left
  apply div_le_div_of_nonneg_right _ (by positivity)
  exact_mod_cast (Nat.sub_le_sub_left size _).trans (CheckpointLambdaUniform.unused_card h)

variable (fit : Fintype.card S ≤ 2^w) (k : ℕ)
include fit

theorem survival_range (fuel : ℕ) (h tr : Hist S) :
    0 ≤ survival w k fuel h tr ∧ survival w k fuel h tr ≤ 1 := by
  induction tr generalizing h fuel with
  | nil => simp [survival]
  | cons e tr ih =>
    obtain ⟨x,y⟩ := e
    rw [survival]
    split
    · exact ih _ _
    split
    · simp
    obtain ⟨lo,hi⟩ := reject_range fit h
    obtain ⟨a,b⟩ := ih (fuel-1) ((x,y)::h)
    exact ⟨mul_nonneg (sub_nonneg.mpr (pow_le_one₀ lo hi)) a,
      (mul_le_of_le_one_left a (sub_le_self _ (pow_nonneg lo k))).trans b⟩

theorem loss_le (fuel : ℕ) (h tr : Hist S) (size : h.length+fuel ≤ L)
    (room : freshCount h tr ≤ fuel) :
    1-survival w k fuel h tr ≤ (freshCount h tr:ℝ) * gap (Fintype.card S) w L ^ k := by
  induction tr generalizing h fuel with
  | nil => simp [survival,freshCount]
  | cons e tr ih =>
    obtain ⟨x,y⟩ := e
    rw [freshCount] at room ⊢
    rw [survival]
    split
    next seen =>
      rw [ite_eq_left seen] at room
      exact ih _ _ size room
    next fresh =>
      rw [ite_eq_right fresh] at room
      rw [ite_eq_right (by omega : fuel ≠ 0),Nat.cast_add,Nat.cast_one]
      have tail := ih (fuel-1) ((x,y)::h) (by simp only [List.length_cons]; omega) (by omega)
      have lo := (reject_range fit h).1
      have head := (mul_le_of_le_one_right (pow_nonneg lo k)
        (survival_range fit k (fuel-1) ((x,y)::h) tr).2).trans
        (pow_le_pow_left₀ lo (reject_le (w := w) h (by omega : h.length ≤ L)) k)
      linarith only [tail,head]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
