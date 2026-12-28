import tests.Whiteout.SaltDigits

/-! # Squared length of the salted create witness -/

namespace Whiteout.SaltSize
open Finset
open ProtogaLattice.Compression.Algebra (sum_range_mul)
noncomputable section

run_cmd do
  for m in [`StepChart,`SaltDigits] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private theorem squares (f : ℕ → ℤ) (n : ℕ) (b : ℤ) (h : ∀ i, i < n → |f i| ≤ b) :
    ∑ i ∈ range n, f i * f i ≤ n * b^2 := by
  refine (sum_le_card_nsmul _ _ (b^2) ?_).trans_eq ?_
  · intro i hi
    rw [← sq]
    exact sq_le_sq.mpr ((h i (mem_range.mp hi)).trans (le_abs_self b))
  · rw [card_range,nsmul_eq_mul]

private theorem column_squares (f : ℕ → ℤ) (n : ℕ) (lo hi : ℤ)
    (left : ∀ j, j < n → ∀ k, k < 4 → |f (256*j+k)| ≤ lo)
    (right : ∀ j, j < n → ∀ k, k < 252 → |f (256*j+(4+k))| ≤ hi) :
    ∑ i ∈ range (256*n), f i * f i ≤ n * (4 * lo^2 + 252 * hi^2) := by
  rw [sum_range_mul 256]
  refine (sum_le_card_nsmul _ _ (4 * lo^2 + 252 * hi^2) ?_).trans_eq ?_
  · intro j hj
    rw [show 256 = 4 + 252 by decide,sum_range_add]
    exact add_le_add (squares _ _ lo (left j (mem_range.mp hj)))
      (squares _ _ hi (right j (mem_range.mp hj)))
  · rw [card_range,nsmul_eq_mul]

private theorem squared_length (a : Head) (m : Message) (s : Coins) :
    innerZ (fun i => flat a m s i.val) (fun i => flat a m s i.val) ≤ 39866368 := by
  let f := flat a m s
  delta innerZ
  rw [Fin.sum_univ_eq_sum_range (fun i => f i * f i),
    sum_range_add _ 1387520 22784,sum_range_add _ 1385472 (256*8),
    sum_range_add _ 1336320 (256*192),sum_range_add _ 983040 (327936+25344),
    sum_range_add _ 976256 6784]
  have low : ∀ i, i < 976256 → |f i| ≤ 4 := by
    intro i h
    dsimp only [f]
    delta flat
    rw [ite_eq_left (by omega)]
    exact Head.low a i h
  have gap : ∀ i, i < 6784 → |f (976256+i)| ≤ 0 := by
    intro i h
    dsimp only [f]
    delta flat
    rw [ite_eq_left (by omega),Head.gap a _ (by omega) (by omega),abs_zero]
  have operands := column_squares (fun i => f (1336320+i)) 192 8 0
    (fun _ _ _ _ => digit_bound a m s _) (by
      intro j hj k hk
      dsimp only [f]
      delta flat
      rw [ite_eq_right (by omega),ite_eq_left (by omega)]
      delta component
      rw [dite_eq_right (by omega),dite_eq_left (by omega),ite_eq_right (by omega),abs_zero])
  have mask := column_squares (fun i => f (1385472+i)) 8 0 8 (by
      intro j hj k hk
      dsimp only [f]
      delta flat
      rw [ite_eq_right (by omega),ite_eq_left (by omega)]
      delta component
      rw [dite_eq_right (by omega),dite_eq_right (by omega),ite_eq_left (by omega),abs_zero])
    (fun _ _ _ _ => digit_bound a m s _)
  have high := squares (fun i => f (983040+i)) (327936+25344) 8 (fun _ _ => digit_bound a m s _)
  have salt := squares (fun i => f (1387520+i)) 22784 8 (fun _ _ => digit_bound a m s _)
  have initial := add_le_add (squares f _ _ low) (squares _ _ _ gap)
  have beforeSalt := add_le_add (add_le_add (add_le_add initial high) operands) mask
  exact (add_le_add beforeSalt salt).trans (by decide)

private theorem small (a : Head) (m : Message) (s : Coins) :
    16 * innerZ (fun i => flat a m s i.val) (fun i => flat a m s i.val) ≤ 25256^2 :=
  (mul_le_mul_of_nonneg_left (squared_length a m s) (by decide : (0:ℤ) ≤ 16)).trans (by decide)

end
end Whiteout.SaltSize
