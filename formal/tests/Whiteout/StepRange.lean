import tests.Whiteout.StepGram

/-! # No extension of the peak calculation on reachable transport inputs -/

namespace Whiteout.StepRange
open Whiteout.Privacy Whiteout.Sampler
noncomputable section

run_cmd do
  for m in [`StepChart,`StepGram,`StepSpin,`CoinCoefficients,`CoinPeak,`CoinCdt] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private theorem start_bounds (u : Fin (2^192)) :
    |start u| ≤ 60 ∧ 4 * (start u / 4) = start u := by
  rw [start_eq]
  have p : passed startCuts u.val ≤ 30 := rank_le _ _
  rw [abs_le]
  omega

private def Ready (x : Space) :=
  (∀ j, |x.1 j| ≤ 60 ∧ 4*(x.1 j/4) = x.1 j) ∧ ∀ a, |x.2 a| ≤ 2^25

private def Short (t : Lifts) := ∀ j, |t j| ≤ 4

private theorem sum_bound {n : ℕ} (f : Fin n → ℤ) (a : ℤ)
    (h : ∀ i, |f i| ≤ a) (S : Finset (Fin n)) (pos : 0 ≤ a) :
    |∑ i ∈ S, f i| ≤ (n : ℤ) * a := by
  refine (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum (fun i _ => h i)).trans ?_)
  rw [Finset.sum_const,nsmul_eq_mul]
  exact mul_le_mul_of_nonneg_right (by exact_mod_cast (Finset.card_le_univ S).trans_eq (Fintype.card_fin n)) pos

private theorem gram_bound (w : Witness) (i : Index) :
    |gram (Witness.s w) i| ≤ 1410304 * (127 * 127) := by
  rw [gram_eq]
  exact sum_bound (fun a => (Witness.s w) a * rot (Witness.s w) i a) (127*127) (fun a => by
    rw [abs_mul]
    exact mul_le_mul ((Witness.digits w) a) (rot_bound (Witness.digits w) i a) (abs_nonneg _) (by decide))
    Finset.univ (by decide)

private theorem dot_bound (w : Witness) (x : Space) (h : Ready x) (j : Index) :
    |dots (Witness.s w) x.2 j| ≤ 1410304 * (2^25 * 127) := by
  exact sum_bound (fun a => x.2 a * rot (Witness.s w) j a) (2^25*127) (fun a => by
    rw [abs_mul]
    exact mul_le_mul (h.2 a) (rot_bound (Witness.digits w) j a) (abs_nonneg _) (by decide))
    Finset.univ (by decide)

private theorem motion_bound (w : Witness) (u : Lifts) (m : ℤ) (pos : 0 ≤ m)
    (h : ∀ j, |u j| ≤ m) (a : Fin 1410304) (S : Finset Index) :
    |∑ j ∈ S, u j * rot (Witness.s w) j a| ≤ 64 * (m * 127) := by
  exact sum_bound (fun j => u j * rot (Witness.s w) j a) (m*127) (fun j => by
    rw [abs_mul]
    exact mul_le_mul (h j) (rot_bound (Witness.digits w) j a) (abs_nonneg _) pos)
    S (by positivity)

private theorem mask_bound (w : Witness) (x : Space) (h : Ready x) (a : Fin 1410304) :
    |mask (Witness.s w) x a| < 2^31 := by
  have e := motion_bound w (-x.1) 60 (by decide)
    (fun j => by rw [Pi.neg_apply,abs_neg]; exact (h.1 j).1) a Finset.univ
  exact lt_of_le_of_lt (abs_add_le _ _) (by linarith [h.2 a])

private theorem response_bound (w : Witness) (x : Space) (h : Ready x)
    (t : Lifts) (ht : Short t) (a : Fin 1410304) :
    |shifted (Witness.s w) x.2 t a| < 2^26 := by
  have e := motion_bound w t 4 (by decide) ht a Finset.univ
  exact lt_of_le_of_lt (abs_add_le _ _) (by linarith [h.2 a])

private theorem fits (w : Witness) (x : Space) (h : Ready x) (t : Lifts)
    (ht : Short t) (j : Index) :
    |fused (Witness.s w) (dots (Witness.s w) x.2) x.1 t j| < 2^67 := by
  have prefixSum := sum_bound (fun i => t i * lagged (Witness.s w) j i) (4*(1410304*(127*127)))
    (fun i => by
      rw [abs_mul]
      exact mul_le_mul (ht i) (gram_bound w _) (abs_nonneg _) (by decide))
    (Finset.univ.filter fun i : Index => i < j) (by decide)
  delta fused before
  apply lt_of_le_of_lt (abs_add_le _ _)
  rw [abs_mul,abs_mul,abs_of_pos (by norm_num : (0:ℤ) < 25256^2),
    abs_of_pos (by norm_num : (0:ℤ) < 16)]
  have add := (abs_add_le _ _).trans (add_le_add (dot_bound w x h j) prefixSum)
  exact lt_of_le_of_lt (add_le_add (mul_le_mul_of_nonneg_right (h.1 j).1 (by decide))
    (mul_le_mul_of_nonneg_left add (by decide))) (by decide)

private theorem actual_peak (w : Witness) (x : Space) (h : Ready x) (t : Lifts)
    (ht : Short t) (j : Index) :
    let n := fused (Witness.s w) (dots (Witness.s w) x.2) x.1 t j
    centerAt (energy (Witness.s w)) n = peak (energy (Witness.s w)) n :=
  ite_eq_left (fits w x h t ht j)

end
end Whiteout.StepRange
