import tests.Whiteout.Registered
import Mathlib.Algebra.MvPolynomial.NoZeroDivisors

/-! # Recovery of honest sumcheck values from their coefficients -/

namespace Whiteout
open Polynomial ProtogaLattice.Compression.Lib ProtogaLattice.Exec.IVC.DirectFresh
noncomputable section
variable {K : Type} [Field K]

theorem main_recover (q : K[X]) (deg : q.natDegree ≤ 2) :
    ∃ t : Pair K, mainPoly (q.eval 0 + q.eval 1) t = q := by
  refine ⟨![q.coeff 0, q.coeff 2], ?_⟩
  have h := coeffPoly_coeff q deg
  simp [coeffPoly, Fin.sum_univ_succ] at h
  have hs := congrArg (fun p : K[X] => p.eval 0 + p.eval 1) h
  simp at hs
  rw [← hs]
  conv => rhs; rw [← h]
  simp [mainPoly]
  ring

theorem fresh_recover (a : K) (q : K[X]) (deg : q.natDegree ≤ 7) :
    let m := (C (1-a) + C (2*a-1) * X) * q
    ∃ t : Tail K, freshPoly a (m.eval 0 + m.eval 1) t = m := by
  let t : Tail K := fun i => q.coeff (i.val + 1)
  have h : C (q.coeff 0) + X * coeffPoly t = q := by
    have eq := coeffPoly_coeff q deg
    rw [coeffPoly, Fin.sum_univ_succ] at eq
    simpa only [coeffPoly, t, Fin.val_zero, Fin.val_succ, pow_zero, mul_one,
      Finset.mul_sum, pow_succ', mul_left_comm X] using eq
  have he : (C (1-a) + C (2*a-1) * X) * q = factoredRound a (q.coeff 0) (coeffPoly t) := by
    rw [factoredRound, h]
  dsimp only
  refine ⟨t, ?_⟩
  rw [he]
  exact factoredRound_restore _ _ _ _ rfl

theorem strip_degree {σ : Type} (j : σ) (P : MvPolynomial σ K)
    (degree : (MvPolynomial.X j * P).totalDegree ≤ 8) : P.totalDegree ≤ 7 := by
  by_cases h : P = 0
  · simp [h]
  rw [MvPolynomial.totalDegree_mul_of_isDomain (MvPolynomial.X_ne_zero _) h,
    MvPolynomial.totalDegree_X] at degree
  omega

theorem batch_recover {k eqs : ℕ} (b : DirectBatch K k eqs)
    (T : Fin b.members × Option (Fin eqs) → ℕ → K) (degree : b.Degree) (hd : b.d = 8)
    (a : Fin b.n → K) (g beta : K) (pt pre suf : List K) (x : K)
    (split : List.ofFn a = pre ++ x :: suf) (len : pre.length = pt.length) :
    ∃ t : Tail K, freshPoly x (b.truth T a g beta pt) t = b.rounds T a g beta pt := by
  have small : pt.length < b.n := by
    have size := congrArg List.length split
    rw [List.length_ofFn, List.length_append, List.length_cons] at size
    omega
  rw [← ((b.roundTruth T degree).roundTruth a g beta).halves pt small]
  have deg := degree g beta
  rw [hd, DirectBatch.combination] at deg
  have inner := strip_degree _ _ deg
  unfold DirectBatch.rounds combRound DirectBatch.combination
  simp only [map_mul, MvPolynomial.aeval_X, DirectBatch.tables, Option.elim_none, split]
  simp_rw [DirectBatch.lineAt_equality pre suf pt x len, mul_assoc]
  rw [cubeSum_mul_left]
  apply fresh_recover
  apply natDegree_cubeSum_le
  intro i
  apply (natDegree_C_mul_le ..).trans
  exact (natDegree_aeval_le _ _ (fun j => lineAt_natDegree _ _)).trans inner

theorem fold_steps {n : ℕ} (f : Fin n → Round K) (y : ℕ → K)
    (h : ∀ i, (f i).update (y i.val) = y (i.val+1)) :
    runRows (List.ofFn f) (y 0) = y n := by
  induction n generalizing y with
  | zero => simp [runRows]
  | succ n ih =>
    rw [List.ofFn_succ, runRows, List.foldl_cons, show y 0 = y (0 : Fin (n+1)).val from rfl, h]
    exact ih (fun i => f i.succ) (fun i => y (i+1)) (fun i => h i.succ)

theorem make_rounds {n d : ℕ} {α : Type} (r : Fin n → K) (f : Fin n → α → Round K)
    (valid : ∀ i t, (f i t).Valid d) (pt : ∀ i t, (f i t).challenge = r i)
    {truth : List K → K} {round : List K → K[X]} (tr : RoundTruth d n truth round)
    (recover : ∀ i : Fin n, ∃ t, (f i t).message (truth ((List.ofFn r).take i.val)) =
      round ((List.ofFn r).take i.val)) :
    ∃ ts : Fin n → α, replay d (List.ofFn fun i => f i (ts i)) (truth []) (truth (List.ofFn r)) := by
  choose ts ht using recover
  refine ⟨ts, ?_⟩
  rw [replay_iff (by
    intro m hm
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hm
    exact valid i (ts i))]
  have h := fold_steps (fun i => f i (ts i)) (fun j => truth ((List.ofFn r).take j))
  suffices step : ∀ i : Fin n, (f i (ts i)).update (truth ((List.ofFn r).take i.val)) =
      truth ((List.ofFn r).take (i.val+1)) by
    simpa only [List.take_zero, List.take_of_length_le (show (List.ofFn r).length ≤ n by simp)]
      using h step
  intro i
  have len : i.val < (List.ofFn r).length := by simp
  rw [(valid i (ts i) _).2.2, ht, pt, tr.binds _ _ ((List.length_take_le _ _).trans_lt i.isLt),
    List.take_succ_eq_append_getElem len, List.getElem_ofFn]

end
end Whiteout
