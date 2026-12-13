import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Selection

/-! # Relative probability bounds for finite-bit draws and stopped searches -/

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

noncomputable def inflation (slack : ℕ) : ℝ := 1 + 1 / 2^slack

theorem unit_le_inflation (slack : ℕ) : 1 ≤ inflation slack :=
  le_add_of_nonneg_right (by positivity)

theorem mod_relative {m n slack : ℕ} (hm : 0 < m) (wide : m * 2^slack ≤ 2^n)
    (test : Fin m → ℝ) (lo : ∀ i, 0 ≤ test i) :
    (𝔼 bits, test (modSample hm n bits)) ≤ inflation slack * 𝔼 i, test i ∧
    (𝔼 i, test i) ≤ inflation slack * 𝔼 bits, test (modSample hm n bits) := by
  let k := 2^n / m
  let count := fun i : Fin m => k + if i.val < 2^n % m then 1 else 0
  have weighted : (∑ bits, test (modSample hm n bits)) =
      ∑ i, (count i : ℝ) * test i := by
    rw [← sum_fiberwise univ (modSample hm n) (fun bits => test (modSample hm n bits))]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_congr rfl fun x hx => by rw [(mem_filter.mp hx).2], sum_const, nsmul_eq_mul]
    have fib := modSample_fiber hm n i
    rw [Nat.card_eq_fintype_card, Fintype.card_subtype] at fib
    rw [fib]
  have lower : 2^slack ≤ k := (Nat.le_div_iff_mul_le hm).mpr (by rwa [mul_comm])
  have step : (k:ℝ)+1 ≤ inflation slack * k := by
    rw [inflation,add_mul,one_mul,one_div,inv_mul_eq_div]
    apply add_le_add le_rfl
    rw [le_div_iff₀ (by positivity),one_mul]
    exact_mod_cast lower
  have below : (m:ℝ)*k ≤ 2^n := by exact_mod_cast Nat.mul_div_le (2^n) m
  have above : (2:ℝ)^n ≤ m*((k:ℝ)+1) := by
    have t : 2^n ≤ m*(k+1) := by
      rw [Nat.mul_add, Nat.mul_one]
      exact (Nat.div_add_mod (2^n) m).symm.le.trans (Nat.add_le_add_left (Nat.mod_lt _ hm).le _)
    exact_mod_cast t
  have pos : 0 ≤ inflation slack := zero_le_one.trans (unit_le_inflation _)
  have both (i : Fin m) : (count i : ℝ) * m ≤ inflation slack * 2^n ∧
      (2:ℝ)^n ≤ inflation slack * ((count i : ℝ)*m) := by
    have c : (k:ℝ) ≤ count i ∧ (count i:ℝ) ≤ k+1 := by
      exact_mod_cast (show k ≤ count i ∧ count i ≤ k+1 by unfold count; split <;> omega)
    constructor
    · calc
        _ ≤ inflation slack * k * m := mul_le_mul_of_nonneg_right (c.2.trans step) (by positivity)
        _ = inflation slack * (m*k) := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left below pos
    · apply above.trans
      calc
        _ ≤ m*(inflation slack * count i) :=
          mul_le_mul_of_nonneg_left (step.trans (mul_le_mul_of_nonneg_left c.1 pos)) (by positivity)
        _ = _ := by ring
  simp only [Fintype.expect_eq_sum_div_card, weighted, Fintype.card_fun, Fintype.card_fin,
    Fintype.card_bool, Nat.cast_pow, Nat.cast_ofNat, ← mul_div_assoc]
  constructor <;> rw [div_le_div_iff₀ (by positivity) (by positivity)] <;>
    simp only [Finset.mul_sum,Finset.sum_mul] <;> apply Finset.sum_le_sum <;> intro i _
  · convert mul_le_mul_of_nonneg_right (both i).1 (lo i) using 1 <;> ring
  · convert mul_le_mul_of_nonneg_right (both i).2 (lo i) using 1 <;> ring

open CheckpointUnusedSampler

theorem draw_relative (b : Block) (h : List (Block × Block)) (room : h.length < Q^5)
    (slack : ℕ) (test : UnusedWords b h → ℝ) (lo : ∀ y, 0 ≤ test y) :
    let pick := CheckpointUnusedSampler.draw b h room (padding b h slack)
    (𝔼 bits, test (pick bits)) ≤ inflation slack * 𝔼 y, test y ∧
    (𝔼 y, test y) ≤ inflation slack * 𝔼 bits, test (pick bits) := by
  let e := (samplerPlan b h).2.trans (availableEquiv b h)
  have wide : (samplerPlan b h).1 * 2^slack ≤ 2^drawWidth b h (padding b h slack) := by
    unfold drawWidth sampleWidth
    rw [pow_add]
    exact Nat.mul_le_mul (Nat.lt_pow_succ_log_self (by decide : 1 < 2) _).le
      (Nat.pow_le_pow_right (by decide) (by unfold padding; omega))
  have law := mod_relative (plan_positive b h room) wide (fun i => test (e i)) (fun _ => lo _)
  rw [Fintype.expect_equiv e (fun i => test (e i)) test (fun _ => rfl)] at law
  exact law

theorem scaled_calls {r s d : ℝ} (hr : 0 ≤ r) (hs : 0 ≤ s) (hd : 1 ≤ d)
    (success : 1-r ≤ d*(1-s)) (m : ℕ) : Retry.calls s m ≤ d * Retry.calls r m := by
  rcases le_or_gt s r with small | large
  · apply le_trans _ (le_mul_of_one_le_left (Retry.calls_nonneg hr m) hd)
    induction m with
    | zero => exact le_rfl
    | succ m ih =>
      rw [Retry.calls,Retry.calls]
      exact add_le_add le_rfl (mul_le_mul small ih (Retry.calls_nonneg hs m) hr)
  by_cases rmax : r < 1
  · apply le_of_mul_le_mul_right _ (sub_pos.mpr rmax)
    calc
      _ ≤ Retry.calls s m * (d*(1-s)) := mul_le_mul_of_nonneg_left success (Retry.calls_nonneg hs m)
      _ = d*(Retry.calls s m*(1-s)) := by ring
      _ ≤ _ := by
        rw [Retry.calls_times_success,mul_assoc,Retry.calls_times_success]
        exact mul_le_mul_of_nonneg_left (sub_le_sub_left (pow_le_pow_left₀ hr large.le m) _)
          (zero_le_one.trans hd)
  exfalso
  nlinarith

theorem tail_calls {s : ℝ} (hs : 0 ≤ s) (hi : s ≤ 1) (m : ℕ) :
    s^m ≤ 1/((m:ℝ)+1)*Retry.calls s (m+1) ∧ Retry.calls s m ≤ Retry.calls s (m+1) := by
  rw [one_div,inv_mul_eq_div,le_div_iff₀ (by positivity)]
  induction m with
  | zero => simp [Retry.calls]
  | succ m ih =>
    have h := mul_le_mul_of_nonneg_left ih.1 hs
    have j := pow_le_one₀ hs hi (n := m+1)
    rw [Retry.calls.eq_2 s (m+1),Nat.cast_succ]
    constructor
    · rw [pow_succ] at j ⊢
      linarith
    · exact le_trans (le_of_eq (Retry.calls.eq_2 s m))
        (add_le_add le_rfl (mul_le_mul_of_nonneg_left ih.2 hs))

theorem accept_mean {T : Type} [Fintype T] [Nonempty T] (test : T → Bool) :
    1 - Retry.rejects test = 𝔼 y, if test y then (1:ℝ) else 0 := by
  unfold Retry.rejects
  rw [← Fintype.expect_const (ι := T) (1:ℝ), ← expect_sub_distrib]
  apply expect_congr rfl
  intro i _
  cases test i <;> simp

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
