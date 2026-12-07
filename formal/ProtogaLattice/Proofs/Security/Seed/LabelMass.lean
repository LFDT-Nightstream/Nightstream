import ProtogaLattice.Proofs.History.Checkpoint.Output.SeedBinding
import Mathlib.Algebra.Order.Chebyshev

/-! # Counting repeated labels on two independent setup seeds -/

namespace ProtogaLattice.Exec.IVC.SeedLabelMass
open AdaptiveFoldGame.Kind14History Finset Fintype
open scoped BigOperators Classical
variable {α : Type} (get : Seed → Option α)

noncomputable def score (D : Finset α) (z : Seed) : ℝ :=
  if ∃ d ∈ D, get z = some d then 1 else 0

noncomputable def bucket (z : Seed) (d : α) : ℝ := if get z = some d then 1 else 0

theorem split_score (D : Finset α) (z : Seed) : score get D z = ∑ d ∈ D, bucket get z d := by
  classical
  cases h : get z with
  | none => simp [score,bucket,h]
  | some d => simp [score,bucket,h]

variable (win : Seed → Seed → Prop)
  (sound : ∀ z w a, z ≠ w → get z = some a → get w = some a → win z w)

include sound
theorem matched (D : Finset α) (z w : Seed) :
    (∑ d ∈ D, bucket get z d * bucket get w d) ≤
      (if z = w then score get D z else 0) +
      if win z w then (1:ℝ) else 0 := by
  classical
  cases h : get z with
  | none => simp [bucket,score,h]; split <;> norm_num
  | some d =>
    have val (e : α) : bucket get z e * bucket get w e =
        if d = e then bucket get w d else 0 := by
      by_cases same : d = e
      · subst e; simp [bucket,h]
      · simp [bucket,h,same]
    simp only [val,Finset.sum_ite_eq]
    by_cases hd : d ∈ D
    · simp only [hd,ite_true]
      by_cases eqn : z = w
      · subst w
        have active : ∃ e ∈ D, get z = some e := ⟨d,hd,h⟩
        simp only [ite_true,score,ite_eq_left active,bucket,ite_eq_left h]
        split_ifs <;> norm_num
      · simp only [ite_eq_right eqn,zero_add]
        by_cases hw : get w = some d
        · exact (ite_eq_left hw).trans_le (ite_eq_left (sound z w d eqn h hw)).symm.le
        · simp only [bucket,ite_eq_right hw]; split <;> norm_num
    · simp [hd,score,h]; split_ifs <;> norm_num

theorem concentration (D : Finset α) :
    let p := 𝔼 z : Seed, score get D z
    p^2 ≤ (D.card : ℝ) * (p * (1 / 2^256) +
      𝔼 z : Seed, 𝔼 w : Seed, if win z w then (1:ℝ) else 0) := by
  classical
  intro p
  let b := fun d => 𝔼 z : Seed, bucket get z d
  have total : p = ∑ d ∈ D, b d := by
    simp only [p,split_score,Finset.expect_sum_comm,b]
  have avg := expect_le_expect (s := univ) fun z _ => expect_le_expect (s := univ) fun w _ => matched get win sound D z w
  have diagonal (z : Seed) : (𝔼 w : Seed, if z = w then score get D z else 0) =
      score get D z * (1 / 2^256) := by
    rw [←CheckpointSeedBinding.seed_atom z,mul_expect]
    apply expect_congr rfl
    intro w _
    split <;> simp
  simp_rw [expect_sum_comm,←mul_expect,←expect_mul,expect_add_distrib,diagonal] at avg
  have square := sq_sum_le_card_mul_sum_sq (s := D) (f := b)
  apply ((congrArg (fun x : ℝ => x^2) total).trans_le square).trans
  apply mul_le_mul_of_nonneg_left _ (Nat.cast_nonneg _)
  simpa only [b,sq,p,←expect_mul] using avg

end ProtogaLattice.Exec.IVC.SeedLabelMass
