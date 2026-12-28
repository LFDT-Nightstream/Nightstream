import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.Normed.Group.InfiniteSum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum

/-! # Gaussian moves and success over 64 stages -/

namespace Whiteout.Sampler
noncomputable section

def total (a : ℤ → ℝ) := ∑' i, a i

def below (a : ℤ → ℝ) (n : ℤ) := ∑' i, if i < n then a i else 0

private theorem summable_below {a : ℤ → ℝ} (ha : Summable a) (n : ℤ) :
    Summable (fun i => if i < n then a i else 0) := by
  convert ha.indicator {i | i < n} using 1
  funext i
  simp [Set.indicator]

private theorem below_next {a : ℤ → ℝ} (ha : Summable a) (n : ℤ) :
    below a (n + 1) = below a n + a n := by
  have h := (summable_below ha (n + 1)).tsum_sub (summable_below ha n)
  rw [← sub_eq_iff_eq_add', below, below, ← h]
  refine Eq.trans (tsum_congr ?_) (tsum_ite_eq n a)
  intro i
  split_ifs <;> first | omega | simp_all

private theorem below_cross {a b : ℤ → ℝ} (ha : Summable a) (hb : Summable b)
    (ratio : ∀ i j, i < j → a i * b j ≤ b i * a j) (n : ℤ) :
    below a n * total b ≤ below b n * total a := by
  have upper (f : ℤ → ℝ) (hf : Summable f) :
      Summable (fun i => if i < n then 0 else f i) := by
    convert hf.indicator {i | ¬ i < n} using 1
    funext i
    simp only [Set.indicator, Set.mem_ofPred_eq]
    split_ifs <;> rfl
  have tail (f : ℤ → ℝ) (hf : Summable f) :
      total f - below f n = ∑' i, if i < n then 0 else f i := by
    rw [total, below, ← hf.tsum_sub (summable_below hf n)]
    exact tsum_congr fun i => by split <;> simp
  have h : below a n * (total b - below b n) ≤ below b n * (total a - below a n) := by
    rw [tail b hb, tail a ha, below, below, ← tsum_mul_right, ← tsum_mul_right]
    refine Summable.tsum_le_tsum ?_ ((summable_below ha n).mul_right _)
      ((summable_below hb n).mul_right _)
    intro i
    by_cases hi : i < n
    · simp only [hi, ↓reduceIte]
      rw [← tsum_mul_left, ← tsum_mul_left]
      refine Summable.tsum_le_tsum ?_ ((upper b hb).mul_left _) ((upper a ha).mul_left _)
      intro j
      split
      · simp
      · exact ratio i j (by omega)
    · simp [hi]
  linarith

def weight (κ τ r : ℝ) (i : ℤ) :=
  Real.exp (-τ * (4 * i + r) - κ * (4 * i + r)^2 / 2)

private theorem shifted {κ τ r : ℝ} (n : ℤ) :
    below (weight κ τ (r - 4)) (n + 1) = below (weight κ τ r) n ∧
    total (weight κ τ (r - 4)) = total (weight κ τ r) := by
  have h (i : ℤ) : weight κ τ (r - 4) i = weight κ τ r (i - 1) := by
    unfold weight
    push_cast
    congr 1
    ring
  constructor
  · refine Eq.trans (tsum_congr ?_) ((Equiv.subRight (1 : ℤ)).tsum_eq
      (fun j => if j < n then weight κ τ r j else 0))
    intro i
    change (if i < n + 1 then _ else _) = if i - 1 < n then _ else _
    rw [h]
    split_ifs <;> first | rfl | omega
  · exact (tsum_congr h).trans ((Equiv.subRight (1 : ℤ)).tsum_eq _)

private theorem crossing {κ τ s t : ℝ} (hκ : 0 ≤ κ) (hst : s ≤ t)
    (i j : ℤ) (hij : i < j) :
    weight κ τ s i * weight κ τ t j ≤ weight κ τ t i * weight κ τ s j := by
  unfold weight
  rw [← Real.exp_add, ← Real.exp_add, Real.exp_le_exp]
  have hij' : (i : ℝ) ≤ j := by exact_mod_cast hij.le
  linarith only [mul_nonneg (mul_nonneg hκ (sub_nonneg.mpr hst)) (sub_nonneg.mpr hij')]

theorem interlace {κ τ r : ℝ} (hκ : 0 ≤ κ) (hr : 0 ≤ r) (h4 : r ≤ 4)
    (a : 0 < total (weight κ τ 0)) (b : 0 < total (weight κ τ r)) (n : ℤ) :
    let A := weight κ τ 0
    let B := weight κ τ r
    let R := total B / total A
    R * below A n ≤ below B n ∧ below B n ≤ R * below A (n + 1) := by
  have summ {f : ℤ → ℝ} (h : 0 < total f) : Summable f := by
    by_contra hn
    exact h.ne' (tsum_eq_zero_of_not_summable hn)
  have shift := shifted (κ := κ) (τ := τ) (r := r) n
  have c : 0 < total (weight κ τ (r - 4)) := shift.2.symm ▸ b
  have left := below_cross (summ a) (summ b) (crossing hκ hr) n
  have right := below_cross (summ c) (summ a) (crossing hκ (by linarith)) (n + 1)
  rw [shift.1, shift.2] at right
  dsimp
  rw [div_mul_eq_mul_div, div_mul_eq_mul_div, div_le_iff₀ a, le_div_iff₀ a]
  constructor <;> linarith

def ratio (a b : ℤ → ℝ) := total b / total a

def down (a b : ℤ → ℝ) (M : ℝ) (n : ℤ) :=
  (below b n - ratio a b * below a n) / (a n * M)

def stay (a b : ℤ → ℝ) (M : ℝ) (n : ℤ) :=
  ratio a b / M - down a b M n

theorem gaussian_moves {κ τ r M : ℝ} (hκ : 0 ≤ κ) (hr : 0 ≤ r) (h4 : r < 4)
    (a : 0 < total (weight κ τ 0)) (b : 0 < total (weight κ τ r))
    (envelope : ratio (weight κ τ 0) (weight κ τ r) ≤ M) (n : ℤ) :
    let A := weight κ τ 0
    let B := weight κ τ r
    0 ≤ down A B M n ∧ 0 ≤ stay A B M n ∧ down A B M n + stay A B M n ≤ 1 ∧
    A n * stay A B M n + A (n + 1) * down A B M (n + 1) = B n / M := by
  let A := weight κ τ 0
  let B := weight κ τ r
  have summA : Summable A := by
    by_contra hn
    exact a.ne' (tsum_eq_zero_of_not_summable hn)
  have summB : Summable B := by
    by_contra hn
    exact b.ne' (tsum_eq_zero_of_not_summable hn)
  have hM : 0 < M := lt_of_lt_of_le (div_pos b a) envelope
  have pos (i : ℤ) : 0 < A i := Real.exp_pos _
  obtain ⟨lo, hi⟩ := interlace hκ hr h4.le a b n
  change below B n ≤ ratio A B * below A (n + 1) at hi
  rw [below_next summA] at hi
  change 0 ≤ down A B M n ∧ 0 ≤ stay A B M n ∧ down A B M n + stay A B M n ≤ 1 ∧
    A n * stay A B M n + A (n + 1) * down A B M (n + 1) = B n / M
  refine ⟨div_nonneg (sub_nonneg.mpr lo) (mul_pos (pos n) hM).le, ?_, ?_, ?_⟩
  · rw [stay, sub_nonneg, down, div_le_div_iff₀ (mul_pos (pos n) hM) hM]
    linarith only [mul_le_mul_of_nonneg_right hi hM.le]
  · rw [stay, add_sub_cancel, div_le_iff₀ hM, one_mul]
    exact envelope
  · have hn := (pos n).ne'
    have hn' := (pos (n + 1)).ne'
    rw [stay, down, down, below_next summA, below_next summB]
    field_simp
    ring

theorem dummy_correction {M M' old newMass θ₀ θᵣ : ℝ}
    (hM : 0 < M) (hM' : 0 < M') (ha : 0 < old) (hb : 0 < newMass)
    (hθ : 0 < θ₀) (hθ' : 0 < θᵣ) (envelope : θ₀ / θᵣ ≤ M')
    (normalizers : newMass * θ₀ = old * θᵣ) (w : ℝ) :
    0 ≤ θ₀ / (M' * θᵣ) ∧ θ₀ / (M' * θᵣ) ≤ 1 ∧
    (w / M) / old * (θ₀ / (M' * θᵣ)) = (M * M')⁻¹ * (w / newMass) := by
  refine ⟨(div_pos hθ (mul_pos hM' hθ')).le, ?_, ?_⟩
  · rw [div_le_iff₀ (mul_pos hM' hθ'), one_mul]
    exact (div_le_iff₀ hθ').mp envelope
  · field_simp
    linear_combination w * normalizers

def moveEnvelope : ℝ := 1099739136083 / 2^40
def dummyEnvelope : ℝ := 1099511639543 / 2^40

theorem success_64 (n : ℕ) (hn : n ≤ 64) :
    9866 / 10000 < ((moveEnvelope * dummyEnvelope)⁻¹)^n := by
  have h : 1 + (-208 / 1000000 : ℝ) ≤ (moveEnvelope * dummyEnvelope)⁻¹ := by
    norm_num [moveEnvelope, dummyEnvelope]
  have bernoulli := one_add_mul_le_pow (by norm_num : (-2 : ℝ) ≤ -208 / 1000000) n
  have hn' : (n : ℝ) ≤ 64 := by exact_mod_cast hn
  have low : (9866 / 10000 : ℝ) < 1 + (n : ℝ) * (-208 / 1000000 : ℝ) := by linarith
  exact (low.trans_le bernoulli).trans_le (pow_le_pow_left₀ (by norm_num) h n)

end
end Whiteout.Sampler
