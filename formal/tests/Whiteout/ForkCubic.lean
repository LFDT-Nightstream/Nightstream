import tests.Whiteout.ForkCounting

/-! # Probability of three distinct responses at one address -/

namespace Whiteout.Forking

open ProtogaLattice.Compression.Game Finset
open scoped BigOperators Classical
noncomputable section

variable {A L : Type} [Fintype A]

def different (a b x : Option L) : Prop := x ≠ none ∧ x ≠ a ∧ x ≠ b

def triple (x y z : Option L) : Prop :=
  x ≠ none ∧ different x x y ∧ different x y z

def penalty (μ τ : ℝ) := τ^2 * (6*μ + 2*τ)

variable (f : A → Option L) {μ τ : ℝ}

private theorem fresh_mass (light : Light f μ) {a b : Option L}
    (ha : a ≠ none) (hb : b ≠ none) :
    chance (fun x => f x ≠ none) - 2 * μ ≤ chance (fun x => different a b (f x)) := by
  obtain ⟨i,rfl⟩ := Option.ne_none_iff_exists'.mp ha
  obtain ⟨j,rfl⟩ := Option.ne_none_iff_exists'.mp hb
  rw [sub_le_iff_le_add,two_mul]
  apply le_trans _ (add_le_add le_rfl (add_le_add (light i) (light j)))
  simp only [chance,← expect_add_distrib]
  apply expect_le_expect
  intro x _
  change flag (f x ≠ none) ≤ flag (different (some i) (some j) (f x)) +
    (flag (f x = some i) + flag (f x = some j))
  by_cases a : f x = some i
  · have hi : flag (f x ≠ none) ≤ flag (f x = some i) := flag_mono (fun _ => a)
    linarith [flag_nonneg (different (some i) (some j) (f x)),flag_nonneg (f x = some j)]
  by_cases b : f x = some j
  · have hj : flag (f x ≠ none) ≤ flag (f x = some j) := flag_mono (fun _ => b)
    linarith [flag_nonneg (different (some i) (some j) (f x)),flag_nonneg (f x = some i)]
  by_cases h : f x = none
  · simp [flag,different,h]
  · simp [flag,different,h,a,b]

theorem three_mass (light : Light f μ) (pos : 0 ≤ μ) (ht : 0 ≤ τ) :
    3 * τ^2 * chance (fun x => f x ≠ none) ≤
      (𝔼 x, 𝔼 y, 𝔼 z, flag (triple (f x) (f y) (f z))) + penalty μ τ := by
  let p := chance (fun x => f x ≠ none)
  let u := p - 2*μ
  have nn : 0 ≤ 𝔼 x, 𝔼 y, 𝔼 z, flag (triple (f x) (f y) (f z)) := by
    apply expect_nonneg; intro _ _
    apply expect_nonneg; intro _ _
    exact expect_nonneg fun _ _ => flag_nonneg _
  by_cases hu : 0 ≤ u
  · have one (x : A) (hx : f x ≠ none) :
        u * u ≤ 𝔼 y, 𝔼 z, flag (triple (f x) (f y) (f z)) := by
      apply le_trans (mul_le_mul_of_nonneg_left (fresh_mass f light hx hx) hu)
      rw [chance,mul_expect]
      apply expect_le_expect
      intro y _
      by_cases hy : different (f x) (f x) (f y)
      · rw [ite_eq_left hy,mul_one]
        apply le_trans (fresh_mass f light hx hy.1)
        exact expect_le_expect fun z _ => flag_mono fun h => ⟨hx,hy,h⟩
      · rw [ite_eq_right hy,mul_zero]
        exact expect_nonneg fun _ _ => flag_nonneg _
    have all : u * u * p ≤ 𝔼 x, 𝔼 y, 𝔼 z, flag (triple (f x) (f y) (f z)) := by
      unfold p
      rw [chance,mul_expect]
      apply expect_le_expect
      intro x _
      by_cases hx : f x ≠ none
      · rw [ite_eq_left hx,mul_one]; exact one x hx
      · rw [ite_eq_right hx,mul_zero]
        apply expect_nonneg; intro _ _
        exact expect_nonneg fun _ _ => flag_nonneg _
    apply le_trans _ (add_le_add all le_rfl)
    change 3 * τ^2 * p ≤ _
    have tangent := mul_nonneg (sq_nonneg (u-τ)) (add_nonneg hu (mul_nonneg (by norm_num : (0:ℝ) ≤ 2) ht))
    have extra := mul_nonneg pos (sq_nonneg u)
    unfold penalty
    dsimp only [u] at tangent extra ⊢
    linarith
  · apply le_trans _ (add_le_add nn le_rfl)
    change 3 * τ^2 * p ≤ _
    have low : p ≤ 2 * μ := sub_nonpos.mp (le_of_not_ge hu)
    unfold penalty
    nlinarith [mul_le_mul_of_nonneg_left low (sq_nonneg τ),pow_nonneg ht 3]

end
end Whiteout.Forking
