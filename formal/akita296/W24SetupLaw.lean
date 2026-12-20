import W24PageLaw

/-! Akita (36) and (208). Public setup has to complete before a proof
can be accepted. Conditioning on that event preserves the flat law. -/

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24.Pages
open scoped BigOperators
open NightstreamFPrime.Spec.AjtaiSetupV1.Rejection (startCount wordCount)
attribute [local instance low] Classical.propDecidable
noncomputable section

section
variable {A B : Type} [Fintype A] [Fintype B] (good : A → Prop) (out : A → B)
  {m : ℕ} (balanced : ∀ t, Nat.card {x // good x ∧ out x = t} = m)
include balanced

private theorem sum_balanced (score : B → ℝ) :
    (∑ x, if good x then score (out x) else 0) = m * ∑ t, score t := by
  have split (x : A) :
      (if good x then score (out x) else 0) =
        ∑ t, if good x ∧ out x = t then score t else 0 := by
    by_cases h : good x <;> simp [h]
  rw [Finset.sum_congr rfl fun x _ => split x, Finset.sum_comm, Finset.mul_sum]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul, ← Fintype.card_subtype, ← Nat.card_eq_fintype_card, balanced]

private theorem balanced_law [Nonempty B] (score : B → ℝ) :
    (𝔼 x, if good x then score (out x) else 0) =
      (𝔼 x, if good x then (1 : ℝ) else 0) * (𝔼 t, score t) := by
  have total := sum_balanced good out balanced (fun _ => 1)
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one] at total
  simp only [Finset.expect_eq_sum_div_card, Finset.card_univ, sum_balanced good out balanced, total]
  have pos : (0 : ℝ) < Fintype.card B := by exact_mod_cast Fintype.card_pos
  rw [div_mul_div_comm, mul_comm (Fintype.card A : ℝ), mul_right_comm (m : ℝ),
    mul_comm (Fintype.card B : ℝ) (Fintype.card A : ℝ), mul_div_mul_right _ _ pos.ne']

omit balanced in
private theorem probability_range (witness : ∃ x, good x) :
    let p := 𝔼 x, if good x then (1 : ℝ) else 0
    0 < p ∧ p ≤ 1 := by
  obtain ⟨b, hb⟩ := witness
  dsimp only
  constructor
  · apply Finset.expect_pos'
    · intro x _
      split <;> norm_num
    · exact ⟨b, Finset.mem_univ b, by rw [ite_eq_left hb]; norm_num⟩
  · have : Nonempty A := ⟨b⟩
    calc
      _ ≤ 𝔼 _x : A, (1 : ℝ) := Finset.expect_le_expect fun _ _ => by split <;> norm_num
      _ = _ := Finset.expect_const Finset.univ_nonempty _

end

private theorem balanced (t : Output) :
    Nat.card {b : Blocks // Good b ∧ vector b = t} = startCount wordCount 4160 4096 ^ 256 :=
  Nat.card_eq_fintype_card.trans (count t)

def success : ℝ := 𝔼 b : Blocks, if Good b then (1 : ℝ) else 0

theorem law (score : Output → ℝ) :
    (𝔼 b : Blocks, if Good b then score (vector b) else 0) = success * 𝔼 s, score s :=
  balanced_law Good vector balanced score

theorem success_range : 0 < success ∧ success ≤ 1 := by
  obtain ⟨b, hb, _⟩ := reaches 0
  exact probability_range Good ⟨b, hb⟩

private theorem divide {x y z : ℝ} (h : x = y * z) (pos : 0 < y ∧ y ≤ 1) : x / y = z := by
  rw [h, mul_div_cancel_left₀ _ pos.1.ne']

theorem conditional_law (score : Output → ℝ) :
    (𝔼 b : Blocks, if Good b then score (vector b) else 0) / success = 𝔼 s, score s :=
  divide (law score) success_range

#audit_axioms ProtogaLattice.Akita.Fresh24.Pages.law
#audit_axioms ProtogaLattice.Akita.Fresh24.Pages.success_range
#audit_axioms ProtogaLattice.Akita.Fresh24.Pages.conditional_law
end
end ProtogaLattice.Akita.Fresh24.Pages
