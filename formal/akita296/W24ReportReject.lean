import W24ReportSampling

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.W24.Raw
open NightstreamFPrime.Spec.Checkpoint (expect_cons)
open scoped BigOperators

variable {A : Type} (good : A → Prop) [DecidablePred good]

def pick : (n : ℕ) → (Fin n → A) → Option {a // good a}
  | 0, _ => none
  | n + 1, tape =>
      if accepted : good (tape 0) then some ⟨tape 0, accepted⟩
      else pick n (Fin.tail tape)

variable [Fintype A] [Nonempty A] [Nonempty {a // good a}]

noncomputable def rate := (Fintype.card {a // good a} : ℝ) / Fintype.card A

private theorem first (f : {a // good a} → ℝ) (rest : ℝ) :
    (𝔼 a, if h : good a then f ⟨a, h⟩ else rest) =
      rate good * (𝔼 a, f a) + (1 - rate good) * rest := by
  have pos : (Fintype.card {a // good a} : ℝ) ≠ 0 := by positivity
  have all : (Fintype.card A : ℝ) ≠ 0 := by positivity
  rw [Finset.expect_eq_sum_div_card, Finset.expect_eq_sum_div_card, Finset.card_univ,
    Finset.card_univ, ← Fintype.sum_subtype_add_sum_subtype good]
  have card : (Fintype.card {a // ¬good a} : ℝ) =
      (Fintype.card A : ℝ) - Fintype.card {a // good a} := by
    have h := Fintype.card_subtype_compl good
    have le : Fintype.card {a // good a} ≤ Fintype.card A := Fintype.card_subtype_le _
    rw [h, Nat.cast_sub le]
  have reject (a : {a // ¬ good a}) : (if h : good a.val then f ⟨a.val,h⟩ else rest) = rest :=
    dite_eq_right a.property
  simp only [dite_eq_left (Subtype.property _), reject,
    Finset.sum_const, Finset.card_univ, nsmul_eq_mul, card, rate]
  field_simp

theorem pick_expect (f : {a // good a} → ℝ) (n : ℕ) :
    (𝔼 tape, lift f (pick good n tape)) =
      (1 - (1 - rate good) ^ n) * (𝔼 a, f a) := by
  induction n with
  | zero => simp [pick, lift]
  | succ n ih =>
    rw [expect_cons]
    let rest := 𝔼 tape, lift f (pick good n tape)
    have atHead (a : A) :
        (𝔼 tape : Fin n → A, lift f (pick good (n+1) (Fin.cons a tape))) =
          if h : good a then f ⟨a,h⟩ else rest := by
      by_cases h : good a
      · simp [pick, h, lift]
        exact Finset.expect_const (Finset.univ_nonempty (α := Fin n → A)) (f ⟨a,h⟩)
      · simp [pick, h, rest]
    rw [Finset.expect_congr rfl (fun a _ => atHead a), first, pow_succ]
    dsimp only [rest]
    rw [ih]
    ring

theorem pick_law (n : ℕ) (error : ℝ) (tail : (1 - rate good) ^ n ≤ error) :
    Law (pick good n) error := by
  intro f ok
  rw [pick_expect, sub_mul, one_mul]
  have le : (𝔼 a, f a) ≤ 1 :=
    (Finset.expect_le_expect fun a _ => (ok a).2).trans
      (Finset.expect_const Finset.univ_nonempty _).le
  have small : rate good ≤ 1 := by
    unfold rate
    rw [div_le_iff₀ (by positivity), one_mul]
    exact_mod_cast Fintype.card_subtype_le good
  have h := (mul_le_of_le_one_right (pow_nonneg (sub_nonneg.mpr small) n) le).trans tail
  linarith

theorem filter_law (mass : 1 / 32 ≤ rate good) :
    Law (pick good 4096) (1 / 2 ^ 128) := by
  apply pick_law
  have small : rate good ≤ 1 := by
    unfold rate
    rw [div_le_iff₀ (by positivity), one_mul]
    exact_mod_cast Fintype.card_subtype_le good
  have block : (1 - rate good) ^ 32 ≤ 1 / 2 := by
    refine (pow_le_pow_left₀ (sub_nonneg.mpr small)
      (show 1 - rate good ≤ 31 / 32 by linarith) 32).trans ?_
    norm_num
  rw [show 4096 = 32 * 128 by decide, pow_mul, show (1 : ℝ) / 2 ^ 128 = (1 / 2) ^ 128 by norm_num]
  exact pow_le_pow_left₀ (pow_nonneg (sub_nonneg.mpr small) _) block _

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Raw.pick_law
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Raw.filter_law

end ProtogaLattice.Akita.Fresh24.W24.Raw
