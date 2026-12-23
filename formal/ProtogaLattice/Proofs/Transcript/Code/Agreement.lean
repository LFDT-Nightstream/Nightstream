import ProtogaLattice.Spec.Transcript.Code.Agreement
import Mathlib.Algebra.Order.Field.Rat
import Mathlib.Data.Fintype.Card

/-!
# Mutual correlated agreement: the trivial cases

`MutualCorrelatedAgreement` (`Spec.Transcript.Code.Agreement`) is a hypothesis. These facts
check its statement against uses and say nothing about a code of interest.

* `mutualCorrelatedAgreement_one`: it holds at error `1` for every code and generator.
* `mutualCorrelatedAgreement_univ`: the code of all words has it at error `0`, since every word
  is a codeword.
* `MutualCorrelatedAgreement.mono`: it holds at every larger error and fewer disagreements.
-/

namespace ProtogaLattice.RoK.Code

open Finset

variable {ι F : Type*} [Fintype ι] [DecidableEq ι] [Field F] {ℓ : ℕ} {Ω : Type*} [Fintype Ω]
  {C : Set (ι → F)} {gen : Ω → Fin ℓ → F} {e : ℕ} {err : ℚ}

theorem mutualCorrelatedAgreement_one (C : Set (ι → F)) (gen : Ω → Fin ℓ → F) (e : ℕ) :
    MutualCorrelatedAgreement C gen e 1 := by
  intro f
  rw [one_mul]
  exact_mod_cast card_le_univ _

theorem not_agreementFails_univ (f : Fin ℓ → ι → F) (e : ℕ) (γ : Fin ℓ → F) :
    ¬ AgreementFails (Set.univ : Set (ι → F)) f e γ := by
  rintro ⟨S, -, -, i, hi⟩
  obtain ⟨j, -, hj⟩ := hi (f i) (Set.mem_univ _)
  exact hj rfl

theorem mutualCorrelatedAgreement_univ (gen : Ω → Fin ℓ → F) (e : ℕ) :
    MutualCorrelatedAgreement (Set.univ : Set (ι → F)) gen e 0 := by
  intro f
  simp [not_agreementFails_univ]

theorem AgreementFails.mono {f : Fin ℓ → ι → F} {γ : Fin ℓ → F} {e' : ℕ}
    (h : AgreementFails C f e' γ) (he : e' ≤ e) : AgreementFails C f e γ := by
  obtain ⟨S, hS, hrest⟩ := h
  exact ⟨S, hS.trans he, hrest⟩

theorem MutualCorrelatedAgreement.mono {e' : ℕ} {err' : ℚ}
    (h : MutualCorrelatedAgreement C gen e err) (he : e' ≤ e) (herr : err ≤ err') :
    MutualCorrelatedAgreement C gen e' err' := by
  classical
  intro f
  refine le_trans ?_ ((h f).trans (mul_le_mul_of_nonneg_right herr (Nat.cast_nonneg _)))
  exact_mod_cast card_le_card fun α hα => by
    simp only [mem_filter, mem_univ, true_and] at hα ⊢
    exact hα.mono he

end ProtogaLattice.RoK.Code
