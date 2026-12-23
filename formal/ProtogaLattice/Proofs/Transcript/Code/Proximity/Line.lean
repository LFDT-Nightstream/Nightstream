import ProtogaLattice.Proofs.Transcript.Code.AgreementThird

/-!
# From correlated agreement over lines to mutual correlated agreement

WHIR, ePrint 2024/1586, Lemma 4.10: within half the distance of a linear code, correlated
agreement gives mutual correlated agreement at the same error.

* `LineAgreement C e B`: correlated agreement over lines, the statement of Ben-Sasson, Carmon,
  Ishai, Kopparty and Saraf, ePrint 2020/654, Theorem 4.1, for a code `C`, `e` disagreements and
  the bound `B`.
* `card_agreementFails_pairGen_le_of_lineAgreement`: for a linear code of distance `d` and
  `2 e < d`, at most `max B e` challenges have the event of ePrint 2025/753, Definition 3.15.
* `mutualCorrelatedAgreement_pairGen_of_lineAgreement`: the property at error `B / |F|` when
  `e ≤ B`.

WHIR's lemma as printed has the bound `min {1 − δ_C / 2, B}`. Its proof and Corollary 4.11 use
the larger of the two, as here: the count is `max B e`. The proof here is a count and does not
use correlated agreement at a smaller distance as WHIR's does. Once two words agree with
codewords `u₀`, `u₁` off a set `D` of at most `e` positions, a failing challenge is a root of
one of the `#D` lines `h₀ x + α h₁ x = u₀ x + α u₁ x`, `x ∈ D`.
-/

namespace ProtogaLattice.RoK.Code

open Finset

variable {ι F : Type*} [Fintype ι] [DecidableEq ι] [Field F] [DecidableEq F] {d e B : ℕ}

/-- **Correlated agreement over lines** (ePrint 2020/654, Theorem 4.1, as a property of a code):
if more than `B` points `h₀ + α h₁` of a line of words are within `e` of the code, then two
codewords agree with `h₀` and `h₁` off one set of at most `e` positions. -/
def LineAgreement (C : Set (ι → F)) (e B : ℕ) : Prop :=
  ∀ (h₀ h₁ : ι → F) (A : Finset F), (∀ α ∈ A, ∃ c ∈ C, hammingDist (h₀ + α • h₁) c ≤ e) →
    B < #A → ∃ u₀ ∈ C, ∃ u₁ ∈ C, #{x | h₀ x ≠ u₀ x ∨ h₁ x ≠ u₁ x} ≤ e

omit [DecidableEq ι] in
theorem hammingDist_line_le (h₀ h₁ u₀ u₁ : ι → F) (α : F) :
    hammingDist (h₀ + α • h₁) (u₀ + α • u₁) ≤ #{x | h₀ x ≠ u₀ x ∨ h₁ x ≠ u₁ x} := by
  refine card_le_card fun x hx => ?_
  simp only [mem_filter, mem_univ, true_and, Pi.add_apply, Pi.smul_apply, smul_eq_mul] at hx ⊢
  by_contra hno
  push Not at hno
  exact hx (by rw [hno.1, hno.2])

open Classical in
/-- **WHIR, Lemma 4.10, as a count.** For a linear code of distance `d` with correlated
agreement over lines at `e` disagreements and bound `B`, and `2 e < d`: the challenges `α` at
which two words have the event of ePrint 2025/753, Definition 3.15, for the combination
`(1 − α, α)` number at most `max B e`. -/
theorem card_agreementFails_pairGen_le_of_lineAgreement [Fintype F] {C : Submodule F (ι → F)}
    (hC : HasDist (C : Set (ι → F)) d) (h2 : 2 * e < d)
    (hline : LineAgreement (C : Set (ι → F)) e B) (f : Fin 2 → ι → F) :
    #{α : F | AgreementFails (C : Set (ι → F)) f e (pairGen α)} ≤ max B e := by
  set h₀ : ι → F := f 0 with hh₀
  set h₁ : ι → F := f 1 - f 0 with hh₁
  have hclose : ∀ {α : F} {S : Finset ι} {u : ι → F}, #Sᶜ ≤ e →
      (∀ j ∈ S, u j = ∑ i, pairGen α i * f i j) → hammingDist (h₀ + α • h₁) u ≤ e := by
    intro α S u hS hon
    refine (card_le_card fun j hj => ?_).trans hS
    rw [mem_compl]
    intro hjS
    exact (mem_filter.mp hj).2 ((sum_pairGen_eq_line α f j).symm.trans (hon j hjS).symm)
  set A : Finset F := {α | ∃ c ∈ C, hammingDist (h₀ + α • h₁) c ≤ e} with hA
  have hbadA : ({α : F | AgreementFails (C : Set (ι → F)) f e (pairGen α)} : Finset F) ⊆ A := by
    intro α hα
    obtain ⟨S, hS, ⟨u, hu, hon⟩, -⟩ := (mem_filter.mp hα).2
    exact mem_filter.mpr ⟨mem_univ _, u, hu, hclose hS hon⟩
  by_cases hAcard : #A ≤ B
  · exact (card_le_card hbadA).trans (hAcard.trans (le_max_left _ _))
  obtain ⟨u₀, hu₀, u₁, hu₁, hD⟩ :=
    hline h₀ h₁ A (fun α hα => (mem_filter.mp hα).2) (not_le.mp hAcard)
  set D : Finset ι := {x | h₀ x ≠ u₀ x ∨ h₁ x ≠ u₁ x} with hDdef
  have huline : ∀ (α : F) (c : ι → F), c ∈ C → hammingDist (h₀ + α • h₁) c ≤ e →
      c = u₀ + α • u₁ := by
    intro α c hc hd
    by_contra hne
    have hdist := hC c hc _ (C.add_mem hu₀ (C.smul_mem α hu₁)) hne
    have htri := hammingDist_triangle c (h₀ + α • h₁) (u₀ + α • u₁)
    have hle : hammingDist (h₀ + α • h₁) (u₀ + α • u₁) ≤ #D := hammingDist_line_le h₀ h₁ u₀ u₁ α
    rw [hammingDist_comm c (h₀ + α • h₁)] at htri
    omega
  have hbadD : ({α : F | AgreementFails (C : Set (ι → F)) f e (pairGen α)} : Finset F) ⊆
      D.biUnion fun x => {α : F | h₀ x + α * h₁ x = u₀ x + α * u₁ x} := by
    intro α hα
    obtain ⟨S, hS, ⟨u, hu, hon⟩, i, hi⟩ := (mem_filter.mp hα).2
    have hu' : u = u₀ + α • u₁ := huline α u hu (hclose hS hon)
    have hmeet : ∀ j ∈ S, h₀ j + α * h₁ j = u₀ j + α * u₁ j := fun j hj => by
      have h : (h₀ + α • h₁) j = (u₀ + α • u₁) j :=
        hu' ▸ (sum_pairGen_eq_line α f j).symm.trans (hon j hj).symm
      simpa using h
    by_contra hno
    have hoff : ∀ j ∈ S, h₀ j = u₀ j ∧ h₁ j = u₁ j := fun j hj => by
      by_contra hjD
      refine hno (mem_biUnion.mpr ⟨j, ?_, mem_filter.mpr ⟨mem_univ _, hmeet j hj⟩⟩)
      rw [hDdef, mem_filter]
      exact ⟨mem_univ _, by tauto⟩
    fin_cases i
    · obtain ⟨j, hj, hjne⟩ := hi u₀ hu₀
      exact hjne (hoff j hj).1.symm
    · obtain ⟨j, hj, hjne⟩ := hi (u₀ + u₁) (C.add_mem hu₀ hu₁)
      refine hjne ?_
      have h := hoff j hj
      simp only [hh₀, hh₁, Pi.sub_apply] at h
      simp only [Pi.add_apply, Fin.mk_one, Fin.isValue]
      rw [← h.1, ← h.2]
      ring
  calc #{α : F | AgreementFails (C : Set (ι → F)) f e (pairGen α)}
      ≤ ∑ x ∈ D, #{α : F | h₀ x + α * h₁ x = u₀ x + α * u₁ x} :=
        (card_le_card hbadD).trans card_biUnion_le
    _ ≤ ∑ _x ∈ D, 1 := sum_le_sum fun x hx => card_le_one.mpr fun α hα β hβ =>
        eq_of_line_eq (by simpa [hDdef] using hx) (mem_filter.mp hα).2 (mem_filter.mp hβ).2
    _ = #D := by simp
    _ ≤ max B e := hD.trans (le_max_right _ _)

/-- **Mutual correlated agreement from correlated agreement over lines** (WHIR, ePrint
2024/1586, Lemma 4.10), for the generator `γ ↦ (1 − γ, γ)` of two words: a linear code of
distance `d` with `LineAgreement` at `e` disagreements and a bound `B ≥ e`, with `2 e < d`, has
the property at error `B / |F|`. -/
theorem mutualCorrelatedAgreement_pairGen_of_lineAgreement [Fintype F]
    {C : Submodule F (ι → F)} (hC : HasDist (C : Set (ι → F)) d) (h2 : 2 * e < d) (hB : e ≤ B)
    (hline : LineAgreement (C : Set (ι → F)) e B) :
    MutualCorrelatedAgreement (C : Set (ι → F)) (pairGen (F := F)) e
      ((B : ℕ) / Fintype.card F) := by
  intro f
  rw [div_mul_cancel₀ _ (Nat.cast_ne_zero.mpr Fintype.card_ne_zero)]
  exact_mod_cast (card_agreementFails_pairGen_le_of_lineAgreement hC h2 hline f).trans
    (max_le le_rfl hB)

end ProtogaLattice.RoK.Code
