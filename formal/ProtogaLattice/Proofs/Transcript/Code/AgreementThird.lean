import ProtogaLattice.Proofs.Transcript.Code.AgreementPairs
import ProtogaLattice.Proofs.Transcript.Code.ReedSolomon
import Mathlib.Combinatorics.Enumerative.DoubleCounting

/-!
# Mutual correlated agreement of every linear code within a third of its distance

`MutualCorrelatedAgreement` (`Spec.Transcript.Code.Agreement`) is a hypothesis of the
accumulation scheme. Here it is a theorem for the generator `γ ↦ (1 − γ, γ)` of two words, for
every linear code of distance `d`, at `e` disagreements with `3 e < d`, with at most `e + 1`
failing challenges. ePrint 2025/753, Section 2.9, states the property for every linear code at
`δ(C) / 3` with error `n / |F|` and cites Ligero and WHIR. The proof here follows neither source.
It is a count.

Write the fold as the line `g_α = h₀ + α h₁` with `h₀ = f₀` and `h₁ = f₁ − f₀`, and let `A` be
the challenges `α` at which `g_α` is within `e` of a codeword `c_α`.

* `eq_line_of_hammingDist_le`: with two challenges in `A`, the `c_α` are a line `u₀ + α u₁` of
  codewords. Three points of the two lines agree off `3 e < d` positions.
* `card_mul_card_sub_le`: let `D` be the positions where `(h₀, h₁) ≠ (u₀, u₁)`. At a position of
  `D` the two lines meet at one `α` at most, and each `α ∈ A` meets at all but `e` positions of
  `D`. So `#A · (#D − e) ≤ #D`.
* `card_agreementFails_pairGen_le`: so `#A ≥ e + 2` forces `#D ≤ e`. The event of
  Definition 3.15 at `α` needs a position of `D` at which the lines meet at `α`, and there are at
  most `#D ≤ e` such `α`. Otherwise `#A ≤ e + 1`, and the event needs `α ∈ A`.
* `mutualCorrelatedAgreement_pairGen_of_three_mul_lt`: the property, at error `(e + 1) / |F|`.
* `ReedSolomon.mutualCorrelatedAgreement_words_of_three_mul_lt`: the Reed-Solomon case, where
  `d = n − k + 1`.

The radius is a third of the distance, not the half that DR-041's parameters take
(`Spec.Transcript.Code.AgreementInstance`).
-/

namespace ProtogaLattice.RoK.Code

open Finset

variable {ι F : Type*} [Fintype ι] [DecidableEq ι] [Field F] [DecidableEq F] {d e : ℕ}

omit [Fintype ι] [DecidableEq ι] [DecidableEq F] in
theorem sum_pairGen_eq_line (α : F) (f : Fin 2 → ι → F) (x : ι) :
    ∑ i, pairGen α i * f i x = (f 0 + α • (f 1 - f 0)) x := by
  rw [sum_pairGen]
  simp only [Pi.add_apply, Pi.smul_apply, Pi.sub_apply, smul_eq_mul]
  ring

omit [DecidableEq F] in
theorem eq_of_line_eq {a₀ a₁ b₀ b₁ α β : F} (hD : a₀ ≠ b₀ ∨ a₁ ≠ b₁)
    (hα : a₀ + α * a₁ = b₀ + α * b₁) (hβ : a₀ + β * a₁ = b₀ + β * b₁) : α = β := by
  by_contra hne
  have hmul : (α - β) * (a₁ - b₁) = 0 := by linear_combination hα - hβ
  have h₁ : a₁ = b₁ :=
    sub_eq_zero.mp ((mul_eq_zero.mp hmul).resolve_left (sub_ne_zero.mpr hne))
  have h₀ : a₀ = b₀ := by
    rw [h₁] at hα
    exact add_right_cancel hα
  exact hD.elim (fun h => h h₀) fun h => h h₁

/-- With `3 e < d`, the codewords within `e` of the points of a line of words are a line of
codewords, once two points of the line have one. -/
theorem eq_line_of_hammingDist_le {C : Submodule F (ι → F)} (hC : HasDist (C : Set (ι → F)) d)
    (h3 : 3 * e < d) {h₀ h₁ : ι → F} {α₁ α₂ : F} (hα : α₁ ≠ α₂) {c₁ c₂ : ι → F} (hc₁ : c₁ ∈ C)
    (hc₂ : c₂ ∈ C) (hd₁ : hammingDist (h₀ + α₁ • h₁) c₁ ≤ e)
    (hd₂ : hammingDist (h₀ + α₂ • h₁) c₂ ≤ e) :
    ∃ u₀ ∈ C, ∃ u₁ ∈ C, ∀ (α : F) (c : ι → F), c ∈ C → hammingDist (h₀ + α • h₁) c ≤ e →
      c = u₀ + α • u₁ := by
  have hne : α₁ - α₂ ≠ 0 := sub_ne_zero.mpr hα
  have hu₁ : (α₁ - α₂)⁻¹ • (c₁ - c₂) ∈ C := C.smul_mem _ (C.sub_mem hc₁ hc₂)
  have hu₀ : c₁ - α₁ • (α₁ - α₂)⁻¹ • (c₁ - c₂) ∈ C := C.sub_mem hc₁ (C.smul_mem _ hu₁)
  refine ⟨_, hu₀, _, hu₁, fun α c hc hd => ?_⟩
  by_contra hcu
  have hdist := hC c hc _ (C.add_mem hu₀ (C.smul_mem α hu₁)) hcu
  have hsub : (univ.filter fun x =>
      c x ≠ (c₁ - α₁ • (α₁ - α₂)⁻¹ • (c₁ - c₂) + α • (α₁ - α₂)⁻¹ • (c₁ - c₂)) x) ⊆
      ((univ.filter fun x => (h₀ + α₁ • h₁) x ≠ c₁ x) ∪
        univ.filter fun x => (h₀ + α₂ • h₁) x ≠ c₂ x) ∪
        univ.filter fun x => (h₀ + α • h₁) x ≠ c x := by
    intro x hx
    simp only [mem_filter, mem_univ, true_and, mem_union] at hx ⊢
    by_contra hall
    push Not at hall
    obtain ⟨⟨e₁, e₂⟩, e₃⟩ := hall
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul] at e₁ e₂ e₃
    refine hx ?_
    simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    rw [← e₁, ← e₂, ← e₃]
    field_simp
    ring
  have hcard := (card_le_card hsub).trans
    ((card_union_le _ _).trans (Nat.add_le_add_right (card_union_le _ _) _))
  unfold hammingDist at hdist hd₁ hd₂ hd
  omega

omit [DecidableEq ι] in
/-- The count: a line of words `h₀ + α h₁` and a line `u₀ + α u₁`, with `D` the positions where
`(h₀, h₁) ≠ (u₀, u₁)`. If the two are within `e` at every `α ∈ A`, then
`#A · (#D − e) ≤ #D`. -/
theorem card_mul_card_sub_le {h₀ h₁ u₀ u₁ : ι → F} (A : Finset F)
    (hA : ∀ α ∈ A, hammingDist (h₀ + α • h₁) (u₀ + α • u₁) ≤ e) :
    #A * (#{x | h₀ x ≠ u₀ x ∨ h₁ x ≠ u₁ x} - e) ≤ #{x | h₀ x ≠ u₀ x ∨ h₁ x ≠ u₁ x} := by
  set D : Finset ι := {x | h₀ x ≠ u₀ x ∨ h₁ x ≠ u₁ x} with hD
  have hcount := sum_card_bipartiteAbove_eq_sum_card_bipartiteBelow (s := A) (t := D)
    fun α x => h₀ x + α * h₁ x = u₀ x + α * u₁ x
  have hlow : ∀ α ∈ A, #D - e ≤
      #(D.bipartiteAbove (fun α x => h₀ x + α * h₁ x = u₀ x + α * u₁ x) α) := by
    intro α hα
    have hsplit := card_filter_add_card_filter_not (s := D)
      fun x => h₀ x + α * h₁ x = u₀ x + α * u₁ x
    have hneg : #{x ∈ D | ¬ (h₀ x + α * h₁ x = u₀ x + α * u₁ x)} ≤ e :=
      (card_le_card fun x hx => by
        simp only [mem_filter, mem_univ, true_and] at hx ⊢
        simpa using hx.2).trans (hA α hα)
    rw [bipartiteAbove]
    omega
  have hup : ∀ x ∈ D, #(A.bipartiteBelow (fun α x => h₀ x + α * h₁ x = u₀ x + α * u₁ x) x) ≤ 1 := by
    intro x hx
    refine card_le_one.mpr fun α hα β hβ => ?_
    simp only [bipartiteBelow, mem_filter] at hα hβ
    exact eq_of_line_eq (by simpa [hD] using hx) hα.2 hβ.2
  calc #A * (#D - e) = ∑ _α ∈ A, (#D - e) := by simp
    _ ≤ ∑ α ∈ A, #(D.bipartiteAbove (fun α x => h₀ x + α * h₁ x = u₀ x + α * u₁ x) α) :=
        sum_le_sum hlow
    _ = ∑ x ∈ D, #(A.bipartiteBelow (fun α x => h₀ x + α * h₁ x = u₀ x + α * u₁ x) x) := hcount
    _ ≤ ∑ _x ∈ D, 1 := sum_le_sum hup
    _ = #D := by simp

open Classical in
/-- **At most `e + 1` challenges fail.** For a linear code of distance `d` and `3 e < d`, the
challenges `α` at which two words have the event of ePrint 2025/753, Definition 3.15, for the
combination `(1 − α, α)` number at most `e + 1`. -/
theorem card_agreementFails_pairGen_le [Fintype F] {C : Submodule F (ι → F)}
    (hC : HasDist (C : Set (ι → F)) d) (h3 : 3 * e < d) (f : Fin 2 → ι → F) :
    #{α : F | AgreementFails (C : Set (ι → F)) f e (pairGen α)} ≤ e + 1 := by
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
  by_cases hAcard : #A ≤ e + 1
  · exact (card_le_card hbadA).trans hAcard
  obtain ⟨α₁, hα₁, α₂, hα₂, hne⟩ := one_lt_card.mp (by omega : 1 < #A)
  obtain ⟨c₁, hc₁, hd₁⟩ := (mem_filter.mp hα₁).2
  obtain ⟨c₂, hc₂, hd₂⟩ := (mem_filter.mp hα₂).2
  obtain ⟨u₀, hu₀, u₁, hu₁, hline⟩ := eq_line_of_hammingDist_le hC h3 hne hc₁ hc₂ hd₁ hd₂
  have hAline : ∀ α ∈ A, hammingDist (h₀ + α • h₁) (u₀ + α • u₁) ≤ e := by
    intro α hα
    obtain ⟨c, hc, hd⟩ := (mem_filter.mp hα).2
    exact hline α c hc hd ▸ hd
  have hcount := card_mul_card_sub_le A hAline
  set D : Finset ι := {x | h₀ x ≠ u₀ x ∨ h₁ x ≠ u₁ x} with hD
  have hDcard : #D ≤ e := by
    by_contra hlt
    have hmul := Nat.mul_le_mul_right (#D - e) (by omega : e + 2 ≤ #A)
    have hpos : 1 ≤ #D - e := by omega
    have hpos' := Nat.mul_le_mul_left e hpos
    have hexp : (e + 2) * (#D - e) = e * (#D - e) + 2 * (#D - e) := by ring
    omega
  have hbadD : ({α : F | AgreementFails (C : Set (ι → F)) f e (pairGen α)} : Finset F) ⊆
      D.biUnion fun x => {α : F | h₀ x + α * h₁ x = u₀ x + α * u₁ x} := by
    intro α hα
    obtain ⟨S, hS, ⟨u, hu, hon⟩, i, hi⟩ := (mem_filter.mp hα).2
    have huline : u = u₀ + α • u₁ := hline α u hu (hclose hS hon)
    have hmeet : ∀ j ∈ S, h₀ j + α * h₁ j = u₀ j + α * u₁ j := fun j hj => by
      have h : (h₀ + α • h₁) j = (u₀ + α • u₁) j :=
        huline ▸ (sum_pairGen_eq_line α f j).symm.trans (hon j hj).symm
      simpa using h
    by_contra hno
    have hoff : ∀ j ∈ S, h₀ j = u₀ j ∧ h₁ j = u₁ j := fun j hj => by
      by_contra hjD
      refine hno (mem_biUnion.mpr ⟨j, ?_, mem_filter.mpr ⟨mem_univ _, hmeet j hj⟩⟩)
      rw [hD, mem_filter]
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
        eq_of_line_eq (by simpa [hD] using hx) (mem_filter.mp hα).2 (mem_filter.mp hβ).2
    _ = #D := by simp
    _ ≤ e + 1 := hDcard.trans (Nat.le_succ e)

/-- **Mutual correlated agreement of every linear code within a third of its distance**, for the
generator `γ ↦ (1 − γ, γ)` of two words: at `e` disagreements with `3 e < d` the error is
`(e + 1) / |F|`. -/
theorem mutualCorrelatedAgreement_pairGen_of_three_mul_lt [Fintype F] {C : Submodule F (ι → F)}
    (hC : HasDist (C : Set (ι → F)) d) (h3 : 3 * e < d) :
    MutualCorrelatedAgreement (C : Set (ι → F)) (pairGen (F := F)) e
      ((e + 1 : ℕ) / Fintype.card F) := by
  intro f
  rw [div_mul_cancel₀ _ (Nat.cast_ne_zero.mpr Fintype.card_ne_zero)]
  exact_mod_cast card_agreementFails_pairGen_le hC h3 f

/-- The Reed-Solomon code on distinct points has mutual correlated agreement for the generator
`γ ↦ (1 − γ, γ)` at `e` disagreements with `3 e < n − k + 1`, with error `(e + 1) / |F|`. -/
theorem ReedSolomon.mutualCorrelatedAgreement_words_of_three_mul_lt [Fintype F] {n k : ℕ}
    {x : Fin n → F} (hx : Function.Injective x) (h3 : 3 * e < n - k + 1) :
    MutualCorrelatedAgreement (ReedSolomon.words x k : Set (Fin n → F)) (pairGen (F := F)) e
      ((e + 1 : ℕ) / Fintype.card F) :=
  mutualCorrelatedAgreement_pairGen_of_three_mul_lt (ReedSolomon.hasDist_words hx) h3

end ProtogaLattice.RoK.Code
