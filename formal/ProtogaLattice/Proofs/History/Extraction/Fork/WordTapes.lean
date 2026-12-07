import ProtogaLattice.Proofs.History.Extraction.Fork.Words

/-! # Event probabilities on bounded tapes of raw and complete-block fold replies -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryFoldFork

open Finset Params

open Classical in
noncomputable def frequency {A : Type} [Fintype A] (event : A → Prop) : ℚ :=
  ((univ.filter event).card : ℚ) / Fintype.card A

theorem frequency_compl {A : Type} [Fintype A] [Nonempty A] (p : A → Prop) :
    frequency (fun x => ¬ p x) = 1 - frequency p := by
  classical
  have both := @card_filter_add_card_filter_not A univ p (fun _ => Classical.propDecidable _) (fun _ => Classical.propDecidable _)
  have pos : (0 : ℚ) < Fintype.card A := by exact_mod_cast Fintype.card_pos
  apply eq_sub_iff_add_eq.mpr
  rw [frequency,frequency,← add_div,add_comm,← Nat.cast_add,both,card_univ,div_self pos.ne']

theorem restricted_mass {A B : Type} [Fintype A] [Fintype B] [Nonempty A] (e : A ↪ B) (p : B → Prop) :
    (Fintype.card A / (Fintype.card B : ℚ)) * frequency (p ∘ e) ≤ frequency p := by
  classical
  have count : ((univ.filter (p ∘ e)).map e) ⊆ univ.filter p := by
    intro y hy
    obtain ⟨x,hx,rfl⟩ := mem_map.mp hy
    exact mem_filter.mpr ⟨mem_univ _,(mem_filter.mp hx).2⟩
  have c := card_le_card count
  rw [card_map] at c
  have pos : (0 : ℚ) < Fintype.card A := by exact_mod_cast Fintype.card_pos
  rw [frequency,frequency]
  have cancel (v : ℚ) : (Fintype.card A / (Fintype.card B : ℚ)) * (v / Fintype.card A) = v / Fintype.card B := by
    field_simp
  rw [cancel]
  exact div_le_div_of_nonneg_right (Nat.cast_le.mpr c) (Nat.cast_nonneg _)

theorem frequency_gap {A B : Type} [Fintype A] [Fintype B] [Nonempty A] [Nonempty B]
    (e : A ↪ B) (p : B → Prop) :
    |frequency p - frequency (p ∘ e)| ≤ 1 - Fintype.card A / (Fintype.card B : ℚ) := by
  classical
  let weight : ℚ := Fintype.card A / (Fintype.card B : ℚ)
  have w : weight ≤ 1 := (div_le_one (by exact_mod_cast Fintype.card_pos)).mpr (by exact_mod_cast Fintype.card_le_of_embedding e)
  have lo : 0 ≤ frequency (p ∘ e) := div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _)
  have hi : frequency (p ∘ e) ≤ 1 := (div_le_one (by exact_mod_cast Fintype.card_pos)).mpr
    (by exact_mod_cast (card_filter_le univ (p ∘ e)).trans_eq card_univ)
  have yes : weight * frequency (p ∘ e) ≤ frequency p := restricted_mass e p
  have no := restricted_mass e (fun x => ¬ p x)
  change weight * frequency (fun x => ¬ (p ∘ e) x) ≤ frequency (fun x => ¬ p x) at no
  rw [frequency_compl, frequency_compl] at no
  change _ ≤ 1-weight
  exact abs_le.mpr ⟨by nlinarith [mul_nonneg (sub_nonneg.mpr hi) (sub_nonneg.mpr w)],
    by nlinarith [mul_nonneg lo (sub_nonneg.mpr w)]⟩

def completeTape (n : ℕ) : (Fin n → Block × Index) ↪ (Fin n → Words) where
  toFun t i := wordEquiv (.inl (t i))
  inj' _ _ h := funext fun i => Sum.inl.inj (wordEquiv.injective (congrFun h i))

theorem tape_bias (n : ℕ) (event : (Fin n → Words) → Prop) :
    |frequency event - frequency (event ∘ completeTape n)| ≤
      n * (((v1Modulus^5 % 5^64 : ℕ) : ℚ) / (v1Modulus : ℚ)^5) := by
  let _ : Nonempty Block := ⟨⟨0,by decide⟩⟩
  have gap := frequency_gap (completeTape n) event
  refine gap.trans ?_
  simp only [Fintype.card_fun,Fintype.card_fin,Fintype.card_prod,Nat.cast_pow,Nat.cast_mul]
  rw [← div_pow]
  let kept : ℚ := (((v1Modulus ^ 5 / 5 ^ 64 : ℕ) : ℚ) * 5^64) / (v1Modulus : ℚ)^5
  have nonneg : 0 ≤ kept := by dsimp only [kept]; positivity
  have complement : 1-kept = ((v1Modulus^5 % 5^64 : ℕ) : ℚ) / (v1Modulus : ℚ)^5 := by
    norm_num [kept,v1Modulus]
  have bound := one_add_mul_sub_le_pow (by linarith : -1 ≤ kept) n
  change 1 - kept^n ≤ _
  rw [← complement]
  linarith

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryFoldFork
