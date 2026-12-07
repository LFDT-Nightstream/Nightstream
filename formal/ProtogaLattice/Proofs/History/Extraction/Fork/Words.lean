import ProtogaLattice.Proofs.History.Extraction.Fold.Fork

/-! # Splitting all five field words into a fork challenge and the remaining randomness -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryFoldFork

open Math Params

abbrev Words := Fin 5 → Fin v1Modulus
abbrev Index := Fin (5^64)
abbrev Block := Fin (v1Modulus^5 / 5^64)
abbrev Tail := Fin (v1Modulus^5 % 5^64)

def wordEquiv : ((Block × Index) ⊕ Tail) ≃ Words :=
  (Equiv.sumCongr finProdFinEquiv (Equiv.refl Tail)).trans
    (finSumFinEquiv.trans ((finCongr (Nat.div_add_mod' _ _)).trans finFunctionFinEquiv.symm))

theorem block_decodes (b : Block) (i : Index) :
    RqC.toRq (challengeOfDraw (N := 64) (wordEquiv (.inl (b,i)))) =
      challengeOfDigits (q := v1Modulus) (finFunctionFinEquiv.symm i) := by
  apply (toRq_challengeOfDraw_eq_iff (by decide) _ _).mpr
  simp only [wordEquiv,Equiv.trans_apply,Equiv.apply_symm_apply,Equiv.sumCongr_apply,
    Sum.map_inl,finSumFinEquiv_apply_left]
  change (i.val + 5^64 * b.val) % 5^64 = i.val
  simp [Nat.add_mod]

theorem different_blocks {b b' : Block} {i j : Index} (distinct : i ≠ j) :
    RqC.toRq (challengeOfDraw (N := 64) (wordEquiv (.inl (b,i)))) ≠
      RqC.toRq (challengeOfDraw (N := 64) (wordEquiv (.inl (b',j)))) := by
  rw [block_decodes,block_decodes]
  exact fun eq => distinct (finFunctionFinEquiv.symm.injective (challengeOfDigits_injective (by decide) eq))

def incomplete (w : Words) : Prop := ∃ t, wordEquiv (.inr t) = w

def tailEquiv : Tail ≃ {w : Words // incomplete w} where
  toFun t := ⟨wordEquiv (.inr t),t,rfl⟩
  invFun w := (wordEquiv.symm w.val).getRight (by
    obtain ⟨t,ht⟩ := w.property
    rw [← ht,Equiv.symm_apply_apply]; rfl)
  left_inv t := by simp
  right_inv w := by
    obtain ⟨w, ⟨t,rfl⟩⟩ := w
    apply Subtype.ext
    simp

theorem tail_rate :
    (Nat.card {w : Words // incomplete w} : ℚ) / (v1Modulus : ℚ)^5 =
      ((v1Modulus^5 % 5^64 : ℕ) : ℚ) / (v1Modulus : ℚ)^5 ∧
    (Nat.card {w : Words // incomplete w} : ℚ) / (v1Modulus : ℚ)^5 < 1 / 2^171 := by
  rw [Nat.card_congr tailEquiv.symm, Nat.card_fin]
  constructor
  · rfl
  · norm_num [v1Modulus]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryFoldFork
