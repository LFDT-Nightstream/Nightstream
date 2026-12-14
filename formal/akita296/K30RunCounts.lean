import K30ChoiceMean

set_option autoImplicit false

namespace ProtogaLattice.Akita.Automatic

abbrev Counts := Fin 3 → Fin 64
abbrev Folded := {v : Counts // ∃ c, 0 < (v c).val}
abbrev Tag := Option Folded

def prior : Tag → Counts
  | none => 0
  | some v => v.val

def tag (v : Counts) : Tag :=
  if h : ∃ c, 0 < (v c).val then some ⟨v, h⟩ else none

theorem tag_prior (i : Tag) : tag (prior i) = i := by
  cases i with
  | none => simp [prior, tag]
  | some v => exact dite_eq_left v.property

theorem prior_tag (v : Counts) : prior (tag v) = v := by
  unfold tag
  split
  · rfl
  · next absent =>
    push Not at absent
    exact funext fun c => Fin.ext (Nat.eq_zero_of_le_zero (absent c)).symm

theorem card_tag : Fintype.card Tag = 2^18 := by
  rw [Fintype.card_congr (⟨prior, tag, tag_prior, prior_tag⟩ : Tag ≃ Counts)]
  norm_num [Counts, Fintype.card_fun]

def steps (i : Tag) (c : Fin 3) := (prior i c).val + 1

theorem unique_tag {i j : Tag} (same : ∀ c, steps i c = steps j c) : i = j := by
  have h : prior i = prior j := funext fun c => Fin.ext (Nat.succ.inj (same c))
  rw [← tag_prior i, ← tag_prior j, h]

theorem all_one (i : Tag) : (∀ c, steps i c = 1) ↔ i = none := by
  exact ⟨fun h => unique_tag (j := none) h, fun h => h ▸ fun _ => rfl⟩

theorem legal (i : Tag) (c : Fin 3) : 1 ≤ steps i c ∧ steps i c ≤ 64 :=
  ⟨Nat.succ_pos _, (prior i c).isLt⟩

end ProtogaLattice.Akita.Automatic

#audit_axioms ProtogaLattice.Akita.Automatic.tag_prior
#audit_axioms ProtogaLattice.Akita.Automatic.prior_tag
#audit_axioms ProtogaLattice.Akita.Automatic.card_tag
#audit_axioms ProtogaLattice.Akita.Automatic.unique_tag
#audit_axioms ProtogaLattice.Akita.Automatic.all_one
#audit_axioms ProtogaLattice.Akita.Automatic.legal
