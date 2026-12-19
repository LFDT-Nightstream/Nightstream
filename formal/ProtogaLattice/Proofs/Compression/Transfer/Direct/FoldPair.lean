import ProtogaLattice.Proofs.Compression.Transfer.OpeningTransfer

/-! # Keeping the original tape separate from the checkpoint retries -/

namespace ProtogaLattice.Exec.IVC.Lane.FoldInput
open Compression.Game Finset
open scoped Classical BigOperators

variable {R G D : Type} [Fintype R] [Fintype G] [Fintype D] [Nonempty R] [Nonempty D]
  (align : Equiv.Perm (R × G))

def reorder : Equiv.Perm (R × G × D) :=
  (Equiv.prodAssoc R G D).symm.trans
    ((Equiv.prodCongr align (Equiv.refl D)).trans (Equiv.prodAssoc R G D))

theorem paired (actual : R × G × D → Prop) (ideal : G × D → Prop) (lost : R × G → Prop)
    (covers : ∀ r g d, actual (r,g,d) → ideal ((align (r,g)).2,d) ∨ lost (r,g)) :
    chance actual ≤ chance ideal + chance lost := by
  have rhs : chance (fun t : R × G × D => ideal ((reorder align t).2)) = chance ideal := by
    unfold chance
    refine Eq.trans (Fintype.expect_equiv (reorder align) _
      (fun t => if ideal t.2 then (1 : ℝ) else 0) (fun _ => rfl)) ?_
    rw [← univ_product_univ,expect_product]
    exact Fintype.expect_const (ι := R) (chance ideal)
  have bad : chance (fun t : R × G × D => lost (t.1,t.2.1)) = chance lost := by
    unfold chance
    refine Eq.trans (Fintype.expect_equiv (Equiv.prodAssoc R G D).symm _
      (fun t => if lost t.1 then (1 : ℝ) else 0) (fun _ => rfl)) ?_
    rw [← univ_product_univ,expect_product]
    exact expect_congr rfl fun r _ => Fintype.expect_const (ι := D) (if lost r then (1:ℝ) else 0)
  rw [← rhs,← bad]
  unfold chance
  rw [← expect_add_distrib]
  refine expect_le_expect fun t _ => ?_
  have le : actual t → ideal (reorder align t).2 ∨ lost (t.1,t.2.1) := covers _ _ _
  split_ifs <;> norm_num; tauto

theorem count_le {T : Type} [Fintype T] [Nonempty T] (E : Finset T)
    {b : ℝ} (le : chance (fun t => t ∈ E) ≤ b) :
    (E.card:ℝ) ≤ b * Fintype.card T := by
  have positive : (0 : ℝ) < Fintype.card T := by exact_mod_cast Fintype.card_pos
  rw [← div_le_iff₀ positive]
  rw [chance,Fintype.expect_eq_sum_div_card] at le
  refine le_trans (le_of_eq ?_) le
  have size := Finset.sum_boole (R := ℝ) (fun t => t ∈ E) Finset.univ
  rw [Finset.filter_mem_eq_inter,Finset.univ_inter] at size
  rw [← size]
  congr 1
  exact Finset.sum_congr rfl fun t _ => by by_cases h : t ∈ E <;> simp [h]

end ProtogaLattice.Exec.IVC.Lane.FoldInput
