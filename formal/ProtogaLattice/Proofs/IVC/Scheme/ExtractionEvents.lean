import ProtogaLattice.Proofs.IVC.Scheme.Lemma17

/-!
# Witness recovery after reverse extraction

HyperNova §6.3 and Appendix H.3. DR-018 allows extraction to return a collision or a
relation break. Their advantages must be charged to obtain a witnesses-only conclusion.
-/

namespace ProtogaLattice.Protocols.IVC

open Finset

variable {T : Types} {P : Type} (S : Scheme T) (R : Relations T)
  (accepts : Claim T P → Prop) (st : Stage T P)

open Classical in
/-- Accepted tapes on which the extractor did not return a valid history for that very claim. -/
noncomputable def Stage.missingWitness : Finset st.Tape :=
  univ.filter fun t => accepts (st.claim t) ∧
    ¬ ∃ ws, st.pending t = .done (.history ws) ∧ (Extraction.history ws).Valid S R (st.claim t)

open Classical in
/-- Tapes on which reverse extraction produced actual evidence of a collision or relation break. -/
noncomputable def Stage.validBreaks : Finset st.Tape :=
  univ.filter fun t =>
    (∃ a b, st.pending t = .done (.collision a b) ∧ a ≠ b ∧ S.hash a = S.hash b) ∨
    (∃ b, st.pending t = .done (.broken b) ∧ R.breaks b)

/-- Add the valid break advantage to the failure probability to bound failure to recover witnesses. -/
theorem witnesses_only {err adv : ℝ}
    (loss : ((st.failuresOf S R accepts).card : ℝ) ≤ err * Fintype.card st.Tape)
    (hard : ((st.validBreaks S R).card : ℝ) ≤ adv * Fintype.card st.Tape) :
    ((st.missingWitness S R accepts).card : ℝ) ≤ (err + adv) * Fintype.card st.Tape := by
  classical
  have hsub : st.missingWitness S R accepts ⊆ st.failuresOf S R accepts ∪ st.validBreaks S R := by
    intro t ht
    obtain ⟨ha, no⟩ := (mem_filter.mp ht).2
    by_cases hv : (st.pending t).Valid S R (st.claim t)
    · apply mem_union_right
      apply mem_filter.mpr
      refine ⟨mem_univ _, ?_⟩
      cases he : st.pending t with
      | fold => simp [he, Pending.Valid] at hv
      | done e =>
        rw [he] at hv
        cases e with
        | history ws => exact False.elim (no ⟨ws, he, hv⟩)
        | collision a b => exact Or.inl ⟨a, b, rfl, hv⟩
        | broken b => exact Or.inr ⟨b, rfl, hv⟩
    · exact mem_union_left _ (mem_filter.mpr ⟨mem_univ _, ha, hv⟩)
  have bound := (card_le_card hsub).trans (card_union_le _ _)
  rw [add_mul]
  exact (show ((st.missingWitness S R accepts).card : ℝ) ≤
    (st.failuresOf S R accepts).card + (st.validBreaks S R).card by exact_mod_cast bound).trans
    (add_le_add loss hard)

end ProtogaLattice.Protocols.IVC
