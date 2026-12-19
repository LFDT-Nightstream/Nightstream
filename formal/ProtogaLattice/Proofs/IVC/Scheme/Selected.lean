import ProtogaLattice.Proofs.IVC.Scheme.Lemma17

/-! # Lemma 17 for a supplied extraction chain -/

namespace ProtogaLattice.Protocols.IVC

open Finset

variable {T : Types} {S : Scheme T} {R : Relations T} {P : Type}
  {k : ℕ} {ε δ : ℝ}

theorem Chain.selected {st : Stage T P} {acc : Claim T P → Prop} (ch : Chain S R st k)
    (hC : S.CircuitSound R)
    (hstep : ch.Efficient (fun A E =>
      ((E.failures S R).card : ℝ) ≤ ε * Fintype.card (A.Tape × E.Coins)))
    (h0 : ((st.bad S R acc k).card : ℝ) ≤ δ * Fintype.card st.Tape) :
    ((ch.last.failuresOf S R acc).card : ℝ) ≤ (δ + k * ε) * Fintype.card ch.last.Tape := by
  induction ch generalizing δ with
  | nil st =>
    rw [Nat.cast_zero, zero_mul, add_zero]
    exact (Nat.cast_le.mpr (card_le_card (Stage.failures_subset_bad S R acc st))).trans h0
  | @cons st E k rest ih =>
    obtain ⟨hf, tail⟩ := hstep
    have next : (((st.next S R E).bad S R acc k).card : ℝ) ≤
        (δ + ε) * Fintype.card (st.next S R E).Tape := by
      have split : (((st.next S R E).bad S R acc k).card : ℝ) ≤
          ((st.bad S R acc (k+1)).card : ℝ) * Fintype.card E.Coins +
          ((E.failures S R).card : ℝ) := by
        exact_mod_cast Stage.card_bad_next acc hC st E k
      refine split.trans ?_
      rw [add_mul]
      refine add_le_add ?_ hf
      change _ ≤ δ * (Fintype.card (st.Tape × E.Coins) : ℝ)
      rw [Fintype.card_prod, Nat.cast_mul, ← mul_assoc]
      exact mul_le_mul_of_nonneg_right h0 (Nat.cast_nonneg _)
    rw [show δ + ((k+1 : ℕ) : ℝ) * ε = δ + ε + k * ε by push_cast; ring]
    exact ih tail next

variable (S R) in
theorem Scheme.selectedSplit {A : Adversary T P}
    {decide : ℕ → T.Running → T.Fresh → P → Prop}
    {ext : ℕ → T.Running → T.Fresh → P → T.RunningWitness × T.FreshWitness}
    (ch : Chain S R (A.stageSplit S R ext) k)
    (hC : S.CircuitSound R) (hD : DeciderSoundSplit S R decide ext A δ)
    (hn : ∀ t, (A.claim t).steps ≤ k + 1)
    (hstep : ch.Efficient (fun B E =>
      ((E.failures S R).card : ℝ) ≤ ε * Fintype.card (B.Tape × E.Coins))) :
    ((ch.last.failuresOf S R (S.AcceptsSplit decide)).card : ℝ) ≤
      (k * ε + δ) * Fintype.card ch.last.Tape := by
  classical
  rw [add_comm]
  refine ch.selected hC hstep ?_
  refine le_trans (Nat.cast_le.mpr (card_le_card fun t ht => ?_)) hD
  obtain ⟨_, acc, bad⟩ := mem_filter.mp ht
  exact mem_filter.mpr ⟨mem_univ _, acc, fun h => bad (Pending.good_startSplit hC h (hn t))⟩

end ProtogaLattice.Protocols.IVC
