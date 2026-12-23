import ProtogaLattice.Proofs.IVC.Scheme.Lemma17
import ProtogaLattice.Spec.IVC.Scheme.Experiment

/-! # Transferring a split extraction bound to a game -/

namespace ProtogaLattice.Protocols.IVC

open Finset ProtogaLattice.Compression ProtogaLattice.Compression.Game

open Classical in
theorem Chain.split_transfer {T : Types} {P α : Type} {S : Scheme T} {R : Relations T}
    {ext : ℕ → T.Running → T.Fresh → P → T.RunningWitness × T.FreshWitness}
    {k : ℕ} (s : Strategy α) (g : Game α) (claim : α → Claim T P)
    (ch : Chain S R ((Adversary.ofGame s g claim).stageSplit S R ext) k)
    (acc : Claim T P → Prop) (event : α → Prop) {δ : ℝ}
    (fail : ((ch.last.failuresOf S R acc).card : ℝ) ≤ δ * Fintype.card ch.last.Tape)
    (cover : ∀ t, event (play s g t) → acc (claim (play s g t)) ∧
      ¬ ∃ ws, (Extraction.history ws).Valid S R (claim (play s g t))) :
    prob s g event ≤ δ +
      ((univ.filter fun d : ch.last.Tape =>
        (∃ a b, ch.last.pending d = .done (.collision a b)) ∨
          ∃ b, ch.last.pending d = .done (.broken b)).card : ℝ) / Fintype.card ch.last.Tape := by
  obtain ⟨p, hp⟩ : ∃ p : Claim T P → Prop, p = fun cl =>
      acc cl ∧ ¬ ∃ ws, (Extraction.history ws).Valid S R cl := ⟨_, rfl⟩
  have first : prob s g event * Fintype.card (Draws s g) ≤
      ((univ.filter fun t => p (claim (play s g t))).card : ℝ) := by
    rw [← card_filter_play]
    exact Nat.cast_le.mpr (card_le_card fun t ht =>
      mem_filter.mpr ⟨mem_univ _, by rw [hp]; exact cover t (mem_filter.mp ht).2⟩)
  have last : prob s g event * Fintype.card ch.last.Tape ≤
      ((univ.filter fun d => p (ch.last.claim d)).card : ℝ) := by
    have pos : (0 : ℝ) < Fintype.card (Draws s g) := by exact_mod_cast Fintype.card_pos
    refine le_of_mul_le_mul_right ?_ pos
    rw [mul_right_comm]
    exact (mul_le_mul_of_nonneg_right first (Nat.cast_nonneg _)).trans_eq (ch.card_claim p).symm
  have bound := Nat.cast_le (α := ℝ) |>.mpr
    (card_unreached_le (S := S) (R := R) (acc := acc) ch.last p fun _ h => by rwa [hp] at h)
  rw [Nat.cast_add] at bound
  have pos : (0 : ℝ) < Fintype.card ch.last.Tape := by exact_mod_cast Fintype.card_pos
  rw [← sub_le_iff_le_add', le_div_iff₀ pos, sub_mul, sub_le_iff_le_add']
  exact last.trans (bound.trans (add_le_add fail le_rfl))

end ProtogaLattice.Protocols.IVC
