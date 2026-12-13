import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ExposureCost

/-! # Expected loss of an aborted private run -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput Finset Fintype
open scoped BigOperators

variable {S α : Type} [DecidableEq S] {M w : ℕ}

def withAbort {T : Type} (g : T → ℝ) (a : Option T) := (a.map g).getD 1

variable [Fintype S] (codec : Fin M ≃ S) (fit : M ≤ 2^w) (k : ℕ)
include fit

theorem test_bound (P : RoK.OracleComp S S α) {h : Hist S} (base : Completion h)
    (fuel L : ℕ) (size : h.length + fuel ≤ L)
    (calls : ∀ p : Completion h, (P.trace p.val).length ≤ fuel)
    (pay : α × Hist S → ℝ) (pos : ∀ a, 0 ≤ pay a) :
    (𝔼 t : Tape w k fuel, withAbort pay (run codec k P h fuel t)) ≤
      𝔼 p : Completion h, (pay (record P p.val) +
        gap M w L ^ k * ((P.trace p.val).length:ℝ)) := by
  let : Nonempty (Completion h) := ⟨base⟩
  have card : Fintype.card S = M := (Fintype.card_congr codec.symm).trans (Fintype.card_fin _)
  have fits : Fintype.card S ≤ 2^w := card.symm ▸ fit
  have eq (r : Option (α × Hist S)) : withAbort pay r = 1 + score (fun z => pay z - 1) r := by
    cases r <;> simp [withAbort,score]
  simp_rw [eq]
  rw [expect_add_distrib,Fintype.expect_const,trace_law codec fit k _ base,
    ← Fintype.expect_const (ι := Completion h) (1:ℝ),← expect_add_distrib]
  apply expect_le_expect
  intro p _
  simp only [Fintype.expect_const]
  have count := fresh_le h (P.trace p.val)
  have b := loss_le fits k fuel h (P.trace p.val) size (count.trans (calls p))
  rw [card] at b
  have tail := b.trans (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr count) (pow_nonneg (gap_nonneg fit L) k))
  have val := mul_le_of_le_one_left (pos (record P p.val)) (survival_range fits k fuel h (P.trace p.val)).2
  linarith only [val,tail]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
