import ProtogaLattice.Proofs.Cost.TabulatedOutput
import ProtogaLattice.Proofs.History.Recovery.FramedOutput
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.ReplayWork

/-! # Minimum tabulated price for writing a false kind-14 file -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work

open Protocols.IVC TabulatedControl

theorem capacity_price {ctrl ticks w : ℕ} {target : ℚ} (fit : ctrl + ticks ≤ w)
    (capacity : target * 8205993688 ≤ (outputRate ctrl : ℚ) * ticks) :
    12 * 8205993688 * target ≤ ((w - 19 : ℕ) : ℚ)^2 := by
  by_cases low : ctrl < 19
  · rw [show outputRate ctrl = 0 by unfold outputRate; omega, Nat.cast_zero, zero_mul] at capacity
    linarith only [capacity, sq_nonneg (((w - 19 : ℕ) : ℚ))]
  have budget : 3 * outputRate ctrl + ticks ≤ w - 19 := by
    unfold outputRate
    omega
  have square : (3 * (outputRate ctrl : ℚ) + ticks)^2 ≤ ((w - 19 : ℕ) : ℚ)^2 := by
    exact_mod_cast Nat.pow_le_pow_left budget 2
  linarith only [capacity, square, sq_nonneg (3 * (outputRate ctrl : ℚ) - ticks)]

theorem half_price {w : ℕ} (cost : 12 * 8205993688 * (1/2 : ℚ) ≤ ((w - 19 : ℕ) : ℚ)^2) :
    221911 ≤ w := by
  by_contra! h
  have small : ((w - 19 : ℕ) : ℚ)^2 ≤ 221891^2 := by
    exact_mod_cast Nat.pow_le_pow_left (show w - 19 ≤ 221891 by omega) 2
  linarith only [cost, small]

theorem table_output_cost {w : ℕ} {p : MachineProfile} {bits : ℕ → ℕ} {A : Run bits} {target : ℚ}
    (fits : fitsPrice w p) (admitted : TabulatedControl.Admits p bits A)
    (success : target ≤ evidenceChance 32 A falseFile) :
    12 * 8205993688 * target ≤ ((w - 19 : ℕ) : ℚ)^2 := by
  have bound := evidence_of_output_capacity falseFile 8205993688 (by decide)
    Kind14OutputBudget.false_file_length_full A (outputRate p.control * p.time.eval 256) (by
      intro x len
      refine (expected_output_le admitted x).trans (le_of_eq ?_)
      rw [len]
      ac_rfl)
  have capacity := (le_div_iff₀ (by positivity)).mp (success.trans bound)
  push_cast at capacity
  exact capacity_price (by unfold fitsPrice price at fits; omega) capacity

theorem framed_half_success_floor : (221911 : ℕ∞) ≤ tableWorkFactor (1/2) := by
  apply le_iInf
  rintro ⟨w,p,b,A,fits,admitted,success⟩
  have cost := table_output_cost fits admitted success
  exact_mod_cast half_price cost

theorem framed_replay_floor (target : ℚ) (work : ℕ) (plan : ℕ → ReplayBudget) (loss : ℕ → LossBudget)
    (cover : ∀ w < work, 12 * 8205993688 * target ≤ ((w - 19 : ℕ) : ℚ)^2 →
      ∀ p : MachineProfile, fitsPrice w p → ∀ (bits : ℕ → ℕ) (run : Run bits),
      TabulatedControl.Admits p bits run → ∃ source : ReplaySource run, Covered (plan w) source (loss w))
    (small : ∀ w < work, 12 * 8205993688 * target ≤ ((w - 19 : ℕ) : ℚ)^2 → (loss w).total (plan w) < target) :
    (work : ℕ∞) ≤ tableWorkFactor target := by
  apply le_iInf
  rintro ⟨w,p,bits,run,fit,admitted,success⟩
  suffices work ≤ w by exact_mod_cast this
  by_contra! short
  have cost := table_output_cost fit admitted success
  obtain ⟨source,covered⟩ := cover w short cost p fit bits run admitted
  have hit : (target : ℝ) ≤ evidenceChance 32 run falseFile := by exact_mod_cast success
  exact (small w short cost).not_ge (hit.trans (covered_bound (plan w) source covered))

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work
