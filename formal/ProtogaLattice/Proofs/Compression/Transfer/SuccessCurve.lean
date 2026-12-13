import ProtogaLattice.Proofs.Compression.Transfer.WorkCurve

/-! # Success curves for a work cutoff distinct from the restoration query limit -/

namespace ProtogaLattice.Exec.IVC.Lane.BatchHistory

open AkitaCheckpoint
set_option maxRecDepth 4096

structure SolverCost where
  fixed : ℕ
  perUnit : ℕ

def SolverCost.charge (p : SolverCost) (u : ℝ) : ℝ := p.fixed + p.perUnit*u

theorem SolverCost.nonneg (p : SolverCost) {u : ℝ} (hu : 0 ≤ u) : 0 ≤ p.charge u := by
  unfold charge
  positivity

def replayFold (Q t : ℕ) : SolverCost :=
  ⟨t + foldWork Q t,0⟩

def replayAkita (Q t : ℕ) : SolverCost :=
  ⟨bindingWork 1879013896224768 Q t,0⟩

noncomputable def fixedLoss (k Q hf ha : ℕ) (fold akita : SolverCost) : ℝ :=
  sharedLoss k Q (adaptiveRate Q + 1/2^23) (1/2^19) (1/2^19) (1/2^19)
    (akita.fixed/2^ha) (1/2^19) (fold.fixed/2^hf)

noncomputable def slope (k H hf ha : ℕ) (fold akita : SolverCost) : ℝ :=
  (k:ℝ)*fold.perUnit/2^hf + akita.perUnit/2^ha + 1/((H:ℝ)+1)

noncomputable def successBound (k Q H hf ha : ℕ) (fold akita : SolverCost) (u : ℝ) :=
  fixedLoss k Q hf ha fold akita + slope k H hf ha fold akita * u

theorem expand (k Q H hf ha : ℕ) (fold akita : SolverCost) (u : ℝ) :
    sharedLoss k Q (adaptiveRate Q + 1/2^23) (1/2^19) (1/2^19) (1/2^19)
      (akita.charge u/2^ha) (1/2^19) (fold.charge u/2^hf) + u/((H:ℝ)+1) =
    successBound k Q H hf ha fold akita u := by
  unfold successBound fixedLoss slope SolverCost.charge sharedLoss
  ring

theorem slope_pos (k H hf ha : ℕ) (fold akita : SolverCost) :
    0 < slope k H hf ha fold akita := by
  unfold slope
  positivity

variable {k Q H hf ha : ℕ} {fold akita : SolverCost} {u v p W : ℝ}

theorem success_mono (le : u ≤ v) :
    successBound k Q H hf ha fold akita u ≤ successBound k Q H hf ha fold akita v :=
  add_le_add le_rfl (mul_le_mul_of_nonneg_left le (slope_pos ..).le)

theorem at_success
    (estimate : u ≤ W → p ≤ successBound k Q H hf ha fold akita u)
    (target : ℝ) (reached : target ≤ p) :
    min W ((target - fixedLoss k Q hf ha fold akita) / slope k H hf ha fold akita) ≤ u := by
  rcases le_total W u with past | within
  · exact (min_le_left _ _).trans past
  · refine (min_le_right _ _).trans ((div_le_iff₀ (slope_pos ..)).mpr ?_)
    rw [mul_comm,sub_le_iff_le_add',← successBound]
    exact reached.trans (estimate within)

theorem at_ceiling
    (estimate : u ≤ W → p ≤ successBound k Q H hf ha fold akita u)
    (target : ℝ) (room : successBound k Q H hf ha fold akita W < target)
    (reached : target ≤ p) : W < u := by
  by_contra! within
  exact not_lt_of_ge (reached.trans ((estimate within).trans (success_mono within))) room

end ProtogaLattice.Exec.IVC.Lane.BatchHistory
